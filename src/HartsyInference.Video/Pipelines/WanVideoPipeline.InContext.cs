using System.Diagnostics;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Video.Pipelines;

/// <summary>The in-context path (Bernini-R): source videos and reference images join the sequence as tokens, and a step runs a
/// chain of forwards instead of a conditional and an unconditional one.</summary>
public sealed unsafe partial class WanVideoPipeline
{
    /// <summary>The block placement of the in-context path; null resolves from the process setting.</summary>
    internal LowVramMode? InContextStreamingMode { get; init; }

    /// <summary>Encodes an RGB clip or still <c>[1, 3, T, H, W]</c> in [-1, 1] to the normalized latent an in-context stream takes.
    /// Call <see cref="ReleaseContextEncoder"/> after the last one. The caller disposes the result.</summary>
    public Tensor EncodeContextClip(Tensor rgbClip)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(rgbClip);
        if (_encoder is null)
            throw new InvalidOperationException("In-context conditioning needs a Wan VAE encoder.");
        EnsureVaeEncodeHeadroom((int)rgbClip.Shape[2], (int)rgbClip.Shape[4], (int)rgbClip.Shape[3]);
        VaeBackend.PreloadWeights(_encoder.EnumerateWeights());
        Tensor latent = _encoder.Encode(VaeBackend, rgbClip);
        VaeBackend.Sync();
        VaeBackend.FreeActivations();
        return latent;
    }

    /// <summary>Frees the encoder's device weights once every stream is encoded.</summary>
    public void ReleaseContextEncoder()
    {
        if (_encoder is not null) VaeBackend.FreeWeights(_encoder.EnumerateWeights());
    }

    /// <summary>Generates a clip from umT5 features under <paramref name="guidance"/>, on diffusers' UniPC grid. Returns one
    /// interleaved-RGB array per frame.</summary>
    public (byte[][] Frames, int Width, int Height, int Seed) GenerateInContext(Tensor promptEmbeds, Tensor negativeEmbeds,
        VideoGenerationRequest request, int numFrames, WanInContextGuidance guidance, Action<GenerationProgress>? onProgress = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(request);
        int seed = request.Seed ?? SeedGenerator.RandomSeed();
        int sp = _config.VaeSpatialCompression, tp = _config.VaeTemporalCompression;
        if (request.Width % (sp * _config.PatchSize.W) != 0 || request.Height % (sp * _config.PatchSize.H) != 0)
            throw new ArgumentException($"Width and height must be multiples of {sp * _config.PatchSize.W}; got {request.Width}x{request.Height}.", nameof(request));
        if (numFrames < 1 || (numFrames - 1) % tp != 0)
            throw new ArgumentException($"num_frames must satisfy (num_frames-1) % {tp} == 0; got {numFrames}.", nameof(numFrames));

        TensorShape shape = new([1L, _config.VaeLatentChannels, (numFrames - 1) / tp + 1, request.Height / sp, request.Width / sp]);
        Tensor latent = DenoiseInContext(promptEmbeds, negativeEmbeds, SeedGenerator.CreateNoise(shape, seed), request, guidance, onProgress);
        byte[][] frames = DecodeAndDispose(latent);
        Logs.Info($"Wan in-context generation complete ({frames.Length} frames, seed={seed})");
        return (frames, request.Width, request.Height, seed);
    }

    /// <summary>The denoise loop of <see cref="GenerateInContext"/> from a given noise, which it takes over and returns as the clean
    /// latent <c>[1, z, T, H, W]</c>.</summary>
    internal Tensor DenoiseInContext(Tensor promptEmbeds, Tensor negativeEmbeds, Tensor noise, VideoGenerationRequest request,
        WanInContextGuidance guidance, Action<GenerationProgress>? onProgress = null)
    {
        try
        {
            return RunInContextSteps(promptEmbeds, negativeEmbeds, noise, request, guidance, onProgress);
        }
        catch
        {
            noise.Dispose();
            throw;
        }
    }

    private Tensor RunInContextSteps(Tensor promptEmbeds, Tensor negativeEmbeds, Tensor latents, VideoGenerationRequest request,
        WanInContextGuidance guidance, Action<GenerationProgress>? onProgress)
    {
        ArgumentNullException.ThrowIfNull(guidance);
        IReadOnlyList<WanGuidanceBranch> branches = guidance.Branches;
        if (branches.Count == 0) throw new ArgumentException("In-context guidance needs at least one branch.", nameof(guidance));
        FlowMatchSampling.ThrowIfSamplerSelected(request.Scheduler, "Bernini-R");
        if (CfgParallelBackend is not null) RecordCfgParallelDecision("fell-back(in-context)");
        if (CpBackends is { Count: >= 2 }) RecordCpDecision("fell-back(in-context)");

        int tLat = (int)latents.Shape[2], hLat = (int)latents.Shape[3], wLat = (int)latents.Shape[4];
        long tokens = GridTokens(tLat, hLat, wLat) + branches.Max(branch => branch.Context.Sum(stream => stream.TokenCount(_config.PatchSize)));
        float shift = request.FlowShift ?? _config.FlowShift;
        FlowUniPCMultistepScheduler scheduler = new();
        scheduler.SetDiffusersTimesteps(request.Steps, shift);

        using IDisposable switches = PinBranchSwitches();
        DType blockAct = _transformer.BranchActivation(Backend, singleGroup: true);
        long headroom = WanActivationReserveBytes(tokens, _config.InnerDim, blockAct.SizeInBytes);
        Logs.Info($"Wan in-context: latent {tLat}x{hLat}x{wLat}, {tokens} tokens, {request.Steps} steps of {branches.Count} forward(s), "
            + $"{(guidance.Projected ? "projected" : "plain")} guidance, shift={shift}, branches {blockAct}.");

        BlockStreamingScope? stream = null;
        IDisposable? textKv = null;
        WanVideoTransformer? active = null;
        bool streamed = false, completed = false;
        float[] scales = new float[branches.Count - 1];
        try
        {
            for (int k = 0; k < request.Steps; k++)
            {
                Stopwatch sw = Stopwatch.StartNew();
                float timestep = scheduler.Timesteps[k];
                WanVideoTransformer expert = Expert(timestep);
                if (!ReferenceEquals(expert, active))
                {
                    stream?.Dispose();
                    stream = null;
                    stream = PlaceExpert(expert, active, headroom);
                    active = expert;
                    streamed |= stream.Streaming;
                    textKv ??= OpenTextKvCache(stream, tokens, promptEmbeds, negativeEmbeds, second: null, blockAct);
                }
                float scale = ReferenceEquals(expert, _transformer) ? 1f : guidance.LowNoiseScale;
                for (int i = 0; i < scales.Length; i++) scales[i] = branches[i + 1].Scale * scale;

                StepInContext(expert, scheduler, k, latents, promptEmbeds, negativeEmbeds, guidance, scales);
                stream!.EndStep();
                sw.Stop();
                onProgress?.Invoke(new GenerationProgress(k + 1, request.Steps, sw.Elapsed.TotalMilliseconds)
                {
                    Latent = latents,
                    LatentArch = LatentArchitecture.Wan,
                });
                Backend.FreeActivations();
            }
            completed = true;
        }
        finally
        {
            textKv?.Dispose();
            Backend.Sync();
            stream?.Dispose();
            if (!completed)
            {
                Backend.FreeActivations();
                if (active is not null) Backend.FreeWeights(active.EnumerateWeights());
                _loadedExpert = null;
                _ditPin.Resident = false;
            }
        }
        int width = wLat * _config.VaeSpatialCompression, height = hLat * _config.VaeSpatialCompression;
        ReleaseOrKeepTransformer(_vae is Wan21VaeDecoder decoder ? decoder.DecodePeakBytes(width, height)
            : WanDecodeReserveBytes((tLat - 1) * _config.VaeTemporalCompression + 1, width, height), streamed);
        return latents;
    }

    /// <summary>Runs one step's forwards, folds them and advances <paramref name="latents"/> in place.</summary>
    private void StepInContext(WanVideoTransformer expert, FlowUniPCMultistepScheduler scheduler, int step, Tensor latents,
        Tensor promptEmbeds, Tensor negativeEmbeds, WanInContextGuidance guidance, ReadOnlySpan<float> scales)
    {
        List<Tensor> predictions = new(guidance.Branches.Count);
        try
        {
            foreach (WanGuidanceBranch branch in guidance.Branches)
            {
                predictions.Add(expert.ForwardInContext(Backend, latents, branch.UsesPrompt ? promptEmbeds : negativeEmbeds,
                    scheduler.Timesteps[step], branch.Context));
            }
            if (guidance.Projected && predictions.Count > 1)
                ChainedGuidance.CombineProjectedInPlace(latents, scheduler.Sigmas[step], predictions, scales, guidance.Eta, guidance.NormThreshold);
            else
                ChainedGuidance.CombineInPlace(predictions, scales);
            scheduler.Step(latents, predictions[0]);
        }
        finally
        {
            foreach (Tensor prediction in predictions) prediction.Dispose();
        }
    }

    /// <summary>Puts <paramref name="expert"/> on the device and opens the scope that streams the blocks that do not fit beside
    /// <paramref name="headroom"/>. Only one expert of a pair holds device memory at a time.</summary>
    private BlockStreamingScope PlaceExpert(WanVideoTransformer expert, WanVideoTransformer? previous, long headroom)
    {
        bool pair = _transformer2 is not null;
        if (pair)
        {
            WanVideoTransformer? loaded = previous ?? _loadedExpert;
            if (loaded is not null && !ReferenceEquals(loaded, expert)) Backend.FreeWeights(loaded.EnumerateWeights());
            _loadedExpert = expert;
        }
        try
        {
            return BlockStreamingScope.Open(new BlockStreamingOptions
            {
                Backend = Backend,
                Denoiser = expert,
                ModelName = pair ? $"Wan {(ReferenceEquals(expert, _transformer) ? "high" : "low")}-noise expert" : "Wan",
                HeadroomBytes = headroom,
                StreamingWindowBytes = StreamingWindow.Bytes(expert, BlockStreamingOptions.DefaultPrefetchAhead),
                Policy = pair ? BlockStreamingPolicy.ResidentPrefix : BlockStreamingPolicy.AllOrNothing,
                Pin = pair ? null : _ditPin,
                Mode = InContextStreamingMode,
            });
        }
        catch
        {
            // A load that fails part way returns no scope, and the caller only knows the expert it had before.
            Backend.FreeWeights(expert.EnumerateWeights());
            _loadedExpert = null;
            throw;
        }
    }
}
