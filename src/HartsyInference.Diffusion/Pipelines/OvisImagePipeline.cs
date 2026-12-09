using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>Ovis-Image text-to-image pipeline (<c>AIDC-AI/Ovis-Image-7B</c>, Apache-2.0): a Flux.1-shaped DiT (<see cref="FluxTransformer"/> built from
/// <see cref="FluxConfig.OvisImage"/>) over Qwen3 text rows, flow matching with Flux's dynamic shift, true classifier-free guidance
/// (<c>uncond + scale·(cond − uncond)</c>) against the empty prompt, and the 16-channel Flux.1 VAE. The text encoder is not part of this
/// pipeline: the caller encodes the prompt and the negative into <see cref="Prompting.OvisImageTextConditioning"/> rows and passes them in,
/// which is what lets the 3.4 GB encoder and the 14.7 GB DiT take turns on a 12 GB card.
/// <para>Text-to-image only. The DiT is resident when it fits beside the activation reserve and block-streamed otherwise (the
/// <see cref="FluxPipeline"/> policy, through the same <see cref="VramPlanner"/> and <see cref="BlockStreamingController"/>).</para></summary>
public sealed unsafe class OvisImagePipeline : DiffusionPipelineBase
{
    private readonly FluxTransformer _transformer;
    private readonly VaeDecoder _vaeDecoder;
    private readonly FluxConfig _config;
    private bool _ditResident;

    /// <summary>Keeps the DiT resident between generations when it fits (vram.keepModels); the streamed path always evicts.</summary>
    private bool KeepModelsResident => VramLevers.KeepResident(Backend);

    /// <summary>Creates the pipeline over a loaded transformer and VAE decoder.</summary>
    public OvisImagePipeline(IBackend backend, FluxTransformer transformer, VaeDecoder vaeDecoder, FluxConfig config)
        : base(backend)
    {
        _transformer = transformer;
        _vaeDecoder = vaeDecoder;
        _config = config;
    }

    /// <summary>Generates one image from encoded text rows.</summary>
    /// <param name="cond">Prompt rows <c>[1, T, 2048]</c> (F32, host-materialized).</param>
    /// <param name="uncond">Negative-prompt rows with the same T; required when <c>request.CfgScale &gt; 1</c>.</param>
    public (byte[] rgbData, int width, int height, int seed) GenerateFromEmbeddings(
        Tensor cond, Tensor? uncond, TextToImageRequest request, Action<GenerationProgress>? onProgress = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(cond);
        ArgumentNullException.ThrowIfNull(request);
        if (request is ImageToImageRequest)
            throw new NotSupportedException("Ovis-Image is text-to-image only in this engine.");
        using IDisposable seamlessScope = BeginSeamlessTiling(request.SeamlessTiling);

        int seed = request.Seed ?? SeedGenerator.RandomSeed();
        int width = request.Width, height = request.Height, steps = request.Steps;
        if (width % 16 != 0 || height % 16 != 0 || width <= 0 || height <= 0)
            throw new ArgumentException($"Ovis-Image sizes must be positive multiples of 16; got {width}x{height}.");
        float cfgScale = request.CfgScale;
        bool useCfg = cfgScale > 1.0f;
        if (useCfg && uncond is null)
            throw new ArgumentException("Ovis-Image classifier-free guidance needs the negative-prompt rows when the scale is above 1.", nameof(uncond));
        if (useCfg && uncond!.Shape[1] != cond.Shape[1])
            throw new ArgumentException($"The negative rows ({uncond.Shape[1]}) must match the prompt rows ({cond.Shape[1]}): both are padded to one window.", nameof(uncond));

        int latentH = height / 8, latentW = width / 8, hPacked = latentH / 2, wPacked = latentW / 2;
        int imgSeqLen = hPacked * wPacked;
        int txtSeqLen = (int)cond.Shape[1];
        Logs.Info($"Ovis-Image txt2img: {width}x{height}, {steps} steps, cfg={cfgScale}, seed={seed}");
        Stopwatch sw = Stopwatch.StartNew();

        FlowMatchEulerDiscreteScheduler scheduler =
            FlowMatchEulerDiscreteScheduler.FromMu(FlowMatchEulerDiscreteScheduler.DynamicShiftMu(imgSeqLen)).WithShift(request.SigmaShift);
        scheduler.SetTimesteps(steps);

        TensorShape latentShape = new(1, _config.InChannels / 4, latentH, latentW);
        TensorShape packedShape = new(1, imgSeqLen, _config.InChannels);
        Tensor? packedLatent;
        using (Tensor noise = TakeOrCreateNoise(request, latentShape, seed))
        {
            if (!noise.Shape.Equals(latentShape))
                throw new ArgumentException($"InitialNoise shape {noise.Shape} != expected {latentShape}.");
            packedLatent = FluxPipeline.PackLatent(noise, latentH, latentW);
        }
        if (MathF.Abs(scheduler.InitialNoiseSigma - 1.0f) > 1e-6f)
        {
            Tensor scaled = new(packedShape, DType.F32);
            Backend.Scale(scaled, packedLatent, scheduler.InitialNoiseSigma);
            packedLatent.Dispose();
            packedLatent = scaled;
        }

        byte[] rgb;
        try
        {
            BlockStreamingController? streamer = PlaceTransformer(txtSeqLen, imgSeqLen);

            // Everything that must survive the per-step activation sweeps is materialized on the host first.
            _ = cond.DataPointer;
            if (uncond is not null) _ = uncond.DataPointer;
            _ = packedLatent.DataPointer;
            Backend.FreeActivations();

            ISampler sampler = FlowMatchSampling.Resolve(request.Scheduler, scheduler, seed, "Ovis-Image", startsFromNoisedInit: false);
            ReadOnlySpan<float> timesteps = scheduler.Timesteps;
            float[] timestepTable = timesteps.ToArray();
            DenoisePrediction Predict(Tensor x, float s, int stepIndex)
            {
                // On-schedule sigmas reuse the loop's own timesteps/1000 so the F32 round trip through x1000 does not move them.
                float t = stepIndex < steps && s == scheduler.SigmaAt(stepIndex) ? timestepTable[stepIndex] / 1000.0f : s;
                Tensor positive = _transformer.Forward(Backend, x, cond, t, clipPooled: null, guidanceScale: 0f, txtSeqLen, hPacked, wPacked);
                if (!useCfg)
                    return new DenoisePrediction(positive, positive);
                Tensor negative = _transformer.Forward(Backend, x, uncond!, t, clipPooled: null, guidanceScale: 0f, txtSeqLen, hPacked, wPacked);
                return new DenoisePrediction(positive, negative, cfgScale);
            }

            try
            {
                for (int i = 0; i < steps; i++)
                {
                    Stopwatch stepSw = Stopwatch.StartNew();
                    if (i == 0) sampler.Reset(packedLatent.Shape);
                    sampler.Step(Backend, packedLatent, new DelegateDenoisePredictor(PredictionType.FlowVelocity, Predict), i);
                    Logs.Debug($"Step {i + 1}/{steps} done in {stepSw.ElapsedMilliseconds}ms");
                    onProgress?.Invoke(new GenerationProgress(i + 1, steps, stepSw.Elapsed.TotalMilliseconds));
                }
            }
            finally
            {
                ReleaseTransformer(streamer);
            }

            Tensor unpacked = FluxPipeline.UnpackLatent(packedLatent, latentH, latentW);
            packedLatent.Dispose();
            packedLatent = null;
            VaeBackend.PreloadWeights(_vaeDecoder.EnumerateWeights());
            Stopwatch vaeSw = Stopwatch.StartNew();
            Tensor image = _vaeDecoder.DecodeTiled(VaeBackend, unpacked);
            unpacked.Dispose();
            Logs.Verbose($"VAE decode done in {vaeSw.ElapsedMilliseconds}ms");
            rgb = ImagePostProcessor.TensorToRgbBytes(image);
            image.Dispose();
        }
        catch
        {
            // A failed step must not leave the latent, a streamer hook or the activation cache behind for the next request.
            packedLatent?.Dispose();
            _transformer.BeforeBlockForward = null;
            ReclaimAfterFailure("Ovis-Image");
            throw;
        }

        Logs.Info($"Ovis-Image txt2img complete in {sw.ElapsedMilliseconds}ms (seed={seed})");
        return (rgb, width, height, seed);
    }

    /// <summary>Resident when the whole block set fits beside the activation reserve, block-streamed otherwise (CUDA); eager everywhere else.</summary>
    private BlockStreamingController? PlaceTransformer(int txtSeqLen, int imgSeqLen)
    {
        if (Backend.StreamingCache is null)
        {
            Backend.PreloadWeights(_transformer.EnumerateWeights());
            _ditResident = true;
            return null;
        }

        IStreamingBlock[] blocks = new IStreamingBlock[_transformer.BlockCount];
        for (int b = 0; b < blocks.Length; b++) blocks[b] = _transformer.GetBlock(b);
        long activationReserve = FluxPipeline.EstimateFluxActivationReserveBytes(
            txtSeqLen, imgSeqLen, _config.HiddenSize, (int)(_config.HiddenSize * _config.MlpRatio));
        long totalBlockBytes = 0;
        foreach (IStreamingBlock block in blocks) totalBlockBytes += block.EstimatedWeightBytes;

        VramPlanner planner = new(Backend.StreamingCache, "Ovis-Image", Backend);
        if (planner.ShouldDisplaceResident(_ditResident))
        {
            Backend.Sync();
            FreeResidentTransformer();
        }
        PhasePlacement placement = planner.PlanPhase("denoise", totalBlockBytes, activationReserve, alreadyResident: _ditResident, canStream: true);
        if (placement == PhasePlacement.Resident)
        {
            Backend.PreloadWeights(_transformer.EnumerateWeights());
            _ditResident = true;
            return null;
        }

        Backend.PreloadWeights(_transformer.EnumerateSharedWeights());
        int prefetchAhead = FluxPipeline.ChooseFluxPrefetchAhead(Backend.StreamingCache, blocks, activationReserve);
        BlockStreamingController streamer = new(Backend.StreamingCache, blocks, prefetchAhead: prefetchAhead, retainBehind: 0, backend: Backend);
        _transformer.BeforeBlockForward = streamer.BeforeBlockForward;
        streamer.Prime();
        Logs.Info($"Ovis-Image streaming: {blocks.Length} blocks, prefetchAhead={prefetchAhead}, "
            + $"per-block ~{streamer.EstimatedTotalWeightBytes / blocks.Length / (1024 * 1024)} MB, total ~{streamer.EstimatedTotalWeightBytes / (1024 * 1024)} MB");
        return streamer;
    }

    /// <summary>Ends the denoise phase: tears the streamer down and frees the weights, or leaves a resident DiT in place under vram.keepModels.</summary>
    private void ReleaseTransformer(BlockStreamingController? streamer)
    {
        _transformer.BeforeBlockForward = null;
        if (streamer is not null)
        {
            streamer.EvictAll();
            streamer.Dispose();
            FreeResidentTransformer();
        }
        else if (!KeepModelsResident)
        {
            FreeResidentTransformer();
        }
        Backend.Sync();
    }

    private void FreeResidentTransformer()
    {
        _transformer.InvalidateStepGraph(Backend);
        Backend.FreeWeights(_transformer.EnumerateWeights());
        _ditResident = false;
    }
}
