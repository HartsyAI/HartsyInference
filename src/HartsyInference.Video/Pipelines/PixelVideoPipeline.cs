using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Video.Pipelines;

/// <summary>What a pixel-space video model's release fixes about its sampling.</summary>
/// <param name="Name">The model's name, for logs and errors.</param>
/// <param name="Calibration">The noise calibration between the sample and what the transformer was trained on.</param>
/// <param name="Colours">The normalization of the OKLab values the model predicts.</param>
/// <param name="Shift">The schedule shift used when the request names none.</param>
/// <param name="SigmaMax">The schedule's first σ before the shift.</param>
/// <param name="SigmaFloor">The floor under σ where a prediction becomes a velocity.</param>
public sealed record PixelVideoConfig(string Name, SnrCalibration Calibration, OkLabNormalization Colours, double Shift, double SigmaMax, float SigmaFloor);

/// <summary>Text to video in pixel space: a Wan transformer whose <see cref="ConvPixelHead"/> predicts the clean frames themselves, in normalized
/// OKLab, so there is no VAE. The sample is the clip <c>[1, 3, F, H, W]</c> and stays on the device between steps.
/// <para>A step scales the sample by the noise calibration, predicts the clean frames for the prompt and the negative prompt at the step's whole
/// timestep, combines them, clips the result to the sRGB gamut and takes an Euler step on the velocity. Follows Roblox/PixVid's
/// <c>wan2p1_pixel</c> pipeline.</para></summary>
public sealed class PixelVideoPipeline : DiffusionPipelineBase
{
    private const int Channels = 3;
    // Clip-sized tensors that live across the head: the sample, its scaled copy, the prompt's prediction and the one being assembled.
    private const int ClipsHeldByAStep = 4;

    private readonly WanVideoTransformer _transformer;
    private readonly WanVideoConfig _dit;
    private readonly ConvPixelHead _head;
    private readonly PixelVideoConfig _config;
    private readonly DenoiserPlacement _placement;

    /// <summary>Creates the pipeline over a loaded transformer whose output head is a <see cref="ConvPixelHead"/>. The caller keeps ownership.</summary>
    public PixelVideoPipeline(IBackend backend, WanVideoTransformer transformer, WanVideoConfig dit, PixelVideoConfig config) : base(backend)
    {
        ArgumentNullException.ThrowIfNull(transformer);
        ArgumentNullException.ThrowIfNull(dit);
        ArgumentNullException.ThrowIfNull(config);
        _head = transformer.OutputHead as ConvPixelHead
            ?? throw new ArgumentException("A pixel-space pipeline needs a transformer with a ConvPixelHead as its output head.", nameof(transformer));
        if (_head.OutputChannels != Channels || dit.InChannels != Channels)
            throw new ArgumentException($"The model must read and predict {Channels} channels; it reads {dit.InChannels} and predicts {_head.OutputChannels}.", nameof(transformer));
        _transformer = transformer;
        _dit = dit;
        _config = config;
        _placement = new DenoiserPlacement(backend, transformer, transformer.EnumerateWeights, config.Name);
    }

    /// <summary>Frees a transformer kept from an earlier run when <paramref name="bytes"/> more do not fit beside it, for a text encoder that shares the card.</summary>
    public void MakeRoom(long bytes) => _placement.MakeRoom(bytes);

    /// <summary>The full set that can survive a successful, non-streaming denoise.</summary>
    internal long DenoiserBytes => StageResidency.WeightBytes(_transformer.EnumerateWeights());

    /// <summary>A per-call budget for the clip, optional K/V and the larger of block or head workspace.</summary>
    internal sealed record Budget(long Workspace, long Reserve, IDisposable Claim, Action Uploaded) : IDisposable
    {
        public void Dispose() => Claim.Dispose();
    }

    internal sealed record Run : VideoGenerationRequest
    {
        internal Func<IEnumerable<Tensor>, long, long, Budget>? ReserveDenoise { get; init; }
    }

    /// <summary>Only prompts that run a forward create cached projections.</summary>
    internal static (int Rows, int Contexts) TextKvDimensions(Tensor prompt, Tensor? guidedNegative) =>
        guidedNegative is null
            ? (WanDitOps.TextRows(prompt), 1)
            : (Math.Max(WanDitOps.TextRows(prompt), WanDitOps.TextRows(guidedNegative)), 2);

    /// <summary>Release this pipeline's weights and reset its resident pin before a capped encoder upload.</summary>
    internal void ReleaseDenoiser() => _placement.Free();

    /// <summary>Generates a clip and returns its frames as interleaved RGB24.</summary>
    /// <param name="prompt">The prompt's features <c>[tokens, textDim]</c>, padded rows zero.</param>
    /// <param name="negative">The negative prompt's; null, or a guidance scale of 1 or less, runs without guidance.</param>
    /// <param name="request">Size, steps, seed, guidance and shift. An <c>InitialNoise</c> becomes the sample and is disposed.</param>
    public byte[][] Generate(Tensor prompt, Tensor? negative, VideoGenerationRequest request, Action<GenerationProgress>? onProgress = null,
        CancellationToken cancel = default)
    {
        Stopwatch watch = Stopwatch.StartNew();
        using Tensor clip = Denoise(prompt, negative, request, onProgress, cancel);
        byte[][] frames;
        try
        {
            frames = VideoRgbFrames.FromOkLab(clip, _config.Colours);
        }
        finally
        {
            Backend.FreeActivations();
        }
        Logs.Info($"{_config.Name}: {frames.Length} frames {request.Width}x{request.Height} in {watch.Elapsed.TotalSeconds:F1} s.");
        return frames;
    }

    /// <summary>The denoised clip <c>[1, 3, F, H, W]</c> in normalized OKLab. The caller disposes it.</summary>
    /// <param name="onSample">Sees the sample after each step, for tests; reading it costs a device readback.</param>
    internal Tensor Denoise(Tensor prompt, Tensor? negative, VideoGenerationRequest request, Action<GenerationProgress>? onProgress,
        CancellationToken cancel, Action<int, Tensor>? onSample = null)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(request);
        ThrowIfDisposed();
        int frames = request.NumFrames ?? throw new ArgumentException("A pixel-space clip needs a frame count.", nameof(request));
        (int gridHeight, int gridWidth) = Grid(request, frames);
        if (FlowMatchSampling.IsAnySelection(request.Scheduler))
            throw new NotSupportedException($"{_config.Name} samples with its released Euler schedule only; '{request.Scheduler}' cannot be selected. Leave the sampler unset.");
        bool guided = negative is not null && request.CfgScale > 1f;
        int seed = request.Seed ?? SeedGenerator.RandomSeed();
        double shift = request.FlowShift ?? _config.Shift;
        WholeTimestepFlowSchedule schedule = WholeTimestepFlowSchedule.Build(request.Steps, shift, _config.SigmaMax);
        EulerSampler sampler = new(schedule.Sigmas());
        TensorShape shape = new([1L, Channels, frames, request.Height, request.Width]);
        Logs.Info($"{_config.Name}: {frames} frames {request.Width}x{request.Height}, {request.Steps} steps, cfg {request.CfgScale}, shift {shift}, seed {seed}.");

        // The memory is planned from these two switches, so every forward of the loop runs under them.
        using IDisposable switches = WanVideoPipeline.PinBranchSwitches();
        DType activation = WanVideoPipeline.DenoiseActivation(_transformer, Backend, cfgParallel: null, stepCache: false, singleGroup: true);
        long tokens = (long)(frames / _dit.PatchSize.T) * gridHeight * gridWidth;
        long held = checked(ClipsHeldByAStep * shape.ElementCount * sizeof(float));
        long blocks = WanVideoPipeline.WanActivationReserveBytes(tokens, _dit.InnerDim, activation.SizeInBytes);
        long minimum = checked(held + Math.Max(blocks, _head.WorkspaceBytes(gridHeight, gridWidth, 1)));
        (int contextTokens, int contexts) = TextKvDimensions(prompt, guided ? negative : null);
        long kv = _transformer.TextCrossAttentionKvBytes(contextTokens, contexts, activation);
        using Budget? budget = (request as Run)?.ReserveDenoise?.Invoke(_transformer.EnumerateWeights(), minimum,
            checked(held + Math.Max(blocks, _head.WorkspaceBytes(gridHeight, gridWidth, frames)) + kv));
        long cushion = budget?.Reserve ?? ChunkPlanner.PreloadCushionBytes;
        long headroom = checked(cushion + minimum);
        X0FlowPredictor predictor = new(Backend, Predict, request.CfgScale, _config.SigmaFloor, GuidanceAnchor.Uncond, ClipToGamut, schedule.ModelSigma);
        Tensor? sample = null;
        BlockStreamingScope? placed = null;
        bool placing = false;
        try
        {
            sample = TakeOrCreateNoise(request, shape, seed);
            placing = true;
            // The pool still holds the text encoder's buffers, or those of the clip before, and pooled memory does not count as free.
            Backend.TrimMemoryPool();
            placed = _placement.Open(headroom, tokens);
            if (!placed.Streaming) budget?.Uploaded();
            using (IDisposable? textKv = placed.Streaming ? null
                : WanVideoPipeline.OpenTextKvCache(_transformer, Backend, second: null, contextTokens, headroom, activation,
                    budget?.Workspace + cushion, contexts))
            {
                // The cache fills in the first step, so its memory still counts as free here.
                SizeHead(gridHeight, gridWidth, frames, held + (textKv is null ? 0 : kv), placed.Streaming, budget, blocks);
                sampler.Reset(shape);
                for (int step = 0; step < request.Steps; step++)
                {
                    cancel.ThrowIfCancellationRequested();
                    long began = Stopwatch.GetTimestamp();
                    sampler.Step(Backend, sample, predictor, step);
                    placed.EndStep();
                    onSample?.Invoke(step, sample);
                    onProgress?.Invoke(new GenerationProgress(step + 1, request.Steps, Stopwatch.GetElapsedTime(began).TotalMilliseconds));
                }
            }
            BlockStreamingScope finished = placed;
            placed = null;
            placing = false;
            _placement.Close(finished, failed: false);
            return sample;
        }
        catch
        {
            sample?.Dispose();
            Release(placed, placing);
            throw;
        }

        (Tensor, Tensor?) Predict(Tensor x, float sigma, int step)
        {
            using Tensor input = new(shape, DType.F32);
            Backend.Scale(input, x, _config.Calibration.InputScale(sigma));
            float timestep = _config.Calibration.Sigma(sigma) * 1000f;
            Tensor conditional = _transformer.Forward(Backend, input, prompt, [timestep]);
            if (!guided) return (conditional, null);
            try
            {
                return (conditional, _transformer.Forward(Backend, input, negative!, [timestep]));
            }
            catch
            {
                conditional.Dispose();
                throw;
            }
        }
    }

    private Tensor ClipToGamut(Tensor clean, float sigma)
    {
        using StageProfiler.Scope _ = StageProfiler.Begin(Backend, "pixelVideo", "gamutClip");
        Tensor clipped = new(clean.Shape, DType.F32);
        try
        {
            Backend.ClipOkLabGamut(clipped, clean, _config.Colours);
            return clipped;
        }
        catch
        {
            clipped.Dispose();
            throw;
        }
    }

    // The token grid of one frame, for a size the patches cover exactly.
    private (int Height, int Width) Grid(VideoGenerationRequest request, int frames)
    {
        (int patchT, int patchH, int patchW) = _dit.PatchSize;
        if (frames < 1 || frames % patchT != 0)
            throw new ArgumentException($"{_config.Name} needs a frame count that is a multiple of {patchT}; got {frames}.", nameof(request));
        if (request.Width < patchW || request.Height < patchH || request.Width % patchW != 0 || request.Height % patchH != 0)
            throw new ArgumentException($"{_config.Name} needs a width that is a multiple of {patchW} and a height that is a multiple of {patchH}; got {request.Width}x{request.Height}.", nameof(request));
        return (request.Height / patchH, request.Width / patchW);
    }

    // Gives the head the memory that is left beside the placed transformer: with more frames a chunk, fewer are convolved twice.
    private void SizeHead(int gridHeight, int gridWidth, int frames, long reserved, bool streamed, Budget? plan, long blocks)
    {
        // The placement's freed buffers are pooled again.
        Backend.TrimMemoryPool();
        // A backend with no device memory of its own (the CPU reports none) has no budget to size from: it renders one frame at a time, as before.
        (long free, long total) = Backend.GetVramInfo();
        if (total <= 0)
        {
            if (plan is not null) throw new NotSupportedException("Cannot verify the PixVid pixel head budget without VRAM telemetry.");
            _head.FramesPerChunk = 1;
            Logs.Info($"{_config.Name}: the pixel head renders 1 frame(s) at a time (the backend reports no device memory).");
            return;
        }
        long budget = plan is null ? ChunkPlanner.SpendableBytes(Backend) - reserved
            : HeadBudget(Math.Min(free, Backend.FreeMemoryBytes()), plan.Workspace, plan.Reserve, reserved, blocks);
        // Only an uncapped, fully preloaded run may retain the legacy single-frame fallback.
        _head.FramesPerChunk = _head.ChunkFramesFor(gridHeight, gridWidth, frames, budget, refuseBelowOneFrame: streamed || plan is not null);
        Logs.Info($"{_config.Name}: the pixel head renders {(_head.FramesPerChunk == 0 ? "the whole clip" : $"{_head.FramesPerChunk} frame(s)")} at a time "
            + $"({ByteFormat.Mb(Math.Max(0, budget))} free for it).");
    }

    internal static long HeadBudget(long free, long workspace, long reserve, long heldAndKv, long blocks)
    {
        long budget = Math.Min(workspace, Math.Max(0, free - reserve)) - heldAndKv;
        if (budget < blocks)
            throw new OutOfMemoryException($"PixVid denoise needs {ByteFormat.Mb(blocks)} beside the clip and text cache. "
                + $"{ByteFormat.Mb(Math.Max(0, budget))} remains after reserving device memory.");
        return budget;
    }

    /// <summary>Frees the transformer's device copies, which a run may have kept for the next one. The transformer stays the caller's.</summary>
    protected override void DisposeCore() => _placement.Free();

    private void Release(BlockStreamingScope? placed, bool placing)
    {
        try
        {
            if (placed is not null) _placement.Close(placed, failed: true);
            else if (placing) _placement.Abandon();
        }
        catch (Exception cleanup)
        {
            Logs.Warning($"{_config.Name}: releasing the transformer after a failed generation also failed: {cleanup.Message}");
        }
        ReclaimAfterFailure(_config.Name);
    }
}
