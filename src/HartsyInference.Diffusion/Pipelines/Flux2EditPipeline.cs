using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Guidance;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>FLUX.2 Klein reference-image editing, the way diffusers' <c>Flux2KleinPipeline</c> runs it with an input image:
/// the reference is VAE-encoded to packed tokens, appended to the target tokens, shares the timestep embedding and sits at
/// its own RoPE T coordinate (10, 20, ... for the references, 0 for the target). Guidance is true CFG against a negative
/// prompt (the empty prompt in diffusers), run as two batch-1 passes, and only the target tokens' velocity is stepped.
/// Open Vision Banana runs on this: its prompts are tasks (segmentation, depth, normals) and its answer is a painted image.
/// Without references it is plain Klein text-to-image with CFG, which the base (non-distilled) builds use.</summary>
/// <remarks>The DiT's blocks are placed by <see cref="BlockStreamingScope"/> for each run: all of them resident when they fit beside the
/// run's activations, otherwise a resident prefix and a streamed remainder (the 9B on a 12 GB card). The text encoder and the VAE
/// encoder are released before the placement, so the DiT is sized against a card that holds neither.</remarks>
public sealed unsafe class Flux2EditPipeline : DiffusionPipelineBase
{
    /// <summary>The T coordinate spacing between the target and each reference (diffusers' <c>scale</c>).</summary>
    public const float ReferenceTimeScale = 10f;

    private const string Family = "FLUX.2 reference edit";
    /// <summary>The prompt cache slot of the prompt; <see cref="UncondSlot"/> holds the negative.</summary>
    internal const int CondSlot = 0;

    /// <summary>The prompt cache slot of the negative prompt.</summary>
    internal const int UncondSlot = 1;

    private readonly Flux2Transformer _transformer;
    private readonly VaeDecoder _vaeDecoder;
    private readonly VaeEncoder _vaeEncoder;
    private readonly Tensor _bnMean;
    private readonly Tensor _bnVar;
    private readonly float _bnEps;
    private readonly Flux2Config _config;
    private readonly CachedPromptTaps _prompts;
    // The DiT blocks a fully resident run left on the device for the next one (the VRAM profile keeps models resident). A streamed run frees
    // every block when it ends, so its pin is replaced by an unsized one.
    private ResidentPrefixPin _denoiserPin = new();

    /// <summary>Creates the pipeline. Every component is borrowed; the caller owns and disposes them.</summary>
    public Flux2EditPipeline(IBackend backend, LlamaStyleEncoder textEncoder, Flux2Transformer transformer, VaeDecoder vaeDecoder,
        VaeEncoder vaeEncoder, Tensor bnMean, Tensor bnVar, Flux2Config config, int[] textEncoderLayers, float bnEps = 1e-4f)
        : base(backend)
    {
        ArgumentNullException.ThrowIfNull(textEncoder);
        ArgumentNullException.ThrowIfNull(transformer);
        ArgumentNullException.ThrowIfNull(vaeDecoder);
        ArgumentNullException.ThrowIfNull(vaeEncoder);
        ArgumentNullException.ThrowIfNull(bnMean);
        ArgumentNullException.ThrowIfNull(bnVar);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(textEncoderLayers);
        _transformer = transformer;
        _vaeDecoder = vaeDecoder;
        _vaeEncoder = vaeEncoder;
        _bnMean = bnMean;
        _bnVar = bnVar;
        _bnEps = bnEps;
        _config = config;
        _prompts = new CachedPromptTaps(backend, textEncoder, textEncoderLayers, config.ContextInDim, Family);
    }

    /// <summary>Pins the block placement instead of the backend's resolved policy: <see cref="LowVramMode.ForceOn"/> streams every block,
    /// <see cref="LowVramMode.ForceOff"/> keeps them all resident. Null (the default) follows the policy.</summary>
    public LowVramMode? StreamingMode { get; set; }

    /// <summary>The DiT, for a parity test that taps its stages.</summary>
    internal Flux2Transformer Transformer => _transformer;

    /// <summary>The blocks the last denoise loop streamed; 0 when it ran fully resident.</summary>
    public int LastStreamedBlocks { get; private set; }

    /// <summary>The backend the DiT's placement is planned and freed on; the pipeline's own unless a test substitutes one that reports a
    /// streaming cache and a free-memory figure, which the CPU backend has neither of.</summary>
    internal IBackend? PlacementBackendOverride { get; set; }

    private IBackend PlacementBackend => PlacementBackendOverride ?? Backend;

    /// <summary>The flat part of <see cref="ActivationReserveBytes"/>: GEMM and attention workspace, the RoPE tables and pool slack. The
    /// measured loops needed 0.18 GiB (4B) and 0.29 GiB (9B) beyond the per-token part; the rest is margin.</summary>
    public const long ActivationWorkspaceBytes = 768L << 20;

    /// <summary>The device bytes one forward needs beside the DiT's weights, for <paramref name="textTokens"/> text tokens and
    /// <paramref name="imageTokens"/> image tokens (the target grid plus every reference grid). The single-stream block sets the peak: its
    /// input, the modulated copy, Q, K and V with their rotated copies, the attention output and the three SwiGLU tensors are live together,
    /// about sixteen hidden-wide rows per token at the block dtype. Three F32 rows per token cover the embedders and the final layer.
    /// Checked on an RTX 3060 at 1024x768 with one reference (6,656 tokens, F16 blocks): over 28 steps the 4B loop peaked 1.02 GiB above its
    /// resident weights against 0.84 GiB of per-token rows here, and the streamed 9B loop about 1.41 GiB against 1.12 GiB.
    /// <paramref name="f16Blocks"/> is whether the block loop runs in F16: <see cref="Flux2Transformer.F16BlockLoop"/> for a loaded
    /// transformer; the planner, which has none, passes the knob the load will read.</summary>
    public static long ActivationReserveBytes(long textTokens, long imageTokens, Flux2Config config, bool f16Blocks)
    {
        ArgumentNullException.ThrowIfNull(config);
        long tokens = textTokens + imageTokens;
        long blockBytes = f16Blocks ? 2 : 4;
        return 16L * tokens * config.HiddenSize * blockBytes + 3L * tokens * config.HiddenSize * sizeof(float) + ActivationWorkspaceBytes;
    }

    /// <summary>The T coordinate of every grid: the target at 0, then reference <c>i</c> at <c>10 + 10·i</c>.</summary>
    public static float[] GridTimes(int referenceCount)
    {
        float[] times = new float[referenceCount + 1];
        for (int i = 0; i < referenceCount; i++)
            times[i + 1] = ReferenceTimeScale + ReferenceTimeScale * i;
        return times;
    }

    /// <summary>Generates the target image. <paramref name="references"/> are <c>[1, 3, H, W]</c> RGB in [-1, 1] and must be
    /// the target's size (<paramref name="request"/> width and height, rounded down to the VAE's multiple); none runs
    /// text-to-image. A <paramref name="negative"/> prompt is required when guidance is active (<c>CfgScale &gt; 1</c>).
    /// Honours <see cref="TextToImageRequest.InitialNoise"/>, <see cref="TextToImageRequest.Seed"/>,
    /// <see cref="TextToImageRequest.Scheduler"/> and <see cref="TextToImageRequest.SigmaShift"/> (the schedule's mu).
    /// A prompt's <see cref="IrisZPrompt.Weights"/> scale its tokens' features after the encode (<see cref="Prompting.CondTokenWeights"/>).</summary>
    public (byte[] Rgb, int Width, int Height, int Seed) Edit(IrisZPrompt prompt, IrisZPrompt? negative,
        IReadOnlyList<Tensor> references, TextToImageRequest request, Action<GenerationProgress>? onProgress = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(request);
        bool guided = CfgHelper.IsGuidanceActive(request.CfgScale);
        if (guided && negative is null)
            throw new ArgumentException($"{Family} needs a negative prompt when CfgScale is {request.CfgScale} (above 1).", nameof(negative));
        // Text first: the encoder cannot sit beside a resident transformer, so a prompt the cache does not hold frees the blocks an earlier
        // run kept. The cache owns both tensors. A failure after the encode reclaims in EditFromTokens; one inside the encode reclaims here.
        Tensor cond;
        Tensor? uncond = null;
        try
        {
            cond = EncodePrompt(CondSlot, prompt);
            if (guided)
                uncond = EncodePrompt(UncondSlot, negative!);
        }
        catch
        {
            ReclaimAfterFailure(Family);
            throw;
        }
        // The cache is keyed on token ids alone, which a weighted prompt shares with the plain one, so weights go on a per-request copy.
        using Tensor? weightedCond = ApplyWeights(cond, prompt.Weights);
        using Tensor? weightedUncond = ApplyWeights(uncond, negative?.Weights);
        return EditEncoded(weightedCond ?? cond, weightedUncond ?? uncond, references, request, onProgress);
    }

    private Tensor? ApplyWeights(Tensor? features, Prompting.WeightedTokenSequence? weights) =>
        features is null || weights is null ? null : Prompting.CondTokenWeights.Apply(Backend, features, null, weights).Cond;

    /// <summary><see cref="Edit"/> from already-encoded conditioning: <paramref name="cond"/> and
    /// <paramref name="uncond"/> are <c>[1, L, context]</c> and stay the caller's. <paramref name="uncond"/> is required
    /// when guidance is active.</summary>
    public (byte[] Rgb, int Width, int Height, int Seed) EditEncoded(Tensor cond, Tensor? uncond,
        IReadOnlyList<Tensor> references, TextToImageRequest request, Action<GenerationProgress>? onProgress = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(cond);
        ArgumentNullException.ThrowIfNull(references);
        ArgumentNullException.ThrowIfNull(request);
        int factor = _config.VaeDownscaleFactor;
        int patW = request.Width / factor, patH = request.Height / factor;
        if (patW < 1 || patH < 1)
            throw new ArgumentException($"{Family} needs at least {factor} pixels on a side; got {request.Width}x{request.Height}.");
        int width = patW * factor, height = patH * factor;
        foreach (Tensor reference in references)
        {
            ArgumentNullException.ThrowIfNull(reference, nameof(references));
            if (reference.Shape.Rank != 4 || reference.Shape[0] != 1 || reference.Shape[1] != 3
                || reference.Shape[2] != height || reference.Shape[3] != width)
            {
                throw new ArgumentException(
                    $"{Family} reference images must be [1, 3, {height}, {width}], the target's size; got {reference.Shape}.",
                    nameof(references));
            }
        }
        if (CfgHelper.IsGuidanceActive(request.CfgScale) && uncond is null)
        {
            throw new ArgumentException(
                $"{Family} needs unconditional conditioning when CfgScale is {request.CfgScale} (above 1).", nameof(uncond));
        }
        ReferenceLatentTokens[]? referenceTokens = null;
        try
        {
            if (references.Count > 0)
                referenceTokens = EncodeReferences(references);
            return EditFromTokens(cond, uncond, referenceTokens ?? [], request, onProgress);
        }
        finally
        {
            if (referenceTokens is not null)
            {
                foreach (ReferenceLatentTokens reference in referenceTokens) reference.Tokens.Dispose();
            }
        }
    }

    /// <summary><see cref="EditEncoded"/> from reference tokens that are already packed and BatchNorm-normalized
    /// (<see cref="Flux2ReferenceEncoder"/>'s output): each is <c>[1, H·W, in_channels]</c> on the target's patch grid. They
    /// stay the caller's.</summary>
    public (byte[] Rgb, int Width, int Height, int Seed) EditFromTokens(Tensor cond, Tensor? uncond,
        IReadOnlyList<ReferenceLatentTokens> referenceTokens, TextToImageRequest request, Action<GenerationProgress>? onProgress = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(cond);
        ArgumentNullException.ThrowIfNull(referenceTokens);
        ArgumentNullException.ThrowIfNull(request);
        int factor = _config.VaeDownscaleFactor;
        int patW = request.Width / factor, patH = request.Height / factor;
        if (patW < 1 || patH < 1)
            throw new ArgumentException($"{Family} needs at least {factor} pixels on a side; got {request.Width}x{request.Height}.");
        int width = patW * factor, height = patH * factor;
        foreach (ReferenceLatentTokens reference in referenceTokens)
        {
            reference.Validate(_config.InChannels, Family);
            if (reference.Height != patH || reference.Width != patW)
            {
                throw new ArgumentException(
                    $"{Family} reference tokens must cover the target's {patH}x{patW} patch grid; got {reference.Height}x{reference.Width}.",
                    nameof(referenceTokens));
            }
        }
        int steps = request.Steps;
        float cfg = request.CfgScale;
        bool guided = CfgHelper.IsGuidanceActive(cfg);
        if (guided && uncond is null)
            throw new ArgumentException($"{Family} needs unconditional conditioning when CfgScale is {cfg} (above 1).", nameof(uncond));
        int seed = request.Seed ?? SeedGenerator.RandomSeed();
        int gridTokens = patH * patW;
        Logs.Info($"{Family}: {width}x{height}, {referenceTokens.Count} reference(s), {steps} steps, cfg={cfg}, seed={seed}");
        Stopwatch sw = Stopwatch.StartNew();

        Tensor? latent = null;
        BlockStreamingScope? placement = null;
        bool placing = false;
        try
        {
            DenoiserProbe.Condition("cond", cond);
            DenoiserProbe.Condition("uncond", uncond);

            TensorShape noiseShape = new TensorShape(1, _config.InChannels, patH, patW);
            using (Tensor noise = TakeOrCreateNoise(request, noiseShape, seed))
                latent = Flux2LatentOps.PackHost(noise);

            // An explicit shift is the schedule's mu, as for FLUX.2; otherwise diffusers' empirical mu on the TARGET tokens.
            double mu = request.SigmaShift ?? FlowMatchEulerDiscreteScheduler.EmpiricalMu(gridTokens, steps);
            FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMu(mu);
            scheduler.SetTimesteps(steps);
            ISampler sampler = FlowMatchSampling.Resolve(request.Scheduler, scheduler, seed, Family);

            float[] gridTimes = GridTimes(referenceTokens.Count);
            Tensor[] referenceParts = referenceTokens.Select(r => r.Tokens).ToArray();
            placing = true;
            placement = PlaceDenoiser(cond.Shape[1], (long)gridTimes.Length * gridTokens);
            LastStreamedBlocks = placement.StreamedBlocks;
            TwoPassCfgPredictor<Tensor> predictor = new TwoPassCfgPredictor<Tensor>(PredictionType.FlowVelocity,
                (x, sigma, _, text) => Predict(x, referenceParts, sigma, text, gridTimes, patH, patW), cond, guided ? uncond : null, cfg);
            for (int i = 0; i < steps; i++)
            {
                Stopwatch stepSw = Stopwatch.StartNew();
                if (i == 0)
                    sampler.Reset(latent.Shape);
                sampler.Step(Backend, latent, predictor, i);
                placement.EndStep();
                stepSw.Stop();
                Logs.Debug($"{Family} step {i + 1}/{steps} done in {stepSw.ElapsedMilliseconds}ms");
                if (onProgress is not null)
                {
                    using Tensor preview = Flux2LatentOps.FromPackedTokens(Backend, latent, patH, patW, _bnMean, _bnVar, _bnEps,
                        _config.VaeLatentChannels, _config.PatchSize);
                    onProgress(new GenerationProgress(i + 1, steps, stepSw.Elapsed.TotalMilliseconds)
                    {
                        Latent = preview,
                        LatentArch = LatentArchitecture.Flux2,
                    });
                }
            }
            BlockStreamingScope placed = placement;
            placement = null;
            ReleaseDenoiser(placed, failed: false);

            byte[] rgb = DecodeLatent(latent, patH, patW);
            Logs.Info($"{Family} complete in {sw.ElapsedMilliseconds}ms (seed={seed})");
            return (rgb, width, height, seed);
        }
        catch
        {
            try
            {
                if (placement is not null)
                    ReleaseDenoiser(placement, failed: true);
                else if (placing)
                    AbandonPlacement();
            }
            catch (Exception cleanup)
            {
                Logs.Warning($"{Family}: releasing the transformer after a failed generation also failed: {cleanup.Message}");
            }
            ReclaimAfterFailure(Family);
            throw;
        }
        finally
        {
            latent?.Dispose();
        }
    }

    /// <summary>Places the DiT for one denoise loop. The headroom is the forward's activations; the streaming window is kept free only when
    /// a block streams, so a DiT that fits beside its activations stays resident.</summary>
    private BlockStreamingScope PlaceDenoiser(long textTokens, long imageTokens)
    {
        long headroom = ActivationReserveBytes(textTokens, imageTokens, _config, _transformer.F16BlockLoop);
        BlockStreamingScope placement = BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = PlacementBackend,
            Denoiser = _transformer,
            ModelName = Family,
            HeadroomBytes = headroom,
            StreamingWindowBytes = StreamingWindow.Bytes(_transformer, BlockStreamingOptions.DefaultPrefetchAhead),
            Mode = PlacementMode(headroom),
            Pin = _denoiserPin,
            TokenLoad = textTokens + imageTokens,
        });
        if (placement.Streaming)
            LogStreamedHostMemory(placement.StreamedBlocks);
        return placement;
    }

    /// <summary>The host memory below which a streamed run is warned about: with less available the copies page.</summary>
    private const long LowHostMemoryBytes = 2L << 30;

    /// <summary>One line on host memory when blocks stream. A streamed DiT is not smaller on the host: every block stays in host RAM for
    /// the whole loop and is copied to the device each forward, so a host short of RAM pages and every step slows. The engine's host
    /// check refuses a run whose copies cannot fit before it loads; this line says what this run holds and what the machine has left.</summary>
    private void LogStreamedHostMemory(int streamedBlocks)
    {
        try
        {
            long ditBytes = 0;
            foreach (Tensor weight in _transformer.EnumerateWeights())
                ditBytes += weight.DType.ComputeByteCount(weight.ElementCount);
            using Process self = Process.GetCurrentProcess();
            long? available = HostMemoryInfo.AvailableBytes();
            string line = $"[VRAM] {Family}: {streamedBlocks} blocks stream from host memory. Host RAM: the DiT keeps {ByteFormat.Mb(ditBytes)} for the " +
                $"whole run, this process has {ByteFormat.Mb(self.PrivateMemorySize64)} committed, and " +
                $"{(available is long free ? ByteFormat.Mb(free) : "an unknown amount")} is available on the machine.";
            if (available is long left && left < LowHostMemoryBytes)
                Logs.Warning(line + " That is too little: the streamed copies will page and every step will be slow.");
            else
                Logs.Info(line);
        }
        catch (Exception probe)
        {
            // A diagnostic line must not fail the run it describes.
            Logs.Debug($"{Family}: host memory could not be read: {probe.Message}");
        }
    }

    /// <summary>The mode the placement is opened with: <see cref="StreamingMode"/>, except for a DiT left on the device by a run the scope
    /// did not size (no streaming cache, or a policy that forbids streaming). Its pin has no sized token load, so the scope would free every
    /// block and upload them again; when this run's activations fit beside it and nothing forces a stream, it stays where it is.</summary>
    private LowVramMode? PlacementMode(long headroom)
    {
        if (!_denoiserPin.Resident || _denoiserPin.PinnedBlocks >= 0)
            return StreamingMode;
        IBackend backend = PlacementBackend;
        LowVramMode resolved = StreamingMode ?? new VramPlanner(backend.StreamingCache, Family, backend).Mode;
        if (resolved != LowVramMode.Auto)
            return StreamingMode;
        backend.TrimMemoryPool();
        return backend.FreeMemoryBytes() >= headroom ? LowVramMode.ForceOff : StreamingMode;
    }

    /// <summary>Ends a denoise loop's placement. A fully resident DiT stays on the device when the VRAM profile keeps models resident. A
    /// streamed one is freed whole, and so is any DiT after a failure: the prefix was sized to leave only the loop's headroom, which the
    /// decode, the next run's VAE encode and a retry all need. The free runs even when ending the placement throws.</summary>
    private void ReleaseDenoiser(BlockStreamingScope placement, bool failed)
    {
        bool freeWhole = placement.Streaming || failed;
        bool keep = false;
        try
        {
            placement.Dispose();
            if (!freeWhole)
                keep = VramLevers.KeepResident(Backend);
        }
        finally
        {
            if (keep)
            {
                _denoiserPin.Resident = true;
            }
            else
            {
                try
                {
                    // The loop's device work reads the blocks, so it finishes before they are freed, also when ending the placement threw.
                    Backend.Sync();
                }
                finally
                {
                    FreeDenoiser();
                    if (freeWhole)
                        PlacementBackend.TrimMemoryPool();
                }
            }
        }
    }

    /// <summary>Cleans up after <see cref="PlaceDenoiser"/> threw: there is no scope to dispose, but the shared weights, part of the prefix
    /// or the first streamed blocks may already be on the device.</summary>
    private void AbandonPlacement()
    {
        _transformer.BeforeBlockForward = null;
        try
        {
            Backend.Sync();
        }
        finally
        {
            FreeDenoiser();
            PlacementBackend.TrimMemoryPool();
        }
    }

    /// <summary>Frees every DiT weight on the device and forgets the placement that put them there.</summary>
    private void FreeDenoiser()
    {
        PlacementBackend.FreeWeights(_transformer.EnumerateWeights());
        _denoiserPin = new ResidentPrefixPin();
    }

    /// <summary>The <c>[1, L, context]</c> features of <paramref name="prompt"/> in cache <paramref name="slot"/>, owned by the cache.</summary>
    internal Tensor EncodePrompt(int slot, IrisZPrompt prompt) => _prompts.Encode(slot, prompt.Tokens, prompt.Padding, FreeDenoiser);

    /// <summary>Each <c>[1, 3, H, W]</c> reference as packed, normalized tokens the caller disposes; the VAE encoder is resident only here.</summary>
    internal ReferenceLatentTokens[] EncodeReferences(IReadOnlyList<Tensor> references)
    {
        Backend.PreloadWeights(_vaeEncoder.EnumerateWeights());
        try
        {
            return Flux2ReferenceEncoder.Encode(Backend, _vaeEncoder, references, _bnMean, _bnVar, _bnEps,
                _config.PatchSize, _config.VaeDownscaleFactor, Family);
        }
        finally
        {
            Backend.Sync();
            Backend.FreeWeights(_vaeEncoder.EnumerateWeights());
            Backend.FreeActivations();
        }
    }

    /// <summary>The packed <c>[1, patH·patW, in_channels]</c> latent un-normalized, unpacked and VAE-decoded to RGB bytes.</summary>
    internal byte[] DecodeLatent(Tensor packed, int patH, int patW)
    {
        using Tensor vaeLatent = Flux2LatentOps.FromPackedTokens(Backend, packed, patH, patW, _bnMean, _bnVar, _bnEps,
            _config.VaeLatentChannels, _config.PatchSize);
        using Tensor image = _vaeDecoder.DecodeTiled(Backend, vaeLatent);
        return ImagePostProcessor.TensorToRgbBytes(image);
    }

    /// <inheritdoc/>
    protected override void DisposeCore() => _prompts.Dispose();

    /// <summary>The target tokens' velocity for one prompt: <c>[x, references...]</c> through the transformer, then the
    /// first grid's rows.</summary>
    private Tensor Predict(Tensor x, Tensor[] referenceParts, float sigma, Tensor text, float[] gridTimes, int patH, int patW)
    {
        int gridTokens = patH * patW;
        if (referenceParts.Length == 0)
            return _transformer.ForwardWithReferences(Backend, x, text, sigma, patH, patW, gridTimes);
        using Tensor tokens = new Tensor(new TensorShape(1, (long)gridTimes.Length * gridTokens, _config.InChannels), DType.F32);
        Tensor[] parts = new Tensor[referenceParts.Length + 1];
        parts[0] = x;
        Array.Copy(referenceParts, 0, parts, 1, referenceParts.Length);
        Backend.Concat(tokens, parts, 1);
        using Tensor velocity = _transformer.ForwardWithReferences(Backend, tokens, text, sigma, patH, patW, gridTimes);
        Tensor target = new Tensor(new TensorShape(1, gridTokens, velocity.Shape[2]), DType.F32);
        Backend.SliceRows(target, velocity, 0);
        return target;
    }
}
