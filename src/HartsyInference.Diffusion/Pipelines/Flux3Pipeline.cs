using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>FLUX.3 Klein text-to-image, image-to-image, inpaint and reference editing. The prompt is encoded by
/// Qwen3-VL-4B (eight hidden-state taps, padding masked and parked at RoPE position 1), reference images go through
/// the Flux.2 VAE into BN-normalized packed tokens that join both CFG branches, and <see cref="Flux3Transformer"/>
/// denoises under a static flow-match shift. The full build runs true CFG with the conditioning streams computed once;
/// the step-distilled flow-map build runs one pass per step and feeds it the next sigma of the family schedule.</summary>
/// <remarks>The transformer is placed for each run by <see cref="DenoiserPlacement"/>: resident when it fits beside the run's activations,
/// otherwise partly streamed (the BF16 build on a 12 GB card). The text and VAE encoders are off the device by then.</remarks>
public sealed unsafe class Flux3Pipeline : DiffusionPipelineBase
{
    private const string Family = "FLUX.3";

    private readonly Flux3Transformer _transformer;
    private readonly VaeDecoder _vaeDecoder;
    private readonly VaeEncoder? _vaeEncoder;
    private readonly Tensor _bnMean;
    private readonly Tensor _bnVar;
    private readonly float _bnEps;
    private readonly Flux3Config _config;
    private const int CondSlot = 0;
    private const int UncondSlot = 1;

    private readonly CachedPromptTaps _prompts;
    private readonly DenoiserPlacement _placement;

    /// <summary>Creates the pipeline; <paramref name="vaeEncoder"/> is required for img2img, inpaint and references.</summary>
    public Flux3Pipeline(IBackend backend, LlamaStyleEncoder textEncoder, Flux3Transformer transformer, VaeDecoder vaeDecoder,
        VaeEncoder? vaeEncoder, Tensor bnMean, Tensor bnVar, float bnEps = 1e-4f)
        : base(backend)
    {
        ArgumentNullException.ThrowIfNull(textEncoder);
        ArgumentNullException.ThrowIfNull(transformer);
        ArgumentNullException.ThrowIfNull(vaeDecoder);
        ArgumentNullException.ThrowIfNull(bnMean);
        ArgumentNullException.ThrowIfNull(bnVar);
        _transformer = transformer;
        _vaeDecoder = vaeDecoder;
        _vaeEncoder = vaeEncoder;
        _bnMean = bnMean;
        _bnVar = bnVar;
        _bnEps = bnEps;
        _config = transformer.Config;
        _prompts = new CachedPromptTaps(backend, textEncoder, _config.TextEncoderLayers, _config.ContextInDim, Family);
        _placement = new DenoiserPlacement(backend, transformer, transformer.EnumerateWeights, Family);
    }

    /// <inheritdoc cref="DenoiserPlacement.Mode"/>
    public LowVramMode? StreamingMode { get => _placement.Mode; set => _placement.Mode = value; }

    /// <inheritdoc cref="DenoiserPlacement.LastStreamedBlocks"/>
    public int LastStreamedBlocks => _placement.LastStreamedBlocks;

    /// <inheritdoc cref="DenoiserPlacement.PlanningBackendOverride"/>
    internal IBackend? PlacementBackendOverride { get => _placement.PlanningBackendOverride; set => _placement.PlanningBackendOverride = value; }

    /// <summary>The flat part of <see cref="ActivationReserveBytes"/>: GEMM and attention workspace, the RoPE tables and pool slack.</summary>
    private const long ActivationWorkspaceBytes = 768L << 20;

    /// <summary>The device bytes one forward needs beside the transformer's weights, for <paramref name="tokens"/> joint tokens. A block holds
    /// about sixteen hidden-wide rows per token at its stream dtype (its input, the modulated copy, Q, K and V with their rotated copies, the
    /// attention output and the three SwiGLU tensors), and the latent, velocity and final layer add two F32 rows. The precomputed text and
    /// reference streams are allocated before this is compared with free memory.</summary>
    public static long ActivationReserveBytes(long tokens, Flux3Config config, bool f16Stream)
    {
        ArgumentNullException.ThrowIfNull(config);
        return tokens * config.HiddenSize * (16L * (f16Stream ? 2 : 4) + 2L * sizeof(float)) + ActivationWorkspaceBytes;
    }

    /// <summary>Generates an image. <paramref name="negative"/> is encoded only when the full build runs guided
    /// (<c>cfg &gt; 1</c>). <paramref name="referenceImages"/> are <c>[1, 3, H, W]</c> RGB in [-1, 1] with sides that are
    /// multiples of 16, in <c>&lt;ref_image_N&gt;</c> order.</summary>
    public (byte[] rgbData, int width, int height, int seed) Generate(Flux3PromptTokens prompt, Flux3PromptTokens? negative,
        TextToImageRequest request, IReadOnlyList<Tensor>? referenceImages = null, Action<GenerationProgress>? onProgress = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(request);
        using IDisposable seamlessScope = BeginSeamlessTiling(request.SeamlessTiling);
        bool hasReferences = referenceImages is { Count: > 0 };
        if ((request is ImageToImageRequest || hasReferences) && _vaeEncoder is null)
            throw new InvalidOperationException("FLUX.3 image-to-image and reference editing need the Flux.2 VAE encoder.");
        if (hasReferences && referenceImages!.Count > _config.MaxReferenceImages)
            throw new ArgumentException($"FLUX.3 takes at most {_config.MaxReferenceImages} reference images.", nameof(referenceImages));

        int seed = request.Seed ?? SeedGenerator.RandomSeed();
        int steps = request.Steps;
        float cfg = request.CfgScale;
        int reqWidth = request.Width;
        int reqHeight = request.Height;
        int imgH = reqHeight / _config.VaeDownscaleFactor * _config.VaeDownscaleFactor;
        int imgW = reqWidth / _config.VaeDownscaleFactor * _config.VaeDownscaleFactor;
        int patH = imgH / _config.VaeDownscaleFactor;
        int patW = imgW / _config.VaeDownscaleFactor;
        Img2ImgSetup.Plan plan = Img2ImgSetup.Prepare(request, imgH, imgW, steps);
        if (plan.PassThrough)
            return (ImagePostProcessor.TensorToRgbBytes(((ImageToImageRequest)request).SourceImage), imgW, imgH, seed);
        bool guided = !_config.FlowMap && CfgHelper.IsGuidanceActive(cfg);
        if (guided && negative is null)
            throw new ArgumentException("Guided FLUX.3 sampling needs the negative prompt's tokens.", nameof(negative));
        // Everything that can refuse the request resolves before anything is allocated.
        FlowMatchEulerDiscreteScheduler scheduler = new FlowMatchEulerDiscreteScheduler(
            MathF.Exp(request.SigmaShift ?? Flux3Config.ReferenceTimeShiftMu));
        scheduler.SetTimesteps(steps);
        ISampler sampler = FlowMatchSampling.Resolve(request.Scheduler, scheduler, seed, Family, startsFromNoisedInit: plan.StartStep > 0);
        Logs.Info($"{Family} Klein{(_config.FlowMap ? " distilled" : "")}: {imgW}x{imgH}, {steps} steps, "
            + $"cfg={(guided ? cfg : 1f)}, refs={referenceImages?.Count ?? 0}, seed={seed}");
        Stopwatch sw = Stopwatch.StartNew();

        bool masked = plan.MaskPixel is not null;
        Tensor? latent = null;
        Tensor? sourceTokens = null;
        Tensor? packedMask = null;
        Tensor? referenceTokens = null;
        Tensor? weightedCond = null;
        Tensor? weightedUncond = null;
        Flux3ConditionStates? condStates = null;
        Flux3ConditionStates? uncondStates = null;
        BlockStreamingScope? placement = null;
        bool placing = false;
        try
        {
            Tensor condText = EncodePrompt(prompt, CondSlot);
            Tensor? uncondText = guided ? EncodePrompt(negative!, UncondSlot) : null;

            // VAE-encoder phase: references and the init image under one preload, released before the DiT loads. Every
            // output is read back by the host-side packing ops, so the activation reclaim drops nothing still in use.
            bool encodes = hasReferences || request is ImageToImageRequest;
            List<(int Height, int Width)> referenceShapes;
            if (encodes)
                Backend.PreloadWeights(_vaeEncoder!.EnumerateWeights());
            try
            {
                (referenceTokens, referenceShapes) = EncodeReferences(referenceImages);
                (latent, sourceTokens) = BuildInitialLatent(request, scheduler, patH, patW, seed, plan.StartStep, masked);
            }
            finally
            {
                if (encodes)
                {
                    Backend.Sync();
                    Backend.FreeWeights(_vaeEncoder!.EnumerateWeights());
                    Backend.FreeActivations();
                }
            }

            DenoiserProbe.Condition("cond", condText);
            DenoiserProbe.Condition("uncond", uncondText);
            weightedCond = prompt.IsWeighted ? CondTokenWeights.Apply(Backend, condText, null, prompt.Tokens).Cond : null;
            weightedUncond = guided && negative!.IsWeighted ? CondTokenWeights.Apply(Backend, uncondText!, null, negative.Tokens).Cond : null;
            DenoiserProbe.Condition("cond.weighted", weightedCond);
            DenoiserProbe.Condition("uncond.weighted", weightedUncond);
            DenoiserProbe.Condition("ref", referenceTokens);
            Flux3ConditionInput condInput = new Flux3ConditionInput(weightedCond ?? condText, referenceTokens, referenceShapes);
            Flux3ConditionInput? uncondInput = guided
                ? new Flux3ConditionInput(weightedUncond ?? uncondText!, referenceTokens, referenceShapes) : null;
            if (masked)
            {
                int latH = imgH / 8, latW = imgW / 8;
                using Tensor latentMask = MaskBlendUtilities.DownsampleMaskAreaAverage(plan.MaskPixel!, latH, latW);
                packedMask = MaskBlendUtilities.PackLatentMask2x2(latentMask, latH, latW);
            }

            if (_transformer.PlanPass(hasReferences))
                _placement.Free();
            placing = true;
            if (!_config.FlowMap)
                (condStates, uncondStates) = PrecomputeConditioning(condInput, uncondInput);
            long tokens = (long)patH * patW + condInput.ReferenceTokenCount + Math.Max(condText.Shape[1], uncondText?.Shape[1] ?? 0);
            placement = _placement.Open(ActivationReserveBytes(tokens, _config, Flux3Transformer.RunsF16Stream(Backend)), tokens);
            float[] timestepTable = scheduler.Timesteps.ToArray();
            TwoPassCfgPredictor<Branch> predictor = new TwoPassCfgPredictor<Branch>(PredictionType.FlowVelocity, (x, sigma, stepIndex, branch) =>
            {
                float t = stepIndex < steps && sigma == scheduler.SigmaAt(stepIndex) ? timestepTable[stepIndex] / 1000f : sigma;
                float? target = _config.FlowMap ? NextScheduleSigma(sampler.Sigmas, sigma) : null;
                return _transformer.Forward(Backend, x, patH, patW, t, branch.Input, branch.States, target);
            }, new Branch(condInput, condStates), guided ? new Branch(uncondInput!, uncondStates) : null, cfg);

            for (int i = plan.StartStep; i < steps; i++)
            {
                Stopwatch stepSw = Stopwatch.StartNew();
                if (i == plan.StartStep)
                    sampler.Reset(latent.Shape);
                sampler.Step(Backend, latent, predictor, i);
                if (masked)
                    BlendSource(latent, sourceTokens!, packedMask!, sampler.Sigmas[i + 1], seed + i + 1, patH, patW);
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
            placing = false;
            _placement.Close(placed, failed: false);
        }
        catch
        {
            latent?.Dispose();
            try
            {
                if (placement is not null)
                    _placement.Close(placement, failed: true);
                else if (placing)
                    _placement.Abandon();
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
            condStates?.Dispose();
            uncondStates?.Dispose();
            weightedCond?.Dispose();
            weightedUncond?.Dispose();
            referenceTokens?.Dispose();
            sourceTokens?.Dispose();
            packedMask?.Dispose();
        }

        byte[] rgb;
        try
        {
            Tensor vaeLatent;
            using (Tensor finalLatent = latent)
            {
                vaeLatent = Flux2LatentOps.FromPackedTokens(Backend, finalLatent, patH, patW, _bnMean, _bnVar, _bnEps,
                    _config.VaeLatentChannels, _config.PatchSize);
            }
            Tensor image;
            using (vaeLatent)
            {
                image = _vaeDecoder.DecodeTiled(Backend, vaeLatent);
            }
            using (image)
            {
                if (masked && ((ImageToImageRequest)request).RecompositeAtEnd)
                    MaskBlendUtilities.BlendChannelsInPlace(image, ((ImageToImageRequest)request).SourceImage, plan.MaskPixel!);
                rgb = ImagePostProcessor.TensorToRgbBytes(image);
            }
        }
        catch
        {
            ReclaimAfterFailure(Family);
            throw;
        }
        Backend.FreeActivations();
        Logs.Info($"{Family} generation complete in {sw.ElapsedMilliseconds}ms (seed={seed})");
        return (rgb, imgW, imgH, seed);
    }

    /// <inheritdoc/>
    protected override void DisposeCore() => _prompts.Dispose();

    /// <summary>One prompt through the eight Qwen3-VL taps, cached per slot; a miss evicts the DiT first.</summary>
    private Tensor EncodePrompt(Flux3PromptTokens prompt, int slot) =>
        _prompts.Encode(slot, prompt.Tokens.Tokens, prompt.Padding, _placement.Free);

    /// <summary>The guided build's text and reference streams for both CFG branches. Their blocks run only here, so they are on the device only
    /// here, and the loop's placement is sized without them.</summary>
    private (Flux3ConditionStates Cond, Flux3ConditionStates? Uncond) PrecomputeConditioning(Flux3ConditionInput cond, Flux3ConditionInput? uncond)
    {
        bool withReferences = cond.ReferenceTokens is not null;
        // The image and joint blocks an earlier run left on the device were placed without these.
        long blockBytes = _transformer.EnumerateConditioningBlocks(withReferences).Sum(static w => w.DType.ComputeByteCount(w.ElementCount));
        long tokens = Math.Max(cond.TextFeatures.Shape[1], uncond?.TextFeatures.Shape[1] ?? 0) + cond.ReferenceTokenCount;
        _placement.MakeRoom(blockBytes + ActivationReserveBytes(tokens, _config, Flux3Transformer.RunsF16Stream(Backend)));
        Backend.PreloadWeights(_transformer.EnumerateSharedWeights().Concat(_transformer.EnumerateConditioningBlocks(withReferences)));
        Flux3ConditionStates? condStates = null, uncondStates = null;
        try
        {
            condStates = _transformer.PrecomputeConditioning(Backend, cond);
            uncondStates = uncond is null ? null : _transformer.PrecomputeConditioning(Backend, uncond);
            Backend.Sync();
            Backend.FreeWeights(_transformer.EnumerateConditioningBlocks(withReferences));
            return (condStates, uncondStates);
        }
        catch
        {
            condStates?.Dispose();
            uncondStates?.Dispose();
            throw;
        }
    }

    /// <summary>One CFG branch's conditioning: the text and reference input, and its precomputed states (null for the distilled build).</summary>
    private sealed record Branch(Flux3ConditionInput Input, Flux3ConditionStates? States);

    /// <summary>VAE-encodes each reference and concatenates their packed tokens in order. The result is host-resident, so the caller's
    /// activation sweep after the VAE phase cannot drop it.</summary>
    private (Tensor? Tokens, List<(int Height, int Width)> Shapes) EncodeReferences(IReadOnlyList<Tensor>? images)
    {
        if (images is not { Count: > 0 })
            return (null, []);
        ReferenceLatentTokens[] encoded = Flux2ReferenceEncoder.Encode(Backend, _vaeEncoder!, images, _bnMean, _bnVar, _bnEps,
            _config.PatchSize, _config.VaeDownscaleFactor, Family);
        List<(int Height, int Width)> shapes = [.. encoded.Select(static part => (part.Height, part.Width))];
        if (encoded.Length == 1)
            return (encoded[0].Tokens, shapes);
        try
        {
            Tensor joined = new Tensor(new TensorShape(1, encoded.Sum(static part => part.Tokens.Shape[1]), _config.InChannels), DType.F32);
            Backend.Concat(joined, [.. encoded.Select(static part => part.Tokens)], 1);
            _ = joined.DataPointer;
            return (joined, shapes);
        }
        finally
        {
            foreach (ReferenceLatentTokens part in encoded) part.Tokens.Dispose();
        }
    }

    /// <summary>Initial packed latent: noise for text-to-image; for img2img the encoded source noised at
    /// <c>sigma[startStep]</c>, also returning the clean source tokens when a masked inpaint must keep blending.</summary>
    private (Tensor Latent, Tensor? Source) BuildInitialLatent(TextToImageRequest request, FlowMatchEulerDiscreteScheduler scheduler,
        int patH, int patW, int seed, int startStep, bool keepSource)
    {
        using Tensor noise = TakeOrCreateNoise(request, new TensorShape(1, _config.InChannels, patH, patW), seed);
        Tensor packedNoise = Flux2LatentOps.PackHost(noise);
        if (request is not ImageToImageRequest img2img)
            return (packedNoise, null);
        using Tensor vaeLatent = _vaeEncoder!.Encode(Backend, img2img.SourceImage);
        Tensor source = Flux2LatentOps.ToPackedTokensHost(vaeLatent, _bnMean, _bnVar, _bnEps, _config.PatchSize);
        Tensor noised = new Tensor(packedNoise.Shape, DType.F32);
        scheduler.AddNoise(noised, source, packedNoise, startStep);
        packedNoise.Dispose();
        if (keepSource)
            return (noised, source);
        source.Dispose();
        return (noised, null);
    }

    /// <summary>Holds the unmasked region on the source's own trajectory after a sampler step: the source is re-noised
    /// at <paramref name="sigma"/>, the level the sampler just reached (clean after the last step), and blended in under
    /// the mask. The latent comes to the host first, so the next forward uploads the blended values rather than the
    /// step's device copy.</summary>
    private void BlendSource(Tensor latent, Tensor source, Tensor packedMask, float sigma, int noiseSeed, int patH, int patW)
    {
        Backend.OffloadActivation(latent);
        if (sigma <= 0f)
        {
            MaskBlendUtilities.BlendPackedInPlace(latent, source, packedMask);
            return;
        }
        using Tensor freshNoise = SeedGenerator.CreateNoise(new TensorShape(1, _config.InChannels, patH, patW), noiseSeed);
        using Tensor freshPacked = Flux2LatentOps.PackHost(freshNoise);
        using Tensor noisedSource = new Tensor(latent.Shape, DType.F32);
        FlowMatchEulerDiscreteScheduler.AddNoiseAtSigma(noisedSource, source, freshPacked, sigma);
        MaskBlendUtilities.BlendPackedInPlace(latent, noisedSource, packedMask);
    }

    /// <summary>The flow map's jump target: the sigma after the schedule entry nearest <paramref name="sigma"/>. This is
    /// ComfyUI's rule over <c>sample_sigmas</c>, the schedule the sampler actually runs, so a sub-step evaluation
    /// (Heun's corrector, a midpoint) and a re-spaced schedule both get the target ComfyUI gives them.</summary>
    public static float NextScheduleSigma(IReadOnlyList<float> schedule, float sigma)
    {
        ArgumentNullException.ThrowIfNull(schedule);
        int nearest = 0;
        float best = float.MaxValue;
        for (int i = 0; i < schedule.Count; i++)
        {
            float distance = MathF.Abs(schedule[i] - sigma);
            if (distance < best)
            {
                best = distance;
                nearest = i;
            }
        }
        return schedule[Math.Min(nearest + 1, schedule.Count - 1)];
    }
}
