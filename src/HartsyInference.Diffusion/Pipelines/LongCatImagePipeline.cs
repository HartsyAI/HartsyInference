using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>LongCat-Image (Meituan) text-to-image pipeline. It is the Flux pipeline's shape with a different conditioner: the
/// last hidden state of Qwen2.5-VL-7B-Instruct (<see cref="LlamaStyleEncoder"/>) feeds a <see cref="FluxTransformer"/> built from
/// <see cref="FluxConfig.LongCatImage"/> (no pooled-text vector, no guidance embedding, LongCat position ids); the 16-channel
/// Flux VAE decodes. Sampling follows diffusers' <c>LongCatImagePipeline</c>: flow-match Euler with the dynamic shift, and a
/// per-token CFG renorm that only ever shrinks a token (<see cref="CfgHelper.ApplyCfgNormalized"/> clamped to 1).</summary>
public sealed unsafe class LongCatImagePipeline : DiffusionPipelineBase
{
    /// <summary>Text rows the DiT always receives: the prompt truncated or padded to this length, pads included and unmasked.</summary>
    public const int TextTokens = 512;

    /// <summary>One packed token is 16x16 pixels: VAE factor 8, then the 2x2 pack.</summary>
    public const int PixelsPerToken = 16;

    private readonly LlamaStyleEncoder _textEncoder;
    private readonly FluxTransformer _transformer;
    private readonly VaeDecoder _vaeDecoder;
    private bool _ditResident;

    /// <summary>Creates the pipeline; the caller keeps the components' lifetimes.</summary>
    public LongCatImagePipeline(IBackend backend, LlamaStyleEncoder textEncoder, FluxTransformer transformer, VaeDecoder vaeDecoder)
        : base(backend)
    {
        _textEncoder = textEncoder;
        _transformer = transformer;
        _vaeDecoder = vaeDecoder;
    }

    /// <summary>mu of the dynamic shift at the smallest image (256 tokens). The base model's scheduler config uses 0.5; Edit-Turbo's uses 1.15.</summary>
    public double BaseShift { get; init; } = 0.5;

    /// <summary>mu of the dynamic shift at 4096 tokens (1.15). Equal to <see cref="BaseShift"/> for a build whose shift does not depend on the size.</summary>
    public double MaxShift { get; init; } = 1.15;

    /// <summary>Whether the guided velocity is renormalized per token (the text-to-image default); an edit build runs plain CFG.</summary>
    public bool CfgRenorm { get; init; } = true;

    /// <summary>The Qwen2.5-VL vision tower over the same language tower, required to edit (the reference image joins the prompt as vision tokens).</summary>
    public Qwen25VlMultimodalEncoder? MultimodalEncoder { get; init; }

    /// <summary>The VAE encoder half, required to edit (the reference image rides behind the target tokens as latents).</summary>
    public VaeEncoder? VaeEncoder { get; init; }

    /// <summary>Generates one image. <paramref name="negative"/> is read only when the request's CFG scale is above 1. With <paramref name="edit"/> the reference image conditions the result and sets its size (the request's width and height are not read); the prompt tokens then carry the reference's vision placeholders.</summary>
    public (byte[] rgbData, int width, int height, int seed) GenerateFromTokens(
        LongCatImagePromptTokens positive,
        LongCatImagePromptTokens? negative,
        TextToImageRequest request,
        Action<GenerationProgress>? onProgress = null,
        LongCatEditInput? edit = null)
    {
        ThrowIfDisposed();
        using IDisposable seamlessScope = BeginSeamlessTiling(request.SeamlessTiling);
        bool useCfg = CfgHelper.IsGuidanceActive(request.CfgScale);
        if (useCfg && negative is null)
        {
            throw new ArgumentException("A CFG scale above 1 needs the negative prompt's tokens.", nameof(negative));
        }

        int seed = request.Seed ?? SeedGenerator.RandomSeed();
        int steps = request.Steps;
        if (edit is not null && (MultimodalEncoder is null || VaeEncoder is null))
        {
            throw new InvalidOperationException("LongCat-Image editing needs the vision tower and the VAE encoder; this pipeline was built without them.");
        }
        int imgW = (edit?.Width ?? request.Width) / PixelsPerToken * PixelsPerToken;
        int imgH = (edit?.Height ?? request.Height) / PixelsPerToken * PixelsPerToken;
        if (imgW <= 0 || imgH <= 0)
        {
            throw new ArgumentException($"{request.Width}x{request.Height} is smaller than one {PixelsPerToken}-pixel token.");
        }
        int hPacked = imgH / PixelsPerToken, wPacked = imgW / PixelsPerToken;
        int latH = imgH / 8, latW = imgW / 8;
        Stopwatch total = Stopwatch.StartNew();
        Logs.Info($"LongCat-Image {(edit is null ? "t2i" : "edit")}: {imgW}x{imgH}, {steps} steps, cfg={request.CfgScale}, seed={seed}");

        // 1. Conditioning. The encoder and the DiT share a card on one backend, so a resident DiT leaves first.
        if (_ditResident && ReferenceEquals(TextEncoderBackend, Backend))
        {
            FreeResidentTransformer();
        }
        Stopwatch phase = Stopwatch.StartNew();
        if (edit is not null)
        {
            TextEncoderBackend.PreloadWeights(MultimodalEncoder!.EnumerateVisionWeights());
        }
        Tensor cond = Encode(positive, edit);
        Tensor? uncond = useCfg ? Encode(negative!, edit) : null;
        TextEncoderBackend.Sync();
        TextEncoderBackend.FreeWeights(_textEncoder.EnumerateWeights());
        if (edit is not null)
        {
            TextEncoderBackend.FreeWeights(MultimodalEncoder!.EnumerateVisionWeights());
        }
        TextEncoderBackend.FreeActivations();
        Logs.Info($"LongCat-Image text encode: {phase.ElapsedMilliseconds} ms");
        LogStats("cond rows", cond);
        if (uncond is not null) LogStats("uncond rows", uncond);

        // 2. Schedule: diffusers' calculate_shift over the packed token count, then the usual flow-match sigmas.
        FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler
            .FromMu(FlowMatchEulerDiscreteScheduler.DynamicShiftMu(hPacked * wPacked, baseShift: BaseShift, maxShift: MaxShift))
            .WithShift(request.SigmaShift);
        scheduler.SetTimesteps(steps);
        ISampler sampler = FlowMatchSampling.Resolve(request.Scheduler, scheduler, seed, "LongCat-Image");
        float[] timestepTable = scheduler.Timesteps.ToArray();

        // 3. Noise, packed 2x2 into 64-channel tokens.
        Tensor noise = TakeOrCreateNoise(request, new TensorShape(1, 16, latH, latW), seed);
        Tensor packed = FluxPipeline.PackLatent(noise, latH, latW);
        noise.Dispose();

        // 3b. Edit: the reference's VAE latents (posterior mean, shifted and scaled), packed like the target and appended behind it
        // on every forward with modality 2 position ids; only the target tokens come back as velocity.
        Tensor? refTokens = null;
        if (edit is not null)
        {
            VaeBackend.PreloadWeights(VaeEncoder!.EnumerateWeights());
            using Tensor refLatent = VaeEncoder.Encode(VaeBackend, edit.ReferencePixels);
            refTokens = FluxPipeline.PackLatent(refLatent, latH, latW);
            VaeBackend.FreeWeights(VaeEncoder.EnumerateWeights());
            LogStats("reference tokens", refTokens);
        }
        int refSeqLen = refTokens is null ? 0 : (int)refTokens.Shape[1];

        // 4. Place the DiT, resident when it fits beside the activations and block-streamed when it does not.
        BlockStreamingController? streamer = PlaceTransformer((int)cond.Shape[1], hPacked * wPacked + refSeqLen);

        DenoiserProbe.Condition("cond", cond);
        DenoiserProbe.Condition("uncond", uncond);
        DelegateDenoisePredictor predictor = new(PredictionType.FlowVelocity, (x, s, stepIndex) =>
        {
            // On-schedule sigmas reuse the table's own timestep/1000 so the x1000 round trip stays bit-identical.
            float t = stepIndex < steps && s == scheduler.SigmaAt(stepIndex) ? timestepTable[stepIndex] / 1000f : s;
            Tensor velocity = Forward(x, refTokens, cond, t, hPacked, wPacked);
            LogStats($"velocity at sigma {t:F3}", velocity);
            if (uncond is null)
            {
                return new DenoisePrediction(velocity, velocity);
            }
            Tensor velocityUncond = Forward(x, refTokens, uncond, t, hPacked, wPacked);
            Tensor guided = CfgRenorm
                ? CfgHelper.ApplyCfgNormalized(velocityUncond, velocity, request.CfgScale, eps: 1e-8f, ratioMin: 0f, ratioMax: 1f)
                : CfgHelper.ApplyCfg(velocityUncond, velocity, request.CfgScale);
            velocity.Dispose();
            velocityUncond.Dispose();
            return new DenoisePrediction(guided, guided);
        });

        sampler.Reset(packed.Shape);
        Stopwatch denoise = Stopwatch.StartNew();
        try
        {
            for (int i = 0; i < steps; i++)
            {
                Stopwatch step = Stopwatch.StartNew();
                sampler.Step(Backend, packed, predictor, i);
                Logs.Debug($"LongCat-Image step {i + 1}/{steps} {step.ElapsedMilliseconds} ms");
                LogStats($"latent after step {i + 1}", packed);
                if (onProgress is not null)
                {
                    Tensor preview = LatentPreview.UnpackFluxStylePacked(packed, latH, latW, channels: 16);
                    try
                    {
                        onProgress(new GenerationProgress(i + 1, steps, step.Elapsed.TotalMilliseconds)
                        {
                            Latent = preview,
                            LatentArch = LatentArchitecture.Flux,
                        });
                    }
                    finally { preview.Dispose(); }
                }
            }
        }
        finally
        {
            _transformer.BeforeBlockForward = null;
            if (streamer is not null)
            {
                streamer.EvictAll();
                streamer.Dispose();
                Backend.FreeWeights(_transformer.EnumerateWeights());
                _ditResident = false;
            }
            cond.Dispose();
            uncond?.Dispose();
            refTokens?.Dispose();
        }
        Logs.Info($"LongCat-Image denoise: {denoise.ElapsedMilliseconds} ms");

        // 5. Unpack and decode. A resident DiT is released first on tight cards by the VAE's own tiling, so no eviction is forced here.
        Tensor latent = FluxPipeline.UnpackLatent(packed, latH, latW);
        LogStats("final latent", latent);
        packed.Dispose();
        VaeBackend.PreloadWeights(_vaeDecoder.EnumerateWeights());
        Stopwatch vae = Stopwatch.StartNew();
        Tensor image = _vaeDecoder.DecodeTiled(VaeBackend, latent);
        latent.Dispose();
        Logs.Info($"LongCat-Image VAE decode: {vae.ElapsedMilliseconds} ms");
        byte[] rgb = ImagePostProcessor.TensorToRgbBytes(image);
        image.Dispose();
        Backend.FreeActivations();
        Logs.Info($"LongCat-Image generation complete in {total.ElapsedMilliseconds} ms (seed={seed})");
        return (rgb, imgW, imgH, seed);
    }

    /// <summary>The text rows for one prompt: the encoder's post-norm last hidden state, with the prefix rows dropped and exactly
    /// <see cref="TextTokens"/> rows kept (host F32 <c>[1, 512, 3584]</c>).</summary>
    private Tensor Encode(LongCatImagePromptTokens tokens, LongCatEditInput? edit)
    {
        // An edit runs the vision tower and the M-RoPE decoder; the post-norm last hidden state is what both paths return.
        Tensor full = edit is null
            ? _textEncoder.EncodeMultiLayer(TextEncoderBackend, [tokens.TokenIds], [_textEncoder.NumLayers],
                interleavedLayout: false, tokens.Padding, normalizeFinalOutput: true)
            : MultimodalEncoder!.Encode(TextEncoderBackend, tokens.TokenIds, [edit.VisionImage], tokens.Padding);
        int hidden = (int)full.Shape[2];
        int available = (int)full.Shape[1] - tokens.DropIndex;
        // Text-to-image keeps exactly the 512 prompt rows. An edit keeps the vision start, placeholder and end rows too, ahead of them.
        if (edit is null ? available != TextTokens : available <= TextTokens)
        {
            full.Dispose();
            throw new HartsyInferenceException($"LongCat-Image prompt encodes to {available} rows after the prefix; expected {(edit is null ? TextTokens.ToString() : "more than " + TextTokens)}.");
        }
        Tensor rows = new(new TensorShape(1, available, hidden), DType.F32);
        Buffer.MemoryCopy((byte*)full.DataPointer + (long)tokens.DropIndex * hidden * sizeof(float), (void*)rows.DataPointer,
            (long)available * hidden * sizeof(float), (long)available * hidden * sizeof(float));
        full.Dispose();
        return rows;
    }


    /// <summary>One debug line of finite count, absolute maximum and mean for a host-readable tensor, so a black image can be traced to the stage that produced the first non-finite value.</summary>
    private static void LogStats(string name, Tensor tensor)
    {
        if (Logs.MinLevel > LogLevel.Debug)
        {
            return;
        }
        ReadOnlySpan<float> values = tensor.AsReadOnlySpan<float>();
        long bad = 0;
        double sum = 0, peak = 0;
        foreach (float v in values)
        {
            if (!float.IsFinite(v))
            {
                bad++;
                continue;
            }
            sum += v;
            peak = Math.Max(peak, Math.Abs(v));
        }
        Logs.Debug($"LongCat-Image {name}: shape {tensor.Shape}, non-finite {bad}, absmax {peak:G5}, mean {sum / Math.Max(1, values.Length - bad):G5}");
    }
    /// <summary>One transformer forward. A reference's tokens are appended behind <paramref name="packed"/> for this forward only (a
    /// second-order sampler's sub-step latent is not the loop's tensor) and the transformer slices them off the velocity.</summary>
    private Tensor Forward(Tensor packed, Tensor? refTokens, Tensor text, float sigma, int hPacked, int wPacked)
    {
        if (refTokens is null)
        {
            return _transformer.Forward(Backend, packed, text, sigma, clipPooled: null, guidanceScale: 0f, (int)text.Shape[1], hPacked, wPacked);
        }
        using Tensor input = new(new TensorShape(1, packed.Shape[1] + refTokens.Shape[1], packed.Shape[2]), DType.F32);
        Backend.Concat(input, [packed, refTokens], 1);
        return _transformer.Forward(Backend, input, text, sigma, clipPooled: null, guidanceScale: 0f, (int)text.Shape[1], hPacked, wPacked,
            attnBias: null, refSeqLen: (int)refTokens.Shape[1], refHPacked: hPacked, refWPacked: wPacked);
    }

    /// <summary>Preloads the DiT when the planner says it fits, otherwise wires block streaming (the Flux.1 recipe, sized from the
    /// LongCat blocks). Returns the streamer to dispose after the loop, or null when resident.</summary>
    private BlockStreamingController? PlaceTransformer(int txtSeqLen, int imgSeqLen)
    {
        if (Backend.StreamingCache is null)
        {
            Backend.PreloadWeights(_transformer.EnumerateWeights());
            _ditResident = true;
            return null;
        }
        IStreamingBlock[] blocks = new IStreamingBlock[_transformer.BlockCount];
        long totalBlockBytes = 0;
        for (int b = 0; b < blocks.Length; b++)
        {
            blocks[b] = _transformer.GetBlock(b);
            totalBlockBytes += blocks[b].EstimatedWeightBytes;
        }
        FluxConfig config = FluxConfig.LongCatImage;
        long reserve = FluxPipeline.EstimateFluxActivationReserveBytes(txtSeqLen, imgSeqLen, config.HiddenSize,
            (int)(config.HiddenSize * config.MlpRatio));
        VramPlanner planner = new(Backend.StreamingCache, "LongCat-Image", Backend);
        if (planner.ShouldDisplaceResident(_ditResident))
        {
            Backend.Sync();
            FreeResidentTransformer();
        }
        if (planner.PlanPhase("denoise", totalBlockBytes, reserve, alreadyResident: _ditResident, canStream: true) == PhasePlacement.Resident)
        {
            Backend.PreloadWeights(_transformer.EnumerateWeights());
            _ditResident = true;
            return null;
        }
        Backend.PreloadWeights(_transformer.EnumerateSharedWeights());
        int prefetchAhead = FluxPipeline.ChooseFluxPrefetchAhead(Backend.StreamingCache, blocks, reserve);
        BlockStreamingController streamer = new(Backend.StreamingCache, blocks, prefetchAhead: prefetchAhead, retainBehind: 0, backend: Backend);
        _transformer.BeforeBlockForward = streamer.BeforeBlockForward;
        streamer.Prime();
        _ditResident = false;
        Logs.Info($"LongCat-Image streaming: {blocks.Length} blocks, prefetchAhead={prefetchAhead}, total ~{totalBlockBytes / (1024 * 1024)} MB");
        return streamer;
    }

    private void FreeResidentTransformer()
    {
        _transformer.InvalidateStepGraph(Backend);
        Backend.FreeWeights(_transformer.EnumerateWeights());
        _ditResident = false;
    }
}
