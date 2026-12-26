using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.Denoisers.SanaWm;
using HartsyInference.Diffusion.Prompting;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Z-Image diffusion transformer (Lumina2/NextDiT). Processes Qwen3-encoded caption tokens through context_refiner, packed image latent tokens through noise_refiner with timestep modulation, then concatenates and runs through 30 main layers with multi-axis RoPE. The final layer applies AdaLN(scale, shift) to image tokens only and projects back to patch space.
/// <para>Padding follows <see cref="ZImageConfig.PadStrategy"/>. <see cref="ZImagePadStrategy.Learned"/> (default) fills pad slots with the learned pad tokens and attends them. <see cref="ZImagePadStrategy.ZeroMasked"/> zero-fills them and excludes them as attention keys through an additive key bias, which the noise refiners, the context refiners and the main layers all receive. An optional second caption stream (already at the DiT width) is appended after <c>cap_embedder</c> and joins the same caption sequence.</para></summary>
public sealed unsafe class ZImageTransformer : IDisposable
{
    private readonly ZImageConfig _config;
    private readonly ZImageContextRefinerBlock[] _contextRefiners;
    private readonly ZImageBlock[] _noiseRefiners;
    private readonly ZImageBlock[] _layers;
    private readonly ZImageRope _rope;
    private readonly DType _packedActivationDtype;
    private int _disposed;

    // ── Per-generation caches (the Krea2 pattern) ──────────────────────────────────────────────────────────
    // The caption path (cap_embedder → pad → context_refiners) and all three RoPE precomputes are
    // timestep-INDEPENDENT, yet were recomputed every denoise step (~14 wasted block-forwards + 3 host
    // cos/sin table builds per step). Two bounded entries are required: Z-Image-Base alternates positive and
    // negative captions for CFG, so a single-entry cache deterministically evicts itself on every forward.
    // Entries are keyed on encoder-output identity (both caption streams) and padded length; regional conditioning
    // bypasses the cache because its caption stream is plan/step-dependent.
    private readonly RefinedCaptionCacheEntry[] _refinedCaptionCache =
        [new RefinedCaptionCacheEntry(), new RefinedCaptionCacheEntry()];
    private long _refinedCaptionUseClock;
    private ZImageRope? _captionRope;
    private ZImageRope? _refinerRope;
    private long _refinerRopeSig = long.MinValue;
    private long _fullRopeSig = long.MinValue;

    // ── Step-graph state (numerics.ditGraph; the Krea2Transformer recipe — see ForwardPacked) ──────────────
    // Every per-step-varying boundary lives in a FIXED device buffer the captured graph reads: the packed
    // latent (_latentFixed, updated in-place by the pipeline's GuidedEulerStep), the timestep embedding
    // (_tEmbFixed, refreshed per step via CopyInto), and the velocity output (_graphVelocity, a pre-capture
    // NORMAL buffer written by a captured CopyInto as the graph's last op).
    private Tensor? _latentFixed;
    private Tensor? _tEmbFixed;
    private Tensor? _graphVelocity;
    private long _graphSig = long.MinValue;   // rope sig ⊕ caption identity the captured graph is valid for
    private int _graphSigCalls;               // calls at the current sig (capture on the 3rd — caches/promotions warm)
    private int _graphSigFlips;               // sig alternation counter (CFG cond/uncond → graph unusable)
    private bool _graphDead;                  // eager for the rest of the session
    private readonly StepGraphFailureBudget _captureFailures = new();
    private const int GraphCaptureCall = 3;

    // t_embedder: sinusoidal(timestep × 1000) → Linear(adaLNDim → adaLNDim) → SiLU → Linear(adaLNDim → adaLNDim)
    private Tensor? _tEmbLinear1Weight, _tEmbLinear1Bias;
    private Tensor? _tEmbLinear2Weight, _tEmbLinear2Bias;

    // cap_embedder: RMSNorm(2560) → Linear(2560 → 3840). Only the RMSNorm scale is stored; cap_embedder.0 has no bias.
    private Tensor? _capEmbedderNormWeight;
    private Tensor? _capEmbedderLinearWeight, _capEmbedderLinearBias;

    // x_embedder: Linear(in_channels * patch² * f_patch → hidden). Z-Image patches as 16 * 2 * 2 * 1 = 64 → 3840. Tongyi single-file uses bare "x_embedder.{weight,bias}" (no patch suffix).
    private Tensor? _xEmbedderWeight, _xEmbedderBias;

    // final_layer: Sequential(SiLU, Linear(adaLNDim → hidden)) for scale-only AdaLN + Linear(hidden → out_channels * patch² * f_patch). The modulation outputs ONE chunk (just scale) — Z-Image's final layer omits the shift term, so the formula is `norm(x) * (1 + scale)` then linear.
    private Tensor? _finalAdaLNWeight, _finalAdaLNBias;
    private Tensor? _finalLinearWeight, _finalLinearBias;

    // Learned padding embeddings: cap_pad_token, x_pad_token, both shape [1, hidden]. Read only on the Learned route.
    private Tensor? _capPadToken;
    private Tensor? _xPadToken;

    /// <summary>Test seam: runs on the padded tensor after the pad slots are filled on the ZeroMasked route, with
    /// (tensor, realLen, paddedLen). Tests write garbage into the pad rows here to prove a valid token cannot depend on
    /// pad content. Null in production.</summary>
    internal Action<Tensor, int, int>? PadFillHook { get; set; }

    public ZImageTransformer(ZImageConfig config)
    {
        _config = config;
        // Turbo's F16 block stream and sandwich damping are validated against its distilled weights. Base has a
        // materially wider value-projection range (observed >83k), so both its stream and SDPA must remain F32;
        // otherwise the F16 V narrowing produces Inf even though the RMS-normalized Q/K scores are bounded.
        _packedActivationDtype = config.IsBase ? DType.F32 : DiTBlocks.DitDtype.Act;
        bool useF16SandwichDamp = _packedActivationDtype == DType.F16;
        bool allowF16Attention = !config.IsBase;

        _contextRefiners = new ZImageContextRefinerBlock[config.NumRefinerLayers];
        for (int i = 0; i < config.NumRefinerLayers; i++)
        {
            _contextRefiners[i] = new ZImageContextRefinerBlock(
                config.HiddenSize, config.NumHeads, config.FfnDim, config.NormEps, allowF16Attention);
        }

        _noiseRefiners = new ZImageBlock[config.NumRefinerLayers];
        for (int i = 0; i < config.NumRefinerLayers; i++)
        {
            _noiseRefiners[i] = new ZImageBlock(
                config.HiddenSize, config.NumHeads, config.FfnDim, config.NormEps,
                useF16SandwichDamp, allowF16Attention);
        }

        _layers = new ZImageBlock[config.NumLayers];
        for (int i = 0; i < config.NumLayers; i++)
        {
            _layers[i] = new ZImageBlock(
                config.HiddenSize, config.NumHeads, config.FfnDim, config.NormEps,
                useF16SandwichDamp, allowF16Attention);
        }

        _rope = new ZImageRope(config.AxesDims, config.RopeTheta);
    }

    /// <summary>Loads all weights from a Z-Image diffusers/single-file dict (post-converter).</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
        => LoadWeightsInternal(weights, requireFinalLayer: true);

    /// <summary>Weight-loading core shared with <see cref="ZetaChromaTransformer"/>. Zeta-Chroma checkpoints have
    /// no <c>final_layer.*</c> (replaced by the <c>dec_net.*</c> pixel decoder head), so those lookups become
    /// optional when <paramref name="requireFinalLayer"/> is false.</summary>
    internal void LoadWeightsInternal(IReadOnlyDictionary<string, Tensor> weights, bool requireFinalLayer)
    {
        _tEmbLinear1Weight = weights["t_embedder.mlp.0.weight"];
        weights.TryGetValue("t_embedder.mlp.0.bias", out _tEmbLinear1Bias);
        _tEmbLinear2Weight = weights["t_embedder.mlp.2.weight"];
        weights.TryGetValue("t_embedder.mlp.2.bias", out _tEmbLinear2Bias);

        // CudaBackend.RmsNorm reads the weight pointer as float* directly, so the scale tensor MUST be F32
        // (BF16/F16 norms would be reinterpreted as garbage F32 values). Cap_embedder.0 is the [2560]
        // RMSNorm scale — cheap to cast, mandatory for correctness.
        Tensor capNorm = weights["cap_embedder.0.weight"];
        _capEmbedderNormWeight = capNorm.DType == DType.F32 ? capNorm : capNorm.CastTo(DType.F32);
        _capEmbedderLinearWeight = weights["cap_embedder.1.weight"];
        weights.TryGetValue("cap_embedder.1.bias", out _capEmbedderLinearBias);

        _xEmbedderWeight = weights["x_embedder.weight"];
        weights.TryGetValue("x_embedder.bias", out _xEmbedderBias);

        if (requireFinalLayer)
        {
            _finalAdaLNWeight = weights["final_layer.adaLN_modulation.1.weight"];
            weights.TryGetValue("final_layer.adaLN_modulation.1.bias", out _finalAdaLNBias);
            _finalLinearWeight = weights["final_layer.linear.weight"];
            weights.TryGetValue("final_layer.linear.bias", out _finalLinearBias);
        }
        else
        {
            weights.TryGetValue("final_layer.adaLN_modulation.1.weight", out _finalAdaLNWeight);
            weights.TryGetValue("final_layer.adaLN_modulation.1.bias", out _finalAdaLNBias);
            weights.TryGetValue("final_layer.linear.weight", out _finalLinearWeight);
            weights.TryGetValue("final_layer.linear.bias", out _finalLinearBias);
        }

        // Pad-token raw float* access happens in PadCaption/PadImage, so force F32 here. These are
        // tiny ([1, 3840]) so the cast cost is negligible regardless of the checkpoint's native dtype.
        if (weights.TryGetValue("cap_pad_token", out Tensor? capPad))
            _capPadToken = capPad.DType == DType.F32 ? capPad : capPad.CastTo(DType.F32);
        if (weights.TryGetValue("x_pad_token", out Tensor? xPad))
            _xPadToken = xPad.DType == DType.F32 ? xPad : xPad.CastTo(DType.F32);

        for (int i = 0; i < _contextRefiners.Length; i++)
            _contextRefiners[i].LoadWeights(weights, $"context_refiner.{i}");
        for (int i = 0; i < _noiseRefiners.Length; i++)
            _noiseRefiners[i].LoadWeights(weights, $"noise_refiner.{i}");
        for (int i = 0; i < _layers.Length; i++)
            _layers[i].LoadWeights(weights, $"layers.{i}");
    }

    /// <summary>Enumerates all weight tensors for GPU preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_tEmbLinear1Weight is not null) yield return _tEmbLinear1Weight;
        if (_tEmbLinear1Bias is not null) yield return _tEmbLinear1Bias;
        if (_tEmbLinear2Weight is not null) yield return _tEmbLinear2Weight;
        if (_tEmbLinear2Bias is not null) yield return _tEmbLinear2Bias;
        if (_capEmbedderNormWeight is not null) yield return _capEmbedderNormWeight;
        if (_capEmbedderLinearWeight is not null) yield return _capEmbedderLinearWeight;
        if (_capEmbedderLinearBias is not null) yield return _capEmbedderLinearBias;
        if (_xEmbedderWeight is not null) yield return _xEmbedderWeight;
        if (_xEmbedderBias is not null) yield return _xEmbedderBias;
        if (_finalAdaLNWeight is not null) yield return _finalAdaLNWeight;
        if (_finalAdaLNBias is not null) yield return _finalAdaLNBias;
        if (_finalLinearWeight is not null) yield return _finalLinearWeight;
        if (_finalLinearBias is not null) yield return _finalLinearBias;
        if (_capPadToken is not null) yield return _capPadToken;
        if (_xPadToken is not null) yield return _xPadToken;

        for (int i = 0; i < _contextRefiners.Length; i++)
            foreach (Tensor w in _contextRefiners[i].EnumerateWeights()) yield return w;
        for (int i = 0; i < _noiseRefiners.Length; i++)
            foreach (Tensor w in _noiseRefiners[i].EnumerateWeights()) yield return w;
        for (int i = 0; i < _layers.Length; i++)
            foreach (Tensor w in _layers[i].EnumerateWeights()) yield return w;
    }

    /// <summary>Forward pass: predicts velocity for one denoising step.</summary>
    /// <param name="backend">Compute backend.</param>
    /// <param name="latent">Input latent [B, in_channels, H, W] in latent space (already VAE-scaled).</param>
    /// <param name="captionEmbeddings">Qwen3-encoded caption [B, capRealLen, capFeatDim=2560].</param>
    /// <param name="sigma">Current sigma (flow-match noise level, 0..1).</param>
    /// <param name="captionExtra">Optional second caption stream [B, L2, hidden] already at the DiT width (Ming's
    /// directvlm rows). Appended after <c>cap_embedder</c>; the combined caption is padded and refined together.</param>
    /// <returns>Predicted velocity [B, in_channels, H, W] (in patch-space → unpatchified).</returns>
    public Tensor Forward(IBackend backend, Tensor latent, Tensor captionEmbeddings, float sigma,
        RegionalPlan? regionalPlan = null, int regionalStep = 0, Tensor? captionExtra = null)
    {
        int batch = (int)latent.Shape[0];
        int inChannels = (int)latent.Shape[1];
        int patch = _config.PatchSize;

        (Tensor imgTokens, Tensor tEmb, int hPacked, int wPacked) =
            ForwardCore(backend, latent, captionEmbeddings, sigma, regionalPlan, regionalStep, captionExtra: captionExtra);
        int imgRealLen = hPacked * wPacked;

        // ── 8. Final layer: AdaLN(scale only) → LayerNorm-no-affine + modulate → Linear → unpatchify ──
        // Applied AFTER the pad-token trim — the final layer is per-token, so trimming first is equivalent
        // to the diffusers order (final layer on the padded sequence, then trim) and skips dead tokens.
        Tensor finalProj = ApplyFinalLayer(backend, imgTokens, tEmb, batch, imgRealLen);
        ZImageDebugDump.Dump("final_layer", finalProj);
        imgTokens.Dispose();
        tEmb.Dispose();

        Tensor velocity = Unpatchify(finalProj, batch, inChannels, hPacked, wPacked, patch);
        finalProj.Dispose();

        ZImageDebugDump.DumpOutput(velocity);
        return velocity;
    }

    /// <summary>Patchifies a pixel latent <c>[B, C, H, W]</c> → the <c>[B, (H/p)(W/p), C·p²]</c> token grid the
    /// packed fast path operates on. This compatibility overload performs the byte-preserving host shuffle.</summary>
    public Tensor PatchifyLatent(Tensor latent)
    {
        int patch = _config.PatchSize;
        return Patchify(latent, (int)latent.Shape[0], (int)latent.Shape[1], (int)latent.Shape[2], (int)latent.Shape[3], patch);
    }

    /// <summary>Backend-resident patchify used by the sampling loop. The output preserves Z-Image's
    /// <c>(patch-row, patch-column, channel)</c> inner ordering exactly.</summary>
    public Tensor PatchifyLatent(IBackend backend, Tensor latent)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(latent);
        if (latent.Shape.Rank != 4)
            throw new ArgumentException($"latent must be [B,C,H,W], got {latent.Shape}.", nameof(latent));

        int patch = _config.PatchSize;
        long batch = latent.Shape[0];
        long channels = latent.Shape[1];
        long height = latent.Shape[2];
        long width = latent.Shape[3];
        if (height % patch != 0 || width % patch != 0)
            throw new ArgumentException(
                $"Latent H/W ({height}x{width}) must be divisible by patch size {patch}.", nameof(latent));

        Tensor output = new(
            new TensorShape(batch, (height / patch) * (width / patch), channels * patch * patch),
            latent.DType);
        try
        {
            PixelShuffles.PatchifyTokens(backend, output, latent, patch, innerChannelFastest: true);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    /// <summary>Unpatchifies the packed token grid back to a pixel latent <c>[B, C, H, W]</c>. Host op; call once
    /// per generation (reads the tokens' DataPointer — never call mid-loop).</summary>
    public Tensor UnpatchifyPacked(Tensor tokens, int inChannels, int hPacked, int wPacked)
    {
        return Unpatchify(tokens, (int)tokens.Shape[0], inChannels, hPacked, wPacked, _config.PatchSize);
    }

    /// <summary>Builds or reuses the timestep-independent refined caption consumed by <see cref="ForwardPacked"/>.
    /// The returned tensor is transformer-owned cache state; callers must not dispose it. Pipelines call this
    /// before measuring the denoise loop so the cache miss's intentional host materializations are reported as
    /// preparation rather than misattributed to a per-step residency failure.</summary>
    internal Tensor PreparePackedCaption(IBackend backend, Tensor captionEmbeddings, Tensor? captionExtra = null)
    {
        ValidateCaptionExtra(captionExtra, 1);
        int capRealLen = CaptionRealLength(captionEmbeddings, captionExtra);
        int capPaddedLen = PadUpTo(capRealLen, _config.SeqMultiOf);
        return EnsureRefinedCaption(backend, captionEmbeddings, captionExtra, 1, capRealLen, capPaddedLen, _packedActivationDtype);
    }

    /// <summary>Denoise-step core in packed token space (the Krea2 <c>ForwardPatched</c> pattern): consumes the
    /// <c>[1, imgRealLen, C·p²]</c> token grid (patchify once before the loop) and returns the flow-match velocity
    /// in the SAME packed space — no per-step patchify/unpatchify, no host excursions, so the pipeline's Euler
    /// update can run on-device (<c>GuidedEulerStep</c> with <c>delta = −dt</c>, folding Z-Image's velocity negation
    /// into the sign) and the loop never drains the pipeline. Used by unmasked t2i/img2img without regional prompts.
    /// <para>With <c>numerics.ditGraph=true</c> and the latent routed through <see cref="PrepareGraphLatent"/>, the
    /// fixed per-step region (<see cref="PackedCore"/>) is CUDA-graph-captured once and replayed per step —
    /// tEmb is refreshed into a fixed buffer, the cached caption is pinned device-resident (a pageable re-upload
    /// inside capture is illegal), and the velocity lands in a fixed pre-capture buffer the caller must NOT
    /// dispose. Self-disables on capture failure; see the Krea2Transformer reference recipe.</para>
    /// <para>The graph is not used when the ZeroMasked route has pad slots: the key bias is built per step from host
    /// lengths, which a captured graph would bake in. Those steps run eagerly through the same fixed buffers.</para></summary>
    public Tensor ForwardPacked(IBackend backend, Tensor packedLatent, Tensor captionEmbeddings, float sigma,
        int hPacked, int wPacked, Utilities.DeviceFeatureCache? stepCache = null, Tensor? captionExtra = null)
    {
        if (packedLatent.Shape.Rank != 3 || packedLatent.Shape[0] != 1)
            throw new ArgumentException($"packedLatent must be [1, imgSeq, C·p²], got {packedLatent.Shape}.", nameof(packedLatent));
        ValidateCaptionExtra(captionExtra, 1);

        int imgRealLen = hPacked * wPacked;
        int imgPaddedLen = PadUpTo(imgRealLen, _config.SeqMultiOf);
        int capRealLen = CaptionRealLength(captionEmbeddings, captionExtra);
        int capPaddedLen = PadUpTo(capRealLen, _config.SeqMultiOf);
        // Turbo uses the audited F16 hot path when enabled. Base remains F32 because its unnormalized attention V
        // range exceeds F16; see the matching Base-specific SDPA policy in ZImageBlock.
        DType act = _packedActivationDtype;

        Tensor tEmb = ComputeTimestepEmbedding(backend, sigma, 1);
        Tensor refinedCaption = PreparePackedCaption(backend, captionEmbeddings, captionExtra);
        EnsureRefinerRope(hPacked, wPacked, imgPaddedLen);
        EnsureFullRope(hPacked, wPacked, imgPaddedLen, capPaddedLen);

        // Graph mode requires the pipeline-routed fixed latent AND a pad-free sequence (PadImage is a host op —
        // capture-illegal; the ZeroMasked key bias is host-built per step). Everything else falls back to the eager
        // drain-free path. An armed step cache is per-step-variable topology — a captured graph cannot replay it.
        bool maskedRoute = _config.PadStrategy == ZImagePadStrategy.ZeroMasked && (imgPaddedLen != imgRealLen || capPaddedLen != capRealLen);
        bool graphMode = stepCache is null && DiTBlocks.DitStepGraph.Enabled && backend.StepGraphSupported && !_graphDead
            && ReferenceEquals(packedLatent, _latentFixed) && imgPaddedLen == imgRealLen && !maskedRoute;
        if (!graphMode)
        {
            Tensor eager = PackedCore(backend, packedLatent, refinedCaption, tEmb, hPacked, wPacked,
                imgRealLen, imgPaddedLen, capRealLen, capPaddedLen, act, stepCache);
            tEmb.Dispose();
            return eager;
        }

        // Refresh the fixed timestep buffer — the ONLY per-step-varying content the captured graph reads.
        _tEmbFixed ??= new Tensor(tEmb.Shape, DType.F32);
        backend.CopyInto(_tEmbFixed, tEmb);
        tEmb.Dispose();

        long ropeSig = ((long)hPacked * 19349663L) ^ ((long)wPacked * 83492791L) ^ ((long)imgPaddedLen * 2654435761L)
            ^ ((long)capPaddedLen * 73856093L);
        long sig = ropeSig ^ ((long)System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(refinedCaption) << 17);
        // The backend graph slot is SHARED across models — if another transformer captured since our last launch
        // (models alternating under KEEP_MODELS), replaying "our" graph would launch THEIR step. Owner mismatch
        // forces a re-warm + re-capture and never counts toward the CFG flip-storm heuristic.
        bool ownerLost = !ReferenceEquals(backend.StepGraphOwner, this);
        if (sig != _graphSig || ownerLost)
        {
            backend.StepGraphReset();
            if (!ownerLost && _graphSig != long.MinValue && ++_graphSigFlips > 8)
            {
                _graphDead = true;
                HartsyInference.Core.Logging.Logs.Warning("[Z-Image graph] signature flip storm — step-graph disabled for this session.");
            }
            _graphSig = sig;
            _graphSigCalls = 0;
            backend.StepGraphOwner = this;
        }
        _graphSigCalls++;
        if (_graphSigCalls == 1)
        {
            // Pin the cached caption as a device-resident weight: the host-materialized cache otherwise
            // re-uploads from PAGEABLE memory every step — an internally-syncing copy that invalidates capture
            // (and a hidden per-step serializer in eager mode). Sync alloc — must happen OUTSIDE the capture.
            backend.PreloadWeights(new[] { refinedCaption });
        }
        _graphVelocity ??= new Tensor(new TensorShape(1, imgRealLen,
            _config.InChannels * _config.PatchSize * _config.PatchSize * _config.FramePatchSize), DType.F32);

        if (backend.StepGraphReady && _graphSigCalls > GraphCaptureCall)
        {
            backend.StepGraphLaunch();
            return _graphVelocity;
        }

        // Calls 1..2 at this sig run eagerly THROUGH THE FIXED BUFFERS (warms caption pin + rope-table uploads
        // so nothing inside the capture does a synchronous alloc); call 3 records the same sequence.
        bool capture = _graphSigCalls == GraphCaptureCall;
        if (capture) backend.StepGraphBegin();
        try
        {
            Tensor projected = PackedCore(backend, packedLatent, refinedCaption, _tEmbFixed, hPacked, wPacked,
                imgRealLen, imgPaddedLen, capRealLen, capPaddedLen, act);
            backend.CopyInto(_graphVelocity, projected);   // last captured op: land the velocity at a fixed, normal buffer
            projected.Dispose();
        }
        catch (Exception ex) when (capture)
        {
            // A capture-illegal op invalidated the recording (nothing executed). Abort, disable graph mode for
            // the session, and re-run this step eagerly so the generation stays correct.
            backend.StepGraphReset();
            _graphDead = _captureFailures.RecordFailure();
            HartsyInference.Core.Logging.Logs.Warning($"[Z-Image graph] capture invalidated — falling back to eager: {ex}");
            Tensor projected = PackedCore(backend, packedLatent, refinedCaption, _tEmbFixed, hPacked, wPacked,
                imgRealLen, imgPaddedLen, capRealLen, capPaddedLen, act);
            backend.CopyInto(_graphVelocity, projected);
            projected.Dispose();
            return _graphVelocity;
        }
        if (capture)
        {
            try
            {
                backend.StepGraphEndAndLaunch();   // capture records without executing — this runs the step
                HartsyInference.Core.Logging.Logs.Info("[Z-Image graph] denoise step captured; replaying via cuGraphLaunch.");
            }
            catch (Exception ex)
            {
                backend.StepGraphReset();
                _graphDead = _captureFailures.RecordFailure();
                HartsyInference.Core.Logging.Logs.Warning($"[Z-Image graph] capture failed — falling back to eager: {ex.Message}");
                Tensor projected = PackedCore(backend, packedLatent, refinedCaption, _tEmbFixed, hPacked, wPacked,
                    imgRealLen, imgPaddedLen, capRealLen, capPaddedLen, act);
                backend.CopyInto(_graphVelocity, projected);
                projected.Dispose();
            }
        }
        return _graphVelocity;
    }

    /// <summary>The fixed per-step region for the packed path: x_embedder → (F16 cast) → noise_refiners →
    /// concat[image, caption] → 30 main layers → front slice → (F32 cast) → final layer. Identical op sequence
    /// every step for a given (caption, resolution) — the property that makes it CUDA-graph-capturable.
    /// Caller owns <paramref name="tEmb"/>; the caption is cache-owned.</summary>
    private Tensor PackedCore(IBackend backend, Tensor packedLatent, Tensor refinedCaption, Tensor tEmb,
        int hPacked, int wPacked, int imgRealLen, int imgPaddedLen, int capRealLen, int capPaddedLen, DType act,
        Utilities.DeviceFeatureCache? stepCache = null)
    {
        int hidden = _config.HiddenSize;
        List<Tensor> scratch = [];

        Tensor imgEmbedded = new Tensor(new TensorShape(1, imgRealLen, hidden), DType.F32);
        backend.Linear(imgEmbedded, packedLatent, _xEmbedderWeight!, _xEmbedderBias);

        Tensor imgPadded = PadImage(imgEmbedded, imgRealLen, imgPaddedLen, 1);
        if (!ReferenceEquals(imgPadded, imgEmbedded))
            imgEmbedded.Dispose();

        // F16 hot path: one cast into F16 before the refiner + main-layer loop — the blocks and attention then
        // run entirely in F16 (half the HBM traffic of the bandwidth-bound glue kernels). The once-per-step
        // x_embedder/timestep paths stay F32; the image tail is cast back after the loop.
        if (act == DType.F16)
        {
            Tensor imgF16 = new Tensor(imgPadded.Shape, DType.F16);
            backend.CastToF16(imgF16, imgPadded);
            imgPadded.Dispose();
            imgPadded = imgF16;
        }

        Tensor? noiseBias = KeyBias(backend, 1, imgPaddedLen, [(0, imgRealLen)], scratch);
        Tensor refinedImage = imgPadded;
        for (int i = 0; i < _noiseRefiners.Length; i++)
        {
            Tensor next;
            using (F32ProjectionScope.PreserveFloatingInputs(backend))
                next = _noiseRefiners[i].Forward(backend, refinedImage, tEmb, _refinerRope, noiseBias);
            refinedImage.Dispose();
            refinedImage = next;
        }

        Tensor concat = new Tensor(new TensorShape(1, imgPaddedLen + capPaddedLen, hidden), act);
        backend.Concat(concat, new[] { refinedImage, refinedCaption }, dim: 1);
        refinedImage.Dispose();

        // Main-layer key bias over [image | caption]: valid image rows, then valid caption rows past the padded image block.
        Tensor? mainBias = KeyBias(backend, 1, imgPaddedLen + capPaddedLen,
            [(0, imgRealLen), (imgPaddedLen, imgPaddedLen + capRealLen)], scratch);

        // Across-step First-Block cache (QwenImageTransformer wiring): main layer 0 always runs and its
        // output gates; hit = layers 1..N-1 replaced by layer0 + previous residual. Refiners always run.
        Tensor x = concat;
        Tensor? cacheAnchor = null;
        int startLayer = 0;
        if (stepCache is not null && _layers.Length > 1)
        {
            Tensor layer0 = _layers[0].Forward(backend, x, tEmb, _rope, mainBias);
            x.Dispose();
            x = layer0;
            startLayer = 1;
            if (!stepCache.ShouldCompute(backend, x))
            {
                Tensor reconstructed = stepCache.ApplyResidual(backend, x);
                x.Dispose();
                x = reconstructed;
                startLayer = _layers.Length;
            }
            else
            {
                cacheAnchor = x;
            }
        }
        for (int i = startLayer; i < _layers.Length; i++)
        {
            Tensor next = _layers[i].Forward(backend, x, tEmb, _rope, mainBias);
            if (x != cacheAnchor) x.Dispose();
            x = next;
        }
        if (cacheAnchor is not null)
        {
            stepCache!.StoreResidual(backend, cacheAnchor, x);
            cacheAnchor.Dispose();
        }

        Tensor realImage = new Tensor(new TensorShape(1, imgRealLen, hidden), act);
        backend.SliceRows(realImage, x, 0);
        x.Dispose();
        if (realImage.DType == DType.F16)
        {
            // Back to F32 for the final layer + the on-device Euler step (velocity precision matters across steps).
            Tensor realF32 = new Tensor(realImage.Shape, DType.F32);
            backend.CastToF32(realF32, realImage);
            realImage.Dispose();
            realImage = realF32;
        }

        Tensor finalProj = ApplyFinalLayer(backend, realImage, tEmb, 1, imgRealLen);
        realImage.Dispose();
        DisposeAll(scratch);
        return finalProj;
    }

    /// <summary>Invalidates the captured step graph. MUST be called whenever the transformer's weights are freed:
    /// the captured graph bakes the WEIGHT device pointers, so a free + re-upload leaves it pointing at freed
    /// memory — replaying it then is a CUDA 700 illegal-address that poisons the whole context (the Krea2 fleet
    /// lesson). The next generation re-warms and re-captures.</summary>
    public void InvalidateStepGraph(IBackend backend)
    {
        backend.StepGraphReset();
        if (ReferenceEquals(backend.StepGraphOwner, this))
            backend.StepGraphOwner = null;
        _graphSig = long.MinValue;   // MinValue = "no sig": the next call resets WITHOUT counting a CFG flip
        _graphSigCalls = 0;
    }

    /// <summary>Releases device-resident tensors that are created lazily and therefore are not returned by
    /// <see cref="EnumerateWeights"/>. Host-side caption/RoPE caches remain valid and are uploaded again on demand.</summary>
    public void ReleaseDeviceCache(IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        Exception? firstError = null;
        // The captured step graph bakes the device pointers of the caption pins and RoPE tables freed below —
        // invalidate it FIRST so a later same-signature ForwardPacked cannot replay against freed memory.
        Try(() => InvalidateStepGraph(backend));
        foreach (RefinedCaptionCacheEntry entry in _refinedCaptionCache)
        {
            if (entry.Value is not null)
                Try(() => backend.FreeWeights([entry.Value]));
        }
        Try(() => _rope.ReleaseGpuTables(backend));
        if (_captionRope is not null)
            Try(() => _captionRope.ReleaseGpuTables(backend));
        if (_refinerRope is not null)
            Try(() => _refinerRope.ReleaseGpuTables(backend));
        if (firstError is not null)
            throw new InvalidOperationException("One or more Z-Image transformer device caches failed to release.", firstError);

        void Try(Action cleanup)
        {
            try { cleanup(); }
            catch (Exception error) { firstError ??= error; }
        }
    }

    /// <summary>Routes a fresh packed latent into the step-graph's FIXED latent buffer (the address the captured
    /// graph reads and the pipeline's in-place Euler updates). Returns the fixed tensor — transformer-owned; the
    /// pipeline must not dispose it or read its DataPointer (snapshot via <see cref="SnapshotGraphLatent"/>).
    /// A resolution change resets the graph.</summary>
    public Tensor PrepareGraphLatent(IBackend backend, Tensor freshPackedLatent)
    {
        if (_latentFixed is not null && _latentFixed.Shape != freshPackedLatent.Shape)
        {
            InvalidateStepGraph(backend);
            _latentFixed.Dispose();
            _latentFixed = null;
            _graphVelocity?.Dispose();
            _graphVelocity = null;
        }
        _latentFixed ??= new Tensor(freshPackedLatent.Shape, DType.F32);
        backend.CopyInto(_latentFixed, freshPackedLatent);
        return _latentFixed;
    }

    /// <summary>Device-copies the fixed latent into a fresh tensor the caller may freely read/dispose (reading
    /// the fixed tensor's DataPointer directly would D2H-and-FREE the buffer the captured graph points at).
    /// Valid only on the graph route: the fixed buffer exists once <see cref="PrepareGraphLatent"/> has routed
    /// a latent through it.</summary>
    public Tensor SnapshotGraphLatent(IBackend backend)
    {
        if (_latentFixed is null)
        {
            throw new InvalidOperationException(
                "Z-Image has no step-graph latent: PrepareGraphLatent runs only in graph mode, so an eager "
                + "generation must read its own packed latent instead of snapshotting.");
        }
        Tensor snap = new Tensor(_latentFixed.Shape, DType.F32);
        backend.CopyInto(snap, _latentFixed);
        return snap;
    }

    /// <summary>Backbone forward shared with <see cref="ZetaChromaTransformer"/>: caption/noise refiners + the 30
    /// main layers, from raw latent to post-backbone image tokens (pad tokens already trimmed, final layer NOT
    /// applied). The caller owns both returned tensors; <c>tEmb</c> is returned so classic Z-Image can run its
    /// AdaLN final layer — Zeta-Chroma disposes it unused (its decoder head conditions on the tokens only).</summary>
    internal (Tensor imgTokens, Tensor tEmb, int hPacked, int wPacked) ForwardCore(
        IBackend backend, Tensor latent, Tensor captionEmbeddings, float sigma,
        RegionalPlan? regionalPlan = null, int regionalStep = 0, int packedH = 0, int packedW = 0, Tensor? captionExtra = null)
    {
        // Packed fast path (the drain-free pipeline loop): `latent` is ALREADY the [B, imgRealLen, C·p²] token
        // grid (rank 3) with the grid dims passed explicitly — patchify is skipped and the caller keeps
        // ownership of the token tensor. Rank-4 input is the classic [B, C, H, W] pixel latent.
        bool packedInput = latent.Shape.Rank == 3;
        int batch = (int)latent.Shape[0];
        int hidden = _config.HiddenSize;
        int patch = _config.PatchSize;
        ValidateCaptionExtra(captionExtra, batch);

        int hPacked, wPacked;
        if (packedInput)
        {
            if (packedH <= 0 || packedW <= 0)
                throw new ArgumentException("Packed (rank-3) input requires explicit packedH/packedW.");
            hPacked = packedH;
            wPacked = packedW;
        }
        else
        {
            int latentH = (int)latent.Shape[2];
            int latentW = (int)latent.Shape[3];
            if (latentH % patch != 0 || latentW % patch != 0)
                throw new ArgumentException($"Latent H/W ({latentH}x{latentW}) must be divisible by patch size {patch}.");
            hPacked = latentH / patch;
            wPacked = latentW / patch;
        }
        int imgRealLen = hPacked * wPacked;
        int imgPaddedLen = PadUpTo(imgRealLen, _config.SeqMultiOf);
        bool hasRegions = regionalPlan is not null && regionalPlan.Regions.Count > 0;
        if (hasRegions && captionExtra is not null)
            throw new NotSupportedException("Regional prompts cannot be combined with a second caption stream (the Ming directvlm rows); no upstream path defines it.");
        if (hasRegions && _config.PadStrategy == ZImagePadStrategy.ZeroMasked)
            throw new NotSupportedException("Regional prompts are not implemented on the ZeroMasked (Ming) padding route.");

        // Regional conditioning: append region caption streams (so they share cap_embedder +
        // context_refiner) and remember each region's caption-relative column range + image-grid
        // mask. The [image|caption] attention bias is built below once padded lengths are known.
        Tensor effCaption = captionEmbeddings;
        bool ownsCaption = false;
        List<(int Start, int End)>? regionCapRanges = null;
        List<float[]>? regionGridMasks = null;
        if (hasRegions)
        {
            (effCaption, _, regionCapRanges, regionGridMasks) =
                RegionalConditioningLayout.BuildTextStream(regionalPlan!, captionEmbeddings, hPacked, wPacked);
            ownsCaption = true;
        }

        int capRealLen = CaptionRealLength(effCaption, captionExtra);
        int capPaddedLen = PadUpTo(capRealLen, _config.SeqMultiOf);

        // ── 1. Timestep embedding ──
        Tensor tEmb = ComputeTimestepEmbedding(backend, sigma, batch);
        ZImageDebugDump.Dump("t_embedder", tEmb);

        // ── 2. Caption embedding: cap_embedder + pad + context_refiner stack — CACHED across steps ──
        // Timestep-independent; regional runs bypass the cache (their caption stream is step-dependent).
        bool captionCacheable = !hasRegions;
        Tensor refinedCaption = captionCacheable
            ? EnsureRefinedCaption(backend, effCaption, captionExtra, batch, capRealLen, capPaddedLen, DType.F32)
            : ComputeRefinedCaption(backend, effCaption, captionExtra, batch, capRealLen, capPaddedLen);
        if (ownsCaption)
        {
            effCaption.Dispose();
        }
        bool ownsRefinedCaption = !captionCacheable;   // cached captions are field-owned

        // ── 3. Image patchify + embed + pad + noise_refiner stack ──
        // Packed input skips patchify (the pipeline keeps the latent in token space across the whole loop and
        // owns the tensor); pixel input patchifies here as before.
        Tensor packedLatent = packedInput ? latent
            : Patchify(latent, batch, (int)latent.Shape[1], (int)latent.Shape[2], (int)latent.Shape[3], patch);
        TensorShape imgEmbShape = new TensorShape(batch, imgRealLen, hidden);
        Tensor imgEmbedded = new Tensor(imgEmbShape, DType.F32);
        backend.Linear(imgEmbedded, packedLatent, _xEmbedderWeight!, _xEmbedderBias);
        ZImageDebugDump.Dump("x_embedder", imgEmbedded);
        if (!packedInput)
            packedLatent.Dispose();

        Tensor imgPadded = PadImage(imgEmbedded, imgRealLen, imgPaddedLen, batch);
        if (!ReferenceEquals(imgPadded, imgEmbedded))
            imgEmbedded.Dispose();

        // Image-only RoPE for noise_refiner (cached by shape signature — timestep-independent).
        EnsureRefinerRope(hPacked, wPacked, imgPaddedLen);

        List<Tensor> scratch = [];
        Tensor? noiseBias = KeyBias(backend, batch, imgPaddedLen, [(0, imgRealLen)], scratch);
        Tensor refinedImage = imgPadded;
        for (int i = 0; i < _noiseRefiners.Length; i++)
        {
            Tensor next;
            using (F32ProjectionScope.PreserveFloatingInputs(backend))
                next = _noiseRefiners[i].Forward(backend, refinedImage, tEmb, _refinerRope, noiseBias);
            refinedImage.Dispose();
            refinedImage = next;
            ZImageDebugDump.Dump($"noise_refiner.{i}", refinedImage);
        }

        // ── 4. Concatenate [refined_image, refined_caption] along sequence dim ──
        // Order is [image, caption] per diffusers transformer_z_image.py:859 — NOT [caption, image].
        // Device concat (backend.Concat = stream-ordered DtoD): the host ConcatAlongSeqDim read both inputs'
        // DataPointer every step — a full pipeline drain + D2H/H2D round-trip of the joint sequence.
        Tensor concat;
        if (batch == 1)
        {
            concat = new Tensor(new TensorShape(batch, imgPaddedLen + capPaddedLen, hidden), DType.F32);
            backend.Concat(concat, new[] { refinedImage, refinedCaption }, dim: 1);
        }
        else
        {
            concat = DiTUtils.ConcatAlongSeqDim(refinedImage, refinedCaption);
        }
        if (ownsRefinedCaption)
            refinedCaption.Dispose();
        refinedImage.Dispose();

        // ── 5. Build full RoPE for the concatenated [image, caption] sequence (cached by signature) ──
        EnsureFullRope(hPacked, wPacked, imgPaddedLen, capPaddedLen);

        // Build the regional attention bias for the [image|caption] main-layer sequence. Image
        // tokens occupy [0, imgRealLen) (padded image tokens get no bias); region caption columns
        // are offset past the padded image block.
        Tensor? attnBias = null;
        if (regionCapRanges is not null)
        {
            float[] regionWeights = new float[regionalPlan!.Regions.Count];
            regionalPlan.ResolveStep(regionalStep, regionWeights);
            List<(int Start, int End)> absRanges = new List<(int Start, int End)>(regionCapRanges.Count);
            foreach ((int Start, int End) range in regionCapRanges)
            {
                absRanges.Add((imgPaddedLen + range.Start, imgPaddedLen + range.End));
            }
            attnBias = RegionalAttentionBias.Build(imgPaddedLen + capPaddedLen, 0, imgRealLen, absRanges, regionGridMasks!, regionWeights);
        }
        // Pad-slot key mask for the main layers (ZeroMasked only; null on the Learned route and when nothing is padded).
        Tensor? mainBias = attnBias ?? KeyBias(backend, batch, imgPaddedLen + capPaddedLen,
            [(0, imgRealLen), (imgPaddedLen, imgPaddedLen + capRealLen)], scratch);

        // ── 6. Main layers ──
        Tensor x = concat;
        for (int i = 0; i < _layers.Length; i++)
        {
            Tensor next = _layers[i].Forward(backend, x, tEmb, _rope, mainBias);
            x.Dispose();
            x = next;
            ZImageDebugDump.Dump($"layers.{i}", x);
        }
        attnBias?.Dispose();
        DisposeAll(scratch);

        // ── 7. Slice off image portion (front of the [image, caption] sequence), trim pad tokens ──
        // B=1: the real image tokens are the CONTIGUOUS front rows [0, imgRealLen) of x, so slice + pad-trim
        // collapse to ONE device SliceRows (the host helpers read x.DataPointer — a per-step pipeline drain).
        Tensor realImage;
        if (batch == 1)
        {
            realImage = new Tensor(new TensorShape(1, imgRealLen, hidden), DType.F32);
            backend.SliceRows(realImage, x, 0);
            x.Dispose();
        }
        else
        {
            Tensor imageSlice = SliceImageFront(x, batch, imgPaddedLen, capPaddedLen, hidden);
            x.Dispose();
            realImage = TrimImagePad(imageSlice, batch, imgRealLen, imgPaddedLen);
            if (!ReferenceEquals(realImage, imageSlice))
                imageSlice.Dispose();
        }

        return (realImage, tEmb, hPacked, wPacked);
    }

    /// <summary>Computes the timestep embedding [B, adaLNDim] via sinusoidal × 1000 → Linear → SiLU → Linear; both widths come from the weights.</summary>
    private Tensor ComputeTimestepEmbedding(IBackend backend, float sigma, int batch)
    {
        // The sinusoid width is mlp.0's input (256 for Z-Image; the frequency embedding), and the output width is mlp.2's
        // output, which is min(hidden, 256) — the AdaLN input width. The two differ for narrow DiTs (the Ming fixture is 256 → 64),
        // so both come from the weights; ZImageConfig carries no AdaLN width. For Z-Image-Turbo/Base both are 256.
        int sinDim = (int)_tEmbLinear1Weight!.Shape[1];
        int adaLNDim = (int)_tEmbLinear2Weight!.Shape[0];
        float scaled = sigma * _config.TimestepScale;

        TensorShape sinShape = new TensorShape(batch, sinDim);
        Tensor sinEmb = new Tensor(sinShape, DType.F32);
        DiTUtils.SinusoidalTimestepEmbedding(sinEmb, scaled, batch, sinDim);

        // mlp.0 projects sinusoidal[adaLNDim] → mlp_hidden (1024 in Z-Image-Turbo). Read the dim from the actual weight shape.
        int mlpHidden = (int)_tEmbLinear1Weight!.Shape[0];
        TensorShape midShape = new TensorShape(batch, mlpHidden);
        Tensor m1 = new Tensor(midShape, DType.F32);
        backend.Linear(m1, sinEmb, _tEmbLinear1Weight!, _tEmbLinear1Bias);
        sinEmb.Dispose();

        Tensor m1Act = new Tensor(midShape, DType.F32);
        backend.Silu(m1Act, m1);
        m1.Dispose();

        // mlp.2 projects mlp_hidden → adaLNDim (output back to the AdaLN-feeding dimension).
        TensorShape outShape = new TensorShape(batch, adaLNDim);
        Tensor tEmb = new Tensor(outShape, DType.F32);
        backend.Linear(tEmb, m1Act, _tEmbLinear2Weight!, _tEmbLinear2Bias);
        m1Act.Dispose();

        return tEmb;
    }

    /// <summary>Returns a refined caption stream from the bounded two-entry cache, recomputing on a key /
    /// padded-length / dtype miss. Two entries keep Z-Image-Base's alternating positive and negative captions
    /// hot. The key is the identity of BOTH caption streams (the primary encoder output and the optional second
    /// stream), so a different second stream never reuses a refined caption. Cached tensors are host-materialized so
    /// they survive activation sweeps; graph mode may additionally pin an entry device-resident, so eviction must
    /// FreeWeights before Dispose.</summary>
    private Tensor EnsureRefinedCaption(IBackend backend, Tensor captionEmbeddings, Tensor? captionExtra, int batch,
        int capRealLen, int capPaddedLen, DType act)
    {
        foreach (RefinedCaptionCacheEntry entry in _refinedCaptionCache)
        {
            if (ReferenceEquals(entry.Key, captionEmbeddings) && ReferenceEquals(entry.ExtraKey, captionExtra)
                && entry.PaddedLength == capPaddedLen && entry.Value is not null && entry.Value.DType == act)
            {
                entry.LastUse = ++_refinedCaptionUseClock;
                return entry.Value;
            }
        }

        Tensor refined = ComputeRefinedCaption(backend, captionEmbeddings, captionExtra, batch, capRealLen, capPaddedLen);
        bool installed = false;
        try
        {
            if (act == DType.F16 && refined.DType != DType.F16)
            {
                // Cache in the block-loop dtype so the per-step concat needs no cast (the F16 packed path).
                Tensor refinedF16 = new Tensor(refined.Shape, DType.F16);
                try
                {
                    backend.CastToF16(refinedF16, refined);
                }
                catch
                {
                    refinedF16.Dispose();
                    throw;
                }
                refined.Dispose();
                refined = refinedF16;
            }
            _ = refined.DataPointer;   // materialize to host so it survives across steps

            RefinedCaptionCacheEntry target = _refinedCaptionCache[0].Value is null
                ? _refinedCaptionCache[0]
                : _refinedCaptionCache[1].Value is null
                    ? _refinedCaptionCache[1]
                    : _refinedCaptionCache[0].LastUse <= _refinedCaptionCache[1].LastUse
                        ? _refinedCaptionCache[0]
                        : _refinedCaptionCache[1];
            if (target.Value is not null)
            {
                Tensor evicted = target.Value;
                // Clear lookup state before either cleanup. FreeWeights can partially release a backend cache and
                // then throw, while Tensor.Dispose can mark the host object disposed before its callback throws;
                // neither failure may leave a later lookup able to return this entry. Attempt both independently.
                target.Clear();
                Exception? freeError = null;
                Exception? disposeError = null;
                try { backend.FreeWeights([evicted]); }   // no-op unless graph mode pinned it
                catch (Exception error) { freeError = error; }
                try { evicted.Dispose(); }
                catch (Exception error) { disposeError = error; }
                if (freeError is not null && disposeError is not null)
                    throw new AggregateException("Refined-caption eviction failed to release both device and host state.",
                        freeError, disposeError);
                if (freeError is not null)
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(freeError).Throw();
                if (disposeError is not null)
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(disposeError).Throw();
            }
            target.Value = refined;
            target.Key = captionEmbeddings;
            target.ExtraKey = captionExtra;
            target.PaddedLength = capPaddedLen;
            target.LastUse = ++_refinedCaptionUseClock;
            installed = true;
            return refined;
        }
        catch (Exception cacheError)
        {
            if (!installed)
            {
                try
                {
                    refined.Dispose();
                }
                catch (Exception cleanupError)
                {
                    throw new AggregateException(
                        "Refined-caption cache update and candidate cleanup both failed.",
                        cacheError, cleanupError);
                }
            }
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(cacheError).Throw();
            throw;
        }
    }

    /// <summary>cap_embedder → [second stream appended] → pad → caption-RoPE → context_refiner stack. Timestep-independent;
    /// the caller owns the returned tensor (the cacheable path routes through <see cref="EnsureRefinedCaption"/>).
    /// <paramref name="capRealLen"/> is the combined length (primary plus second stream).</summary>
    private Tensor ComputeRefinedCaption(IBackend backend, Tensor caption, Tensor? captionExtra, int batch, int capRealLen, int capPaddedLen)
    {
        int hidden = _config.HiddenSize;
        int primaryLen = (int)caption.Shape[1];
        Tensor capProjected = EmbedCaption(backend, caption, batch, primaryLen);
        ZImageDebugDump.Dump("cap_embedder", capProjected);
        if (captionExtra is not null)
        {
            // The second stream is already at the DiT width: cast it to the projected dtype and append it on the caption
            // axis, so the caption positions and the context refiners see one continuous sequence.
            Tensor extra = captionExtra.DType == capProjected.DType ? captionExtra : captionExtra.CastTo(capProjected.DType);
            Tensor joined = DiTUtils.ConcatAlongSeqDim(capProjected, extra);
            capProjected.Dispose();
            if (!ReferenceEquals(extra, captionExtra)) extra.Dispose();
            capProjected = joined;
        }
        Tensor capPadded = PadCaption(capProjected, capRealLen, capPaddedLen, batch);
        // PadCaption may return the input unchanged when paddedLen==realLen — only dispose if it allocated a new tensor.
        if (!ReferenceEquals(capPadded, capProjected))
            capProjected.Dispose();

        // Caption-only RoPE: positions (1..capPaddedLen, 0, 0) on the frame axis. Diffusers ZImageTransformerBlock
        // applies freqs_cis even when modulation=False (the context_refiner case), so caption tokens DO get RoPE.
        _captionRope ??= new ZImageRope(_config.AxesDims, _config.RopeTheta);
        Tensor capPosIds = ZImageRope.BuildCaptionPositionIds(capPaddedLen);
        _captionRope.Precompute(capPosIds);
        capPosIds.Dispose();

        List<Tensor> scratch = [];
        Tensor? refBias = KeyBias(backend, batch, capPaddedLen, [(0, capRealLen)], scratch);
        Tensor refined = capPadded;
        for (int i = 0; i < _contextRefiners.Length; i++)
        {
            Tensor next;
            using (F32ProjectionScope.PreserveFloatingInputs(backend))
                next = _contextRefiners[i].Forward(backend, refined, _captionRope, refBias);
            refined.Dispose();
            refined = next;
            ZImageDebugDump.Dump($"context_refiner.{i}", refined);
        }
        DisposeAll(scratch);
        return refined;
    }

    /// <summary>Builds the noise_refiner image-only RoPE tables when the shape signature changes.</summary>
    private void EnsureRefinerRope(int hPacked, int wPacked, int imgPaddedLen)
    {
        long refinerSig = ((long)hPacked * 19349663L) ^ ((long)wPacked * 83492791L) ^ ((long)imgPaddedLen * 2654435761L);
        _refinerRope ??= new ZImageRope(_config.AxesDims, _config.RopeTheta);
        if (_refinerRopeSig != refinerSig)
        {
            Tensor refinerPosIds = ZImageRope.BuildImagePositionIds(hPacked, wPacked, imgPaddedLen);
            _refinerRope.Precompute(refinerPosIds);
            refinerPosIds.Dispose();
            _refinerRopeSig = refinerSig;
        }
    }

    /// <summary>Builds the main-layer [image, caption] RoPE tables when the shape signature changes.</summary>
    private void EnsureFullRope(int hPacked, int wPacked, int imgPaddedLen, int capPaddedLen)
    {
        long refinerSig = ((long)hPacked * 19349663L) ^ ((long)wPacked * 83492791L) ^ ((long)imgPaddedLen * 2654435761L);
        long fullSig = refinerSig ^ ((long)capPaddedLen * 73856093L);
        if (_fullRopeSig != fullSig)
        {
            Tensor fullPosIds = ZImageRope.BuildPositionIds(capPaddedLen, hPacked, wPacked, imgPaddedLen);
            _rope.Precompute(fullPosIds);
            fullPosIds.Dispose();
            _fullRopeSig = fullSig;
        }
    }

    /// <summary>Caption embedding: RMSNorm(cap_embedder.0) → Linear(cap_embedder.1) → [B, capLen, hidden].</summary>
    private Tensor EmbedCaption(IBackend backend, Tensor captionEmb, int batch, int capLen)
    {
        int capFeatDim = _config.CapFeatDim;
        int hidden = _config.HiddenSize;

        TensorShape inShape = new TensorShape(batch, capLen, capFeatDim);
        Tensor normed = new Tensor(inShape, captionEmb.DType);
        backend.RmsNorm(normed, captionEmb, _capEmbedderNormWeight!, _config.NormEps);

        TensorShape outShape = new TensorShape(batch, capLen, hidden);
        Tensor projected = new Tensor(outShape, captionEmb.DType);
        backend.Linear(projected, normed, _capEmbedderLinearWeight!, _capEmbedderLinearBias);
        normed.Dispose();

        return projected;
    }

    /// <summary>Pads caption tokens up to <paramref name="paddedLen"/>. Learned route: <c>cap_pad_token</c> broadcast (or
    /// zero when absent). ZeroMasked route: zero fill; the key bias keeps those slots out of attention.</summary>
    private Tensor PadCaption(Tensor capProjected, int realLen, int paddedLen, int batch)
    {
        if (paddedLen == realLen)
            return capProjected;

        int hidden = _config.HiddenSize;
        TensorShape outShape = new TensorShape(batch, paddedLen, hidden);
        Tensor output = new Tensor(outShape, capProjected.DType);

        float* srcPtr = (float*)capProjected.DataPointer;
        float* outPtr = (float*)output.DataPointer;
        float* padPtr = _config.PadStrategy == ZImagePadStrategy.Learned && _capPadToken is not null ? (float*)_capPadToken.DataPointer : null;

        for (int b = 0; b < batch; b++)
        {
            // Copy real tokens
            long realBytes = (long)realLen * hidden * sizeof(float);
            Buffer.MemoryCopy(srcPtr + b * realLen * hidden, outPtr + b * paddedLen * hidden, realBytes, realBytes);

            // Fill padding slots with cap_pad_token (broadcast) or zero
            for (int s = realLen; s < paddedLen; s++)
            {
                int slotOffset = (b * paddedLen + s) * hidden;
                if (padPtr != null)
                {
                    Buffer.MemoryCopy(padPtr, outPtr + slotOffset, hidden * sizeof(float), hidden * sizeof(float));
                }
                else
                {
                    for (int d = 0; d < hidden; d++)
                        outPtr[slotOffset + d] = 0f;
                }
            }
        }

        if (_config.PadStrategy == ZImagePadStrategy.ZeroMasked)
            PadFillHook?.Invoke(output, realLen, paddedLen);
        return output;
    }

    /// <summary>Pads image tokens up to <paramref name="paddedLen"/>. Learned route: <c>x_pad_token</c>. ZeroMasked route: zero fill.</summary>
    private Tensor PadImage(Tensor imgEmbedded, int realLen, int paddedLen, int batch)
    {
        if (paddedLen == realLen)
            return imgEmbedded;

        int hidden = _config.HiddenSize;
        TensorShape outShape = new TensorShape(batch, paddedLen, hidden);
        Tensor output = new Tensor(outShape, imgEmbedded.DType);

        float* srcPtr = (float*)imgEmbedded.DataPointer;
        float* outPtr = (float*)output.DataPointer;
        float* padPtr = _config.PadStrategy == ZImagePadStrategy.Learned && _xPadToken is not null ? (float*)_xPadToken.DataPointer : null;

        for (int b = 0; b < batch; b++)
        {
            long realBytes = (long)realLen * hidden * sizeof(float);
            Buffer.MemoryCopy(srcPtr + b * realLen * hidden, outPtr + b * paddedLen * hidden, realBytes, realBytes);

            for (int s = realLen; s < paddedLen; s++)
            {
                int slotOffset = (b * paddedLen + s) * hidden;
                if (padPtr != null)
                {
                    Buffer.MemoryCopy(padPtr, outPtr + slotOffset, hidden * sizeof(float), hidden * sizeof(float));
                }
                else
                {
                    for (int d = 0; d < hidden; d++)
                        outPtr[slotOffset + d] = 0f;
                }
            }
        }

        if (_config.PadStrategy == ZImagePadStrategy.ZeroMasked)
            PadFillHook?.Invoke(output, realLen, paddedLen);
        return output;
    }

    /// <summary>ZeroMasked key padding mask: an additive <c>[batch, 1, 1, seqLen]</c> F32 bias that is 0 on the valid key slots
    /// (the union of <paramref name="valid"/> ranges) and −∞ on every pad slot. A pad key is excluded outright
    /// (docs/ATTENTION_CONTRACT.md §4), so no pad content can reach a valid query; the value never reaches a finite softmax.
    /// Returns null on the Learned route, and when every slot is valid (nothing to mask). The tensor joins
    /// <paramref name="scratch"/> and is released by the caller once the attention calls that read it have run.</summary>
    private Tensor? KeyBias(IBackend backend, int batch, int seqLen, (int Start, int End)[] valid, List<Tensor> scratch)
    {
        if (_config.PadStrategy != ZImagePadStrategy.ZeroMasked)
            return null;
        int validCount = 0;
        float[] row = new float[seqLen];
        foreach ((int start, int end) in valid)
        {
            for (int s = start; s < end; s++)
                row[s] = 1f;
            validCount += end - start;
        }
        if (validCount >= seqLen)
            return null;

        float[] flat = new float[batch * seqLen];
        for (int b = 0; b < batch; b++)
            Array.Copy(row, 0, flat, b * seqLen, seqLen);
        return DiTUtils.KeyPaddingBias(backend, flat.AsSpan(), batch, seqLen, float.NegativeInfinity, scratch);
    }

    /// <summary>Caption length the transformer sees: the primary encoder output plus the optional second stream.</summary>
    private static int CaptionRealLength(Tensor caption, Tensor? captionExtra)
        => (int)caption.Shape[1] + (captionExtra is null ? 0 : (int)captionExtra.Shape[1]);

    private void ValidateCaptionExtra(Tensor? captionExtra, int batch)
    {
        if (captionExtra is null)
            return;
        if (captionExtra.Shape.Rank != 3 || captionExtra.Shape[0] != batch || captionExtra.Shape[2] != _config.HiddenSize)
            throw new ArgumentException(
                $"The second caption stream must be [B, L, {_config.HiddenSize}] (already at the DiT width) with B={batch}; got {captionExtra.Shape}.",
                nameof(captionExtra));
    }

    /// <summary>Patchify: [B, C, H, W] → [B, hPacked*wPacked, pH*pW*C]. Diffusers Z-Image (`transformer_z_image.py:542-549`) uses inner-most order (pH, pW, C) — channel is the FASTEST-VARYING axis inside each patch, NOT the slowest. The matching <c>x_embedder</c> Linear was trained with this convention. </summary>
    internal static Tensor Patchify(Tensor latent, int batch, int channels, int H, int W, int patch)
    {
        int hPacked = H / patch;
        int wPacked = W / patch;
        int seqLen = hPacked * wPacked;
        int patchDim = patch * patch * channels;

        TensorShape outShape = new TensorShape(batch, seqLen, patchDim);
        Tensor output = new Tensor(outShape, latent.DType);

        float* inPtr = (float*)latent.DataPointer;
        float* outPtr = (float*)output.DataPointer;

        for (int b = 0; b < batch; b++)
        {
            for (int hp = 0; hp < hPacked; hp++)
            {
                for (int wp = 0; wp < wPacked; wp++)
                {
                    int seqIdx = hp * wPacked + wp;
                    int outOffset = (b * seqLen + seqIdx) * patchDim;

                    // Inner ordering (slowest-to-fastest): pH, pW, C.
                    int outIdx = 0;
                    for (int ph = 0; ph < patch; ph++)
                    {
                        for (int pw = 0; pw < patch; pw++)
                        {
                            for (int c = 0; c < channels; c++)
                            {
                                int srcH = hp * patch + ph;
                                int srcW = wp * patch + pw;
                                int srcOffset = ((b * channels + c) * H + srcH) * W + srcW;
                                outPtr[outOffset + outIdx++] = inPtr[srcOffset];
                            }
                        }
                    }
                }
            }
        }
        return output;
    }

    /// <summary>Inverse of Patchify: [B, hPacked*wPacked, pH*pW*C] → [B, C, H, W]. Inner ordering matches Patchify (pH, pW, C).</summary>
    internal static Tensor Unpatchify(Tensor packed, int batch, int channels, int hPacked, int wPacked, int patch)
    {
        int H = hPacked * patch;
        int W = wPacked * patch;
        int seqLen = hPacked * wPacked;
        int patchDim = patch * patch * channels;

        TensorShape outShape = new TensorShape(batch, channels, H, W);
        Tensor output = new Tensor(outShape, packed.DType);

        float* inPtr = (float*)packed.DataPointer;
        float* outPtr = (float*)output.DataPointer;

        for (int b = 0; b < batch; b++)
        {
            for (int hp = 0; hp < hPacked; hp++)
            {
                for (int wp = 0; wp < wPacked; wp++)
                {
                    int seqIdx = hp * wPacked + wp;
                    int inOffset = (b * seqLen + seqIdx) * patchDim;

                    int inIdx = 0;
                    for (int ph = 0; ph < patch; ph++)
                    {
                        for (int pw = 0; pw < patch; pw++)
                        {
                            for (int c = 0; c < channels; c++)
                            {
                                int dstH = hp * patch + ph;
                                int dstW = wp * patch + pw;
                                int dstOffset = ((b * channels + c) * H + dstH) * W + dstW;
                                outPtr[dstOffset] = inPtr[inOffset + inIdx++];
                            }
                        }
                    }
                }
            }
        }
        return output;
    }

    /// <summary>Slices the image-token portion off the front of the [image, caption] concatenated sequence: [B, imgLen+capLen, D] → [B, imgLen, D].</summary>
    private static Tensor SliceImageFront(Tensor combined, int batch, int imgLen, int capLen, int dim)
    {
        int totalSeq = imgLen + capLen;
        TensorShape outShape = new TensorShape(batch, imgLen, dim);
        Tensor output = new Tensor(outShape, combined.DType);

        float* srcPtr = (float*)combined.DataPointer;
        float* outPtr = (float*)output.DataPointer;

        for (int b = 0; b < batch; b++)
        {
            long bytes = (long)imgLen * dim * sizeof(float);
            Buffer.MemoryCopy(srcPtr + b * totalSeq * dim, outPtr + b * imgLen * dim, bytes, bytes);
        }
        return output;
    }

    /// <summary>Trims padded image slots off the back of the sequence: [B, paddedLen, D] → [B, realLen, D].</summary>
    private static Tensor TrimImagePad(Tensor padded, int batch, int realLen, int paddedLen)
    {
        int dim = (int)padded.Shape[2];
        if (realLen == paddedLen)
            return padded;

        TensorShape outShape = new TensorShape(batch, realLen, dim);
        Tensor output = new Tensor(outShape, padded.DType);

        float* srcPtr = (float*)padded.DataPointer;
        float* outPtr = (float*)output.DataPointer;

        for (int b = 0; b < batch; b++)
        {
            long bytes = (long)realLen * dim * sizeof(float);
            Buffer.MemoryCopy(srcPtr + b * paddedLen * dim, outPtr + b * realLen * dim, bytes, bytes);
        }
        return output;
    }

    /// <summary>Final layer: AdaLN(SiLU(t_emb)) → 1 chunk (scale only — Z-Image omits shift) → LayerNorm-no-affine + modulate → Linear projection back to patch space.</summary>
    private Tensor ApplyFinalLayer(IBackend backend, Tensor imageTokens, Tensor tEmb, int batch, int seqLen)
    {
        int hidden = _config.HiddenSize;
        int patchOutDim = _config.InChannels * _config.PatchSize * _config.PatchSize * _config.FramePatchSize;

        // SiLU first (final_layer's adaLN_modulation Sequential is `[SiLU, Linear]`).
        TensorShape tShape = new TensorShape(batch, tEmb.Shape[1]);
        Tensor activated = new Tensor(tShape, tEmb.DType);
        backend.Silu(activated, tEmb);

        // Linear: adaLNEmbedDim → hidden (single chunk; scale only).
        TensorShape modShape = new TensorShape(batch, hidden);
        Tensor scaleParam = new Tensor(modShape, tEmb.DType);
        backend.Linear(scaleParam, activated, _finalAdaLNWeight!, _finalAdaLNBias);
        activated.Dispose();

        // LayerNorm-no-affine on image tokens (device — the DiTUtils host loop D2H-drained the full token tensor
        // every step). Diffusers Z-Image FinalLayer uses LayerNorm(eps=1e-6, elementwise_affine=False) — note:
        // 1e-6, not the 1e-5 used elsewhere in the model.
        TensorShape seqShape = new TensorShape(batch, seqLen, hidden);
        Tensor normed = new Tensor(seqShape, DType.F32);
        backend.LayerNormNoAffine(normed, imageTokens, 1e-6f);

        // Apply scale only: out = normed · (1 + scale) — device (was a host triple-loop + D2H drain per step).
        Tensor modulated = DiTUtils.Modulate(backend, normed, null, scaleParam, seqShape);
        normed.Dispose();
        scaleParam.Dispose();

        // Linear projection to patch space
        TensorShape outShape = new TensorShape(batch, seqLen, patchOutDim);
        Tensor projected = new Tensor(outShape, imageTokens.DType);
        backend.Linear(projected, modulated, _finalLinearWeight!, _finalLinearBias);
        modulated.Dispose();

        return projected;
    }

    private static void DisposeAll(List<Tensor> tensors)
    {
        foreach (Tensor t in tensors)
            t.Dispose();
        tensors.Clear();
    }

    private static int PadUpTo(int n, int multiple)
    {
        int rem = n % multiple;
        return rem == 0 ? n : n + (multiple - rem);
    }

    private sealed class RefinedCaptionCacheEntry
    {
        public object? Key;
        public Tensor? ExtraKey;
        public Tensor? Value;
        public int PaddedLength = -1;
        public long LastUse;

        public void Clear()
        {
            Key = null;
            ExtraKey = null;
            Value = null;
            PaddedLength = -1;
            LastUse = 0;
        }
    }

    public void Dispose()
    {
        Exception? firstError = null;
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            foreach (RefinedCaptionCacheEntry entry in _refinedCaptionCache)
            {
                Tensor? value = entry.Value;
                entry.Clear();
                if (value is not null)
                    TryDispose(value);
            }
            Tensor? latentFixed = _latentFixed;
            _latentFixed = null;
            if (latentFixed is not null)
                TryDispose(latentFixed);
            Tensor? tEmbFixed = _tEmbFixed;
            _tEmbFixed = null;
            if (tEmbFixed is not null)
                TryDispose(tEmbFixed);
            Tensor? graphVelocity = _graphVelocity;
            _graphVelocity = null;
            if (graphVelocity is not null)
                TryDispose(graphVelocity);
            _tEmbLinear1Weight = null;
            _tEmbLinear1Bias = null;
            _tEmbLinear2Weight = null;
            _tEmbLinear2Bias = null;
            _capEmbedderNormWeight = null;
            _capEmbedderLinearWeight = null;
            _capEmbedderLinearBias = null;
            _xEmbedderWeight = null;
            _xEmbedderBias = null;
            _finalAdaLNWeight = null;
            _finalAdaLNBias = null;
            _finalLinearWeight = null;
            _finalLinearBias = null;
            _capPadToken = null;
            _xPadToken = null;

            void TryDispose(Tensor tensor)
            {
                try { tensor.Dispose(); }
                catch (Exception error) { firstError ??= error; }
            }
        }
        GC.SuppressFinalize(this);
        if (firstError is not null)
            throw new InvalidOperationException(
                "One or more Z-Image transformer-owned tensors failed to dispose.", firstError);
    }
}
