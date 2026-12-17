using System.Runtime.CompilerServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.Denoisers.UNetBlocks;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>Wan-Video DiT (<c>WanTransformer3DModel</c>, Wan2.2 TI2V-5B), ported from diffusers. B=1 over a VAE latent <c>[1,48,T,H,W]</c>: Conv3d <c>(1,2,2)</c> patchify → 30 blocks (self-attn + per-head 3D RoPE / cross-attn to umT5 / FFN, 6-param AdaLN, FP32 LayerNorms) → final AdaLN + <c>proj_out</c> + unpatchify → <c>[1,48,T,H,W]</c>. Reuses backend ops + <see cref="DiTUtils"/> + (pipeline) the <c>Wan22VaeDecoder</c> + T5 encoder. See <c>docs/Research/WAN_VIDEO_ARCHITECTURE.md</c>.</summary>
public sealed unsafe class WanVideoTransformer : IDisposable, IStreamableDenoiser
{
    private readonly WanVideoConfig _config;
    private readonly WanVideoBlock[] _blocks;
    private readonly WanRope _rope;
    private readonly int _patchVec;     // in_channels · pt · ph · pw
    private int _disposed;

    private Tensor? _patchW2d, _patchB;        // [inner, patchVec], [inner]
    private static int _fwdCounter;            // diagnostic: counts ForwardCore calls (VRAM logging)
    private Tensor? _projOutW, _projOutB;      // [out·pt·ph·pw, inner]
    private Tensor? _finalScaleShift;          // [2, inner]
    private Tensor? _timeEmb1W, _timeEmb1B, _timeEmb2W, _timeEmb2B;   // time_embedder
    private Tensor? _timeProjW, _timeProjB;    // → 6·inner
    private Tensor? _textW1, _textB1, _textW2, _textB2;   // text_embedder
    // I2V image embedder (condition_embedder.image_embedder), shared with the Animate DiT.
    private readonly WanImageEmbedder _imgEmbedder;

    // Per-generation caches for the step-invariant conditioning work (recomputed 2×/step before):
    // RoPE cos/sin keyed by the latent grid, and the projected text(+image) context keyed by encoder identity.
    private (int T, int H, int W) _ropeKey = (-1, -1, -1);
    private Tensor? _cosC, _sinC;
    // One entry per set of in-context streams: a guidance chain alternates between a few of them within every step.
    private readonly List<(float[] Layout, Tensor Cos, Tensor Sin)> _contextRope = [];
    private const int MaxContextRopeLayouts = 4;
    private readonly Dictionary<(Tensor Encoder, IBackend Backend), (Tensor Ctx, int ImageContextLen, Tensor? ImgKey)> _ctxCache = new(new CtxKeyComparer());
    private TextKvScope? _textKv;

    public WanVideoTransformer(WanVideoConfig config)
    {
        _config = config;
        _blocks = new WanVideoBlock[config.NumLayers];
        for (int i = 0; i < config.NumLayers; i++) _blocks[i] = new WanVideoBlock(config, crossAttnNorm: true);
        _rope = new WanRope(config.HeadDim, config.RopeTheta, config.RopeMaxSeqLen);
        _imgEmbedder = new WanImageEmbedder(config.Eps);
        _patchVec = config.InChannels * config.PatchSize.T * config.PatchSize.H * config.PatchSize.W;
    }

    public WanVideoConfig Config => _config;

    /// <summary>The dtype a forward's attention and FFN branches compute in: under <c>numerics.wanF16</c>,
    /// <c>numerics.ditF16</c>'s for one timestep group of a single-expert checkpoint whose branches fit F16
    /// (<see cref="WanVideoConfig.F16Branches"/>) on a backend with F16 activations, else F32. The residual stream is F32 either way.</summary>
    public DType BranchActivation(IBackend backend, bool singleGroup) =>
        singleGroup && EngineKnobs.WanF16.Value && _config.F16Branches && !_config.IsMixtureOfExperts && backend.SupportsF16Activations
            ? DitDtype.Act : DType.F32;

    /// <summary>The dtype a resident <see cref="FrameKvCache"/> for <see cref="ForwardFrame"/> stores in on <paramref name="backend"/>,
    /// at <paramref name="tokensPerFrame"/> tokens per frame and up to <paramref name="maxFrames"/> frames: the dtype the self-attention
    /// reads its keys and values in. That is the branch dtype, except under F32 branches on a backend whose planned row casts the
    /// attention's F32 operands to F16 at both the shortest and the longest prefix and reads the cache in place (CUDA's cuDNN row), where
    /// it is F16: that row reads the same values either way, and the cache takes half the memory and no per-step cast.</summary>
    public DType FrameCacheDType(IBackend backend, int tokensPerFrame, int maxFrames) =>
        _blocks[0].SelfAttentionKvDType(backend, BranchActivation(backend, singleGroup: true), tokensPerFrame, checked(tokensPerFrame * maxFrames));

    /// <summary>Whether the self-attention reads a <see cref="FrameKvCache"/> stored in <see cref="FrameCacheDType"/> in place at every prefix of the
    /// clip; when it does not, every block's attention copies its prefix in the branch dtype.</summary>
    public bool FrameCacheReadInPlace(IBackend backend, int tokensPerFrame, int maxFrames)
    {
        DType branch = BranchActivation(backend, singleGroup: true);
        return _blocks[0].SelfAttentionReadsPrefixInPlace(backend, branch, FrameCacheDType(backend, tokensPerFrame, maxFrames), tokensPerFrame,
            checked(tokensPerFrame * maxFrames));
    }

    /// <summary>The dtype one forward's branches compute in: <see cref="BranchActivation"/>, or F32 for a forward with an image
    /// context, whose path is F32-only, or the step cache, which keeps today's path. Context parallelism runs the same dtype
    /// as one GPU: <see cref="CpKvExchange"/> trades the K/V rows in whatever dtype the branch computes.</summary>
    internal DType ForwardActivation(IBackend backend, int timestepGroups, bool imageContext, bool stepCache) =>
        imageContext || stepCache ? DType.F32 : BranchActivation(backend, timestepGroups == 1);

    private readonly IDitOutputHead? _outputHead;

    /// <summary>Replaces the norm, modulation and linear output projection with a head of the caller's own (a model that
    /// predicts pixels instead of latent patches). Set at construction, so the weights the load reads and the weights
    /// <see cref="EnumerateWeights"/> reports cannot drift apart: with a head, the checkpoint does not need
    /// <c>proj_out.*</c> or <c>scale_shift_table</c>, and <see cref="Forward(IBackend, Tensor, Tensor, float[], DeviceFeatureCache?, CpForwardContext?)"/>
    /// returns the head's output instead of <c>[1, outChannels, T, H, W]</c>. The head's upsampling must equal the patch size,
    /// or the output would not be the input's size. Not combined with context parallelism. The caller owns the head.</summary>
    public IDitOutputHead? OutputHead
    {
        get => _outputHead;
        init
        {
            if (value is not null && value.Upsample != _config.PatchSize)
                throw new ArgumentException($"The head upsamples by {value.Upsample} but the patch size is {_config.PatchSize}; the output would not match the input's size.", nameof(value));
            _outputHead = value;
        }
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w)
    {
        // patch_embedding.weight [inner, in, pt, ph, pw] → [inner, patchVec] (contiguous).
        Tensor pw = w["patch_embedding.weight"];
        _patchW2d = WanDitOps.Reshape2d(pw, _config.InnerDim, _patchVec);
        w.TryGetValue("patch_embedding.bias", out _patchB);
        if (OutputHead is null)
        {
            if (!w.ContainsKey("proj_out.weight") && w.ContainsKey(ConvPixelHeadWeights.BottleneckKey))
                throw new NotSupportedException("This checkpoint predicts pixels through a convolutional head; build the transformer with a ConvPixelHead as its OutputHead.");
            _projOutW = w["proj_out.weight"]; w.TryGetValue("proj_out.bias", out _projOutB);
            _finalScaleShift = TensorCasts.LoadF32(w, "scale_shift_table");
        }
        _timeEmb1W = w["condition_embedder.time_embedder.linear_1.weight"]; w.TryGetValue("condition_embedder.time_embedder.linear_1.bias", out _timeEmb1B);
        _timeEmb2W = w["condition_embedder.time_embedder.linear_2.weight"]; w.TryGetValue("condition_embedder.time_embedder.linear_2.bias", out _timeEmb2B);
        _timeProjW = w["condition_embedder.time_proj.weight"]; w.TryGetValue("condition_embedder.time_proj.bias", out _timeProjB);
        _textW1 = w["condition_embedder.text_embedder.linear_1.weight"]; w.TryGetValue("condition_embedder.text_embedder.linear_1.bias", out _textB1);
        _textW2 = w["condition_embedder.text_embedder.linear_2.weight"]; w.TryGetValue("condition_embedder.text_embedder.linear_2.bias", out _textB2);
        _imgEmbedder.TryLoadWeights(w);
        for (int i = 0; i < _blocks.Length; i++) _blocks[i].LoadWeights(w, $"blocks.{i}");
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in EnumerateSharedWeights()) yield return t;
        for (int i = 0; i < _blocks.Length; i++) foreach (Tensor t in _blocks[i].EnumerateWeights()) yield return t;
    }

    /// <inheritdoc/>
    public int BlockCount => _blocks.Length;

    /// <inheritdoc/>
    public IStreamingBlock GetBlock(int idx) => _blocks[idx];

    /// <inheritdoc/>
    public Action<int>? BeforeBlockForward { get; set; }

    /// <summary>Everything outside the block stack: patch embed, time/text projections, the image embedder and the final layer. Defined as the complement of the blocks so <see cref="EnumerateWeights"/> stays their union and the two cannot drift.</summary>
    public IEnumerable<Tensor> EnumerateSharedWeights()
    {
        foreach (Tensor? t in new[] { _patchW2d, _patchB, _projOutW, _projOutB, _finalScaleShift,
            _timeEmb1W, _timeEmb1B, _timeEmb2W, _timeEmb2B, _timeProjW, _timeProjB, _textW1, _textB1, _textW2, _textB2 })
            if (t is not null) yield return t;
        foreach (Tensor t in _imgEmbedder.EnumerateWeights()) yield return t;
        if (OutputHead is not null)
            foreach (Tensor t in OutputHead.EnumerateWeights()) yield return t;
    }

    /// <summary>Velocity prediction. <paramref name="latent"/> is <c>[1, inChannels, T, H, W]</c>; <paramref name="encoder"/> is raw umT5 features <c>[L, textDim]</c>. Returns <c>[1, outChannels, T, H, W]</c>.</summary>
    public Tensor Forward(IBackend backend, Tensor latent, Tensor encoder, float timestep, DeviceFeatureCache? stepCache = null,
        CpForwardContext? cp = null) =>
        Forward(backend, latent, encoder, [timestep], stepCache, cp);

    /// <summary>I2V velocity prediction with CLIP image conditioning. <paramref name="imageEmbeds"/> is the CLIP
    /// penultimate hidden state <c>[seqImg, imageDim]</c>; it is projected by the image embedder and cross-attended in
    /// every block alongside the text context.</summary>
    public Tensor Forward(IBackend backend, Tensor latent, Tensor encoder, float[] timesteps, Tensor imageEmbeds, DeviceFeatureCache? stepCache = null) =>
        ForwardCore(backend, latent, encoder, timesteps, imageEmbeds, stepCache);

    /// <summary>Velocity prediction with per-latent-frame timesteps (the diffusers <c>expand_timesteps</c> TI2V path —
    /// I2V conditions the first latent frame at timestep 0 while the rest denoise). <paramref name="timesteps"/> is
    /// either one shared value or one value per latent frame group (<c>T / patch_t</c>); each frame's tokens get that
    /// frame's AdaLN modulation in every block and in the final layer.
    /// <para><paramref name="cp"/> switches to the context-parallel rank path: the token sequence is sliced to the
    /// rank's frame-aligned range, per-block self-attention K/V are exchanged with the peer rank via
    /// <see cref="CpKvExchange"/>, and the return value is the LOCAL projected rows <c>[Sr, outVec]</c> — the caller
    /// gathers ranks and unpatchifies. Null keeps the single-backend path byte-identical.</para></summary>
    public Tensor Forward(IBackend backend, Tensor latent, Tensor encoder, float[] timesteps, DeviceFeatureCache? stepCache = null,
        CpForwardContext? cp = null) =>
        ForwardCore(backend, latent, encoder, timesteps, null, stepCache, cp);

    /// <summary>Velocity prediction with in-context conditioning (Bernini-R): every stream of <paramref name="context"/> is
    /// patch-embedded like the target, joined to its tokens at the same timestep with its own source id in the rotary phase, and
    /// dropped again before the final layer. An empty list is the plain forward. Returns <c>[1, outChannels, T, H, W]</c>.</summary>
    public Tensor ForwardInContext(IBackend backend, Tensor latent, Tensor encoder, float timestep, IReadOnlyList<WanContextLatent> context)
    {
        ArgumentNullException.ThrowIfNull(context);
        foreach (WanContextLatent stream in context)
        {
            TensorShape shape = stream.Latent.Shape;
            if (shape.Rank != 5 || shape[0] != 1 || shape[1] != _config.InChannels || shape[2] % _config.PatchSize.T != 0
                || shape[3] % _config.PatchSize.H != 0 || shape[4] % _config.PatchSize.W != 0)
                throw new ArgumentException($"A context latent is [1, {_config.InChannels}, T, H, W] on the patch grid {_config.PatchSize}; got {shape}.", nameof(context));
        }
        return ForwardCore(backend, latent, encoder, [timestep], null, context: context.Count == 0 ? null : context);
    }

    private Tensor ForwardCore(IBackend backend, Tensor latent, Tensor encoder, float[] timesteps, Tensor? imageEmbeds,
        DeviceFeatureCache? stepCache = null, CpForwardContext? cp = null, Tensor? selfAttnMask = null,
        IReadOnlyList<WanContextLatent>? context = null)
    {
        int t = (int)latent.Shape[2], hh = (int)latent.Shape[3], ww = (int)latent.Shape[4];
        (int pt, int ph, int pw) = _config.PatchSize;
        int gt = t / pt, gh = hh / ph, gw = ww / pw;
        int s = gt * gh * gw;
        int dim = _config.InnerDim;
        int g = timesteps.Length;
        if (g != 1 && g != gt)
            throw new ArgumentException($"timesteps must have 1 or {gt} (latent frame groups) entries; got {g}.", nameof(timesteps));
        int tokensPerGroup = s / g;
        if (OutputHead is not null && cp is not null)
            throw new NotSupportedException("A custom output head does not run under context parallelism.");
        if (cp is not null)
        {
            if (stepCache is not null)
                throw new InvalidOperationException("Context parallelism excludes the step cache — the pipeline must gate it off.");
            if (cp.Plan.TotalTokens != s || cp.Plan.Frames != gt)
                throw new ArgumentException($"CP plan ({cp.Plan.Frames}f × {cp.Plan.TokensPerFrame}) does not match the latent grid ({gt}×{gh}×{gw}).", nameof(cp));
        }

        if (context is not null && OutputHead is not null)
            throw new NotSupportedException("In-context streams do not run with a custom output head.");

        (Tensor cos, Tensor sin) = context is null ? TargetRope(gt, gh, gw) : ContextRope(gt, gh, gw, context);
        // A self-attention mask is an F32-branch feature of the block (the F16 branches refuse one).
        DType act = selfAttnMask is not null ? DType.F32 : ForwardActivation(backend, g, imageEmbeds is not null, stepCache is not null);

        WanVideoDebugDump.Dump("latent_in", latent);   // raw transformer input, so the Python reference recomputes every stage
        Tensor hidden = WanDitOps.Patchify(backend, latent, _config.InChannels, dim, _config.PatchSize, _patchW2d!, _patchB);   // [S, dim]
        if (context is not null)
        {
            hidden = JoinContext(backend, hidden, context);
            // The whole sequence is one timestep group for the blocks.
            tokensPerGroup = (int)hidden.Shape[0];
        }
        WanVideoDebugDump.Dump("patch_embed", hidden);
        WanVideoDebugDump.Dump("in_encoder", encoder);
        if (WanVideoDebugDump.Enabled)
        {
            WanVideoDebugDump.DumpValues("timesteps", timesteps);
            if (imageEmbeds is not null) WanVideoDebugDump.Dump("clip_embeds", imageEmbeds);
        }

        // Context parallel: this rank keeps only its frame-aligned token range. Hidden rows slice on-device;
        // cos/sin slice host-side (they are host-authoritative absolute-position rows, so a rank slice keeps the
        // global positions). G>1 per-frame timesteps slice to the rank's frame range — the frame-aligned split
        // means group boundaries never straddle ranks, so per-group modulation stays exact with the GLOBAL
        // tokensPerGroup.
        int sEff = s;
        Tensor? cosLocal = null, sinLocal = null;
        float[] tsEff = timesteps;
        if (cp is not null)
        {
            CpRankRange range = cp.Plan.Ranks[cp.Rank];
            sEff = range.TokenCount;
            Tensor local = new Tensor(new TensorShape(sEff, dim), DType.F32);
            backend.SliceRows(local, hidden, range.TokenStart);
            hidden.Dispose();
            hidden = local;
            cosLocal = SliceHostRows(cos, range.TokenStart, sEff);
            sinLocal = SliceHostRows(sin, range.TokenStart, sEff);
            (cos, sin) = (cosLocal, sinLocal);
            if (g != 1) tsEff = timesteps[range.FrameStart..(range.FrameStart + range.FrameCount)];
            // One group covers this rank's tokens: the block's single-group helpers test tokensPerGroup == s for G == 1.
            if (g == 1) tokensPerGroup = sEff;
        }

        (Tensor temb, Tensor timestepProj) = WanDitOps.ConditionTimeGroups(backend, tsEff, _config.FreqDim, dim,
            _timeEmb1W!, _timeEmb1B, _timeEmb2W!, _timeEmb2B, _timeProjW!, _timeProjB);   // [G, dim], [G, 6, dim]
        WanVideoDebugDump.Dump("cond_temb", temb);
        WanVideoDebugDump.Dump("cond_timestepProj", timestepProj);
        WanVideoDebugDump.Dump("cond_cos", cos);
        WanVideoDebugDump.Dump("cond_sin", sin);
        (Tensor encoderProj, int imageContextLen) = GetOrBuildContext(backend, encoder, imageEmbeds, dim);

        Tensor cur = hidden;
        ConstantKvCache[]? textKv = _textKv is { } scope && scope.Activation == act ? scope.Caches : null;
        _fwdCounter++;
        string? vramLog = DeviceMemoryTrace.FilePath(EngineKnobs.WanVram);
        IKvRewrite? kvRewrite = cp is null ? null : new CpExchangeRewrite(cp.Exchange, cp.Rank, 0);

        // Across-step First-Block cache (single-stream FBC; QwenImageTransformer holds the dual-stream
        // reference wiring): block 0 always runs and its output is the gate indicator. Hit ⇒ blocks 1..N−1
        // are replaced by the previous full compute's residual (device Add); miss ⇒ the block-0 output
        // survives the loop as the anchor for StoreResidual. Null stepCache ⇒ byte-identical loop.
        Tensor? cacheAnchor = null;
        int startBlock = 0;
        if (stepCache is not null && _blocks.Length > 1)
        {
            if (vramLog is not null)
                DeviceMemoryTrace.RecordTo(vramLog, backend, $"wan fwd#{_fwdCounter} block 0");
            BeforeBlockForward?.Invoke(0);
            Tensor block0 = _blocks[0].Forward(backend, cur, encoderProj, timestepProj, _rope, cos, sin, tokensPerGroup,
                imageContextLen: imageContextLen, dbg: "b0", textKv: textKv?[0], branchDType: act, selfAttnMask: selfAttnMask);
            cur.Dispose();
            cur = block0;
            WanVideoDebugDump.Dump("blocks.0", cur);
            startBlock = 1;
            if (!stepCache.ShouldCompute(backend, cur))
            {
                Tensor reconstructed = stepCache.ApplyResidual(backend, cur);
                cur.Dispose();
                cur = reconstructed;
                startBlock = _blocks.Length;
            }
            else
            {
                cacheAnchor = cur;
            }
        }

        for (int i = startBlock; i < _blocks.Length; i++)
        {
            if (vramLog is not null)
                DeviceMemoryTrace.RecordTo(vramLog, backend, $"wan fwd#{_fwdCounter} block {i}");
            BeforeBlockForward?.Invoke(i);
            Tensor next = _blocks[i].Forward(backend, cur, encoderProj, timestepProj, _rope, cos, sin, tokensPerGroup,
                imageContextLen: imageContextLen, dbg: i == 0 ? "b0" : null, selfAttnKvRewrite: kvRewrite, textKv: textKv?[i],
                branchDType: act, selfAttnMask: selfAttnMask);
            if (!ReferenceEquals(cur, cacheAnchor)) cur.Dispose();
            cur = next;
            WanVideoDebugDump.Dump($"blocks.{i}", cur);
        }

        if (cacheAnchor is not null)
        {
            stepCache!.StoreResidual(backend, cacheAnchor, cur);
            cacheAnchor.Dispose();
        }
        timestepProj.Dispose();   // cos/sin/encoderProj live in the per-generation caches — not per-forward temporaries

        if (context is not null)
        {
            Tensor target = new Tensor(new TensorShape(s, dim), DType.F32);
            backend.SliceRows(target, cur, 0);
            cur.Dispose();
            cur = target;
            tokensPerGroup = s;
        }

        if (OutputHead is { } head)
        {
            Tensor headOutput;
            // The head's last layers are the memory peak of a pixel model, so a caller may catch its failure and retry.
            using (cur)
            using (temb)
                headOutput = head.Forward(backend, cur, temb, (gt, gh, gw));
            WanVideoDebugDump.DumpOutput(headOutput);
            return headOutput;
        }

        Tensor projected = WanDitOps.FinalLayer(backend, cur, temb, _finalScaleShift!, _projOutW!, _projOutB, sEff, dim, _config.Eps, tokensPerGroup);
        cur.Dispose();
        temb.Dispose();
        if (cp is not null)
        {
            cosLocal!.Dispose();
            sinLocal!.Dispose();
            return projected;   // local [Sr, outVec] rows — the pipeline gathers ranks + unpatchifies
        }
        Tensor outVel = WanDitOps.Unpatchify(projected, _config.OutChannels, gt, gh, gw, _config.PatchSize);
        projected.Dispose();
        WanVideoDebugDump.DumpOutput(outVel);
        return outVel;
    }

    /// <summary>The velocity, pre-head hidden states and head modulation of one frame-wise forward
    /// (<see cref="ForwardFrame"/>); the caller disposes the hidden states and the modulation.</summary>
    /// <param name="Velocity"><c>[1, outChannels, 1, H, W]</c>.</param>
    /// <param name="Hidden">The last block's output, <c>[H·W/4, dim]</c> F32, before the final layer's norm.</param>
    /// <param name="Temb">The time embedding the final layer modulates with, <c>[1, dim]</c> F32.</param>
    public readonly record struct FrameForward(Tensor Velocity, Tensor Hidden, Tensor Temb);

    /// <summary>The patch embedding of one latent frame <c>[1, inChannels, 1, H, W]</c>: <c>[H·W/4, dim]</c> F32 tokens, the same
    /// embedding the blocks start from. A refinement network that reads the clean latent through the generator's own embedding
    /// uses this; the caller disposes the result.</summary>
    public Tensor PatchEmbedFrame(IBackend backend, Tensor latentFrame) =>
        WanDitOps.Patchify(backend, latentFrame, _config.InChannels, _config.InnerDim, _config.PatchSize, _patchW2d!, _patchB);

    /// <summary>One latent frame of an autoregressive (frame-wise causal) Wan model: denoise <paramref name="latentFrame"/>
    /// <c>[1, inChannels, 1, H, W]</c> at <paramref name="timestep"/> as frame <paramref name="frameIndex"/> of the clip, attending
    /// to the frames <paramref name="cache"/> holds for the earlier indices and to itself. Every block stores the frame's own keys
    /// and values in <paramref name="cache"/> (replacing what an earlier pass of the same frame stored), so calling this at a
    /// later timestep or at timestep 0 leaves the slot those passes' keys and values. The frame's RoPE time index is
    /// <paramref name="frameIndex"/>. Text conditioning is <paramref name="encoder"/>, as in <see cref="Forward(IBackend, Tensor, Tensor, float, DeviceFeatureCache?, CpForwardContext?)"/>.</summary>
    public FrameForward ForwardFrame(IBackend backend, Tensor latentFrame, Tensor encoder, float timestep, int frameIndex, FrameKvCache cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        if (latentFrame.Shape.Rank != 5 || latentFrame.Shape[0] != 1 || latentFrame.Shape[2] != _config.PatchSize.T)
            throw new ArgumentException($"A frame is [1, C, {_config.PatchSize.T}, H, W]; got {latentFrame.Shape}.", nameof(latentFrame));
        if (cache.Layers != _blocks.Length)
            throw new ArgumentException($"The cache spans {cache.Layers} layers; the model has {_blocks.Length}.", nameof(cache));
        // Checked before anything is allocated or written: a bad call must leave the cache as it was.
        if (frameIndex < 0 || frameIndex >= cache.MaxFrames)
            throw new ArgumentOutOfRangeException(nameof(frameIndex), frameIndex, $"The cache holds {cache.MaxFrames} frames.");
        for (int earlier = 0; earlier < frameIndex; earlier++)
        {
            for (int layer = 0; layer < cache.Layers; layer++)
            {
                if (!cache.Has(layer, earlier))
                    throw new InvalidOperationException($"Frame {frameIndex} attends to frame {earlier}, which layer {layer} has not cached yet; run the earlier frames first.");
            }
        }
        if (OutputHead is not null)
            throw new NotSupportedException("A frame-wise forward does not run with a custom output head.");
        (int _, int ph, int pw) = _config.PatchSize;
        int gh = (int)latentFrame.Shape[3] / ph, gw = (int)latentFrame.Shape[4] / pw;
        int s = gh * gw;
        int dim = _config.InnerDim;

        (Tensor cos, Tensor sin) = _rope.BuildCosSin([frameIndex], gh, gw);
        Tensor hidden = WanDitOps.Patchify(backend, latentFrame, _config.InChannels, dim, _config.PatchSize, _patchW2d!, _patchB);
        (Tensor temb, Tensor timestepProj) = WanDitOps.ConditionTimeGroups(backend, [timestep], _config.FreqDim, dim,
            _timeEmb1W!, _timeEmb1B, _timeEmb2W!, _timeEmb2B, _timeProjW!, _timeProjB);
        Tensor encoderProj;
        using (StageProfiler.Begin(backend, WanStageLabels.FrameWise, WanStageLabels.TextContext))
            (encoderProj, _) = GetOrBuildContext(backend, encoder, null, dim);
        // On a GPU backend this runs the F16 attention and FFN branches when BranchActivation picks F16 (L; S is F32 at inner width 1536,
        // with its cache in FrameCacheDType); the F32 oracle (ForwardFrameCausal) does not cover that path.
        DType act = BranchActivation(backend, singleGroup: true);
        ConstantKvCache[]? textKv = _textKv is { } scope && scope.Activation == act ? scope.Caches : null;

        Tensor cur = hidden;
        try
        {
            // Under the auto-promotion size, so without this every block's rotary uploads the tables again.
            backend.PreloadWeights([cos, sin]);
            for (int i = 0; i < _blocks.Length; i++)
            {
                if (BeforeBlockForward is { } beforeBlock)
                {
                    using StageProfiler.Scope _ = StageProfiler.Begin(backend, WanStageLabels.FrameWise, WanStageLabels.BlockStream);
                    beforeBlock(i);
                }
                Tensor next = _blocks[i].Forward(backend, cur, encoderProj, timestepProj, _rope, cos, sin, s,
                    selfAttnKvRewrite: cache.RewriteFor(i, frameIndex), textKv: textKv?[i], branchDType: act);
                cur.Dispose();
                cur = next;
            }
        }
        finally
        {
            backend.FreeWeights([cos, sin]);
            cos.Dispose();
            sin.Dispose();
        }
        timestepProj.Dispose();

        Tensor projected = WanDitOps.FinalLayer(backend, cur, temb, _finalScaleShift!, _projOutW!, _projOutB, s, dim, _config.Eps, s);
        Tensor velocity = WanDitOps.Unpatchify(projected, _config.OutChannels, 1, gh, gw, _config.PatchSize);
        projected.Dispose();
        return new FrameForward(velocity, cur, temb);
    }

    /// <summary>The next frames of a camera-controlled stream, for a model whose attention slides over <paramref name="window"/> and whose output head keeps
    /// its own history (PixVid's world model). <paramref name="frames"/> is <c>[1, inChannels, F, H, W]</c>, usually one frame, or a finished frame
    /// at timestep 0 followed by a new one, so that the finished frame's keys are written for good in the same pass. Each frame attends to the frames
    /// before it in the window and to itself.</summary>
    /// <param name="timesteps">One per frame.</param>
    /// <param name="firstFrame">The index of the first frame in the stream. A frame of an earlier pass may run again and replaces its keys.</param>
    /// <param name="cameras">One per frame.</param>
    /// <param name="headHistory">The output head's history over frame axis 2. This pass stages the history the next frame needs; the caller commits it
    /// once the frame is final.</param>
    /// <param name="headContextFrames">How many of these frames the next pass's head follows; null for all.</param>
    /// <returns>The head's output for every frame; the caller owns it.</returns>
    public Tensor ForwardCameraWindow(IBackend backend, Tensor frames, Tensor encoder, float[] timesteps, int firstFrame, IReadOnlyList<FrameCamera> cameras,
        CameraFrameWindow window, CausalStreamCache headHistory, int? headContextFrames = null)
    {
        ArgumentNullException.ThrowIfNull(timesteps);
        ArgumentNullException.ThrowIfNull(cameras);
        ArgumentNullException.ThrowIfNull(window);
        ArgumentNullException.ThrowIfNull(headHistory);
        (int pt, int ph, int pw) = _config.PatchSize;
        if (OutputHead is not IStreamingDitOutputHead head)
            throw new NotSupportedException("A camera window forward needs an output head that renders a stream.");
        if (frames.Shape.Rank != 5 || frames.Shape[0] != 1 || frames.Shape[1] != _config.InChannels || pt != 1 || frames.Shape[3] % ph != 0 || frames.Shape[4] % pw != 0)
            throw new ArgumentException($"The frames are [1, {_config.InChannels}, F, H, W] on the patch grid {_config.PatchSize}, with a temporal patch of 1; got {frames.Shape}.", nameof(frames));
        int count = (int)frames.Shape[2], gh = (int)frames.Shape[3] / ph, gw = (int)frames.Shape[4] / pw, dim = _config.InnerDim;
        if (timesteps.Length != count || cameras.Count != count)
            throw new ArgumentException($"{count} frames need as many timesteps and cameras; got {timesteps.Length} and {cameras.Count}.", nameof(timesteps));
        if (window.Keys.Layers != _blocks.Length)
            throw new ArgumentException($"The window spans {window.Keys.Layers} layers; the model has {_blocks.Length}.", nameof(window));

        using CameraWindowAttention attention = new(backend, window, _rope, firstFrame, cameras, gh, gw, _config.NumHeads, _config.HeadDim);
        (Tensor cos, Tensor sin) = attention.QueryTables;
        Tensor cur = WanDitOps.Patchify(backend, frames, _config.InChannels, dim, _config.PatchSize, _patchW2d!, _patchB);
        Tensor? temb = null, timestepProj = null;
        try
        {
            (temb, timestepProj) = WanDitOps.ConditionTimeGroups(backend, timesteps, _config.FreqDim, dim, _timeEmb1W!, _timeEmb1B, _timeEmb2W!, _timeEmb2B,
                _timeProjW!, _timeProjB);
            (Tensor context, _) = GetOrBuildContext(backend, encoder, null, dim);
            ConstantKvCache[]? textKv = _textKv is { } scope && scope.Activation == DType.F32 ? scope.Caches : null;
            for (int i = 0; i < _blocks.Length; i++)
            {
                int layer = i;
                BeforeBlockForward?.Invoke(i);
                Tensor next = _blocks[i].Forward(backend, cur, context, timestepProj, _rope, cos, sin, gh * gw, textKv: textKv?[i], branchDType: DType.F32,
                    selfAttention: (b, projections, input) => attention.Forward(b, projections, input, layer));
                cur.Dispose();
                cur = next;
                WanVideoDebugDump.Dump($"blocks.{i}", cur);
            }
            return head.ForwardStreaming(backend, cur, temb, (count, gh, gw), headHistory, headContextFrames);
        }
        finally
        {
            cur.Dispose();
            temb?.Dispose();
            timestepProj?.Dispose();
        }
    }

    /// <summary>The whole clip <paramref name="latent"/> <c>[1, C, F, H, W]</c> in one forward under a frame-causal self-attention mask,
    /// with one timestep per frame: frame <c>f</c> attends to frames up to <c>f</c> and every frame's keys come from its own
    /// timestep and latent. This is what the frame-by-frame <see cref="ForwardFrame"/> loop computes when each frame's cache slot
    /// holds the keys of its own pass, so it is the oracle for the cache and RoPE bookkeeping. F32 branches only.</summary>
    internal Tensor ForwardFrameCausal(IBackend backend, Tensor latent, Tensor encoder, float[] frameTimesteps, DeviceFeatureCache? stepCache = null)
    {
        int frames = (int)latent.Shape[2] / _config.PatchSize.T;
        int tokensPerFrame = (int)(latent.Shape[3] / _config.PatchSize.H * (latent.Shape[4] / _config.PatchSize.W));
        int[] indices = new int[frames];
        for (int f = 0; f < frames; f++)
            indices[f] = f;
        using Tensor mask = MatrixGame2Transformer.BuildBlockCausalMask(indices, tokensPerFrame, localAttnSize: 0, framesPerBlock: 1);
        return ForwardCore(backend, latent, encoder, frameTimesteps, null, stepCache, selfAttnMask: mask);
    }

    /// <summary>Keeps every block's text cross-attention K/V, per backend and context, pinned across the per-step activation
    /// sweep until the returned scope is disposed, for the forwards whose blocks carry <paramref name="activation"/>. The contexts
    /// must not be rewritten in place while it is open.</summary>
    public IDisposable CacheTextCrossAttentionKv(DType activation) =>
        TryCacheTextCrossAttentionKv(activation) ?? throw new InvalidOperationException("The text cross-attention K/V cache is already open.");

    /// <summary><see cref="CacheTextCrossAttentionKv"/>, or null when the cache is already open.</summary>
    public IDisposable? TryCacheTextCrossAttentionKv(DType activation)
    {
        ConstantKvCache[] caches = new ConstantKvCache[_blocks.Length];
        for (int i = 0; i < caches.Length; i++) caches[i] = new ConstantKvCache(contextsPerBackend: 2, pinned: true);
        TextKvScope scope = new(this, caches, activation);
        return Interlocked.CompareExchange(ref _textKv, scope, null) is null ? scope : null;
    }

    /// <summary>True while a text cross-attention K/V cache is open, for tests.</summary>
    internal bool TextCrossAttentionKvOpen => Volatile.Read(ref _textKv) is not null;

    /// <summary>Device bytes the cache holds for <paramref name="contexts"/> contexts of <paramref name="contextTokens"/> rows on one
    /// backend, in the <paramref name="activation"/> dtype.</summary>
    public long TextCrossAttentionKvBytes(int contextTokens, int contexts, DType activation) =>
        (long)_blocks.Length * contexts * 2L * contextTokens * _config.InnerDim * activation.SizeInBytes;

    private sealed class TextKvScope(WanVideoTransformer owner, ConstantKvCache[] caches, DType activation) : IDisposable
    {
        private int _disposed;

        public ConstantKvCache[] Caches => caches;

        public DType Activation => activation;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            Interlocked.CompareExchange(ref owner._textKv, null, this);
            foreach (ConstantKvCache cache in caches) cache.Clear();
        }
    }

    private (Tensor Cos, Tensor Sin) TargetRope(int gt, int gh, int gw)
    {
        BuildRopeCache(gt, gh, gw);
        return (_cosC!, _sinC!);
    }

    /// <summary>The rotary tables of the target followed by every context stream, cached by the whole layout.</summary>
    private (Tensor Cos, Tensor Sin) ContextRope(int gt, int gh, int gw, IReadOnlyList<WanContextLatent> context)
    {
        (int pt, int ph, int pw) = _config.PatchSize;
        float[] layout = new float[4 * (context.Count + 1)];
        (layout[0], layout[1], layout[2]) = (gt, gh, gw);
        for (int i = 0; i < context.Count; i++)
        {
            TensorShape shape = context[i].Latent.Shape;
            int at = 4 * (i + 1);
            (layout[at], layout[at + 1], layout[at + 2], layout[at + 3]) = (shape[2] / pt, shape[3] / ph, shape[4] / pw, context[i].SourceId);
        }
        foreach ((float[] key, Tensor cachedCos, Tensor cachedSin) in _contextRope)
            if (key.AsSpan().SequenceEqual(layout)) return (cachedCos, cachedSin);

        (Tensor cos, Tensor sin) = _rope.BuildCosSin(gt, gh, gw);
        for (int at = 4; at < layout.Length; at += 4)
        {
            (Tensor streamCos, Tensor streamSin) = _rope.BuildSourceCosSin((int)layout[at], (int)layout[at + 1], (int)layout[at + 2], layout[at + 3]);
            (cos, sin) = (AppendRows(cos, streamCos), AppendRows(sin, streamSin));
        }
        if (_contextRope.Count >= MaxContextRopeLayouts) ClearContextRope();
        _contextRope.Add((layout, cos, sin));
        return (cos, sin);
    }

    private Tensor AppendRows(Tensor top, Tensor bottom)
    {
        Tensor joined = WanDitOps.ConcatRows(top, bottom, _config.HeadDim);
        top.Dispose();
        bottom.Dispose();
        return joined;
    }

    private void ClearContextRope()
    {
        foreach ((_, Tensor cos, Tensor sin) in _contextRope)
        {
            cos.Dispose();
            sin.Dispose();
        }
        _contextRope.Clear();
    }

    /// <summary>Embeds every context stream and returns the target's tokens followed by theirs, consuming <paramref name="target"/>.</summary>
    private Tensor JoinContext(IBackend backend, Tensor target, IReadOnlyList<WanContextLatent> context)
    {
        Tensor[] parts = new Tensor[context.Count + 1];
        parts[0] = target;
        long rows = target.Shape[0];
        for (int i = 0; i < context.Count; i++)
        {
            parts[i + 1] = WanDitOps.Patchify(backend, context[i].Latent, _config.InChannels, _config.InnerDim, _config.PatchSize, _patchW2d!, _patchB);
            rows += parts[i + 1].Shape[0];
        }
        Tensor joined = new Tensor(new TensorShape(rows, _config.InnerDim), DType.F32);
        backend.Concat(joined, parts, 0);
        foreach (Tensor part in parts) part.Dispose();
        return joined;
    }

    private void BuildRopeCache(int gt, int gh, int gw)
    {
        if (_ropeKey == (gt, gh, gw)) return;
        _cosC?.Dispose(); _sinC?.Dispose();
        (_cosC, _sinC) = _rope.BuildCosSin(gt, gh, gw);
        _ropeKey = (gt, gh, gw);
    }

    /// <summary>The projected text(+image) context is timestep-independent — cache it per encoder tensor identity
    /// (with the image-embeds identity validated on hit for I2V, where the context also folds in the CLIP image and
    /// a HOST ConcatRows) so the projections + gelu + concat run once per generation instead of 2×/step. The cached
    /// tensor is host-materialized here, so it survives the pipeline's per-step FreeActivations (device copy
    /// re-uploads on demand; the host data stays authoritative).</summary>
    private (Tensor Ctx, int ImageContextLen) GetOrBuildContext(IBackend backend, Tensor encoder, Tensor? imageEmbeds, int dim)
    {
        // Keyed per backend: a context-parallel peer projects its own copy instead of reading the owner rank's tensor.
        if (_ctxCache.TryGetValue((encoder, backend), out (Tensor Ctx, int ImageContextLen, Tensor? ImgKey) cached)
            && ReferenceEquals(cached.ImgKey, imageEmbeds))
        {
            return (cached.Ctx, cached.ImageContextLen);
        }
        Tensor textProj = WanDitOps.TextEmbed(backend, encoder, dim, _textW1!, _textB1, _textW2!, _textB2);
        WanVideoDebugDump.Dump("cond_textProj", textProj);

        // I2V: project the CLIP image embeds and prepend them to the text context; the blocks split at imageContextLen.
        int imageContextLen = 0;
        Tensor encoderProj = textProj;
        if (imageEmbeds is not null && _imgEmbedder.IsLoaded)
        {
            Tensor imgProj = _imgEmbedder.Forward(backend, imageEmbeds, dim);
            WanVideoDebugDump.Dump("cond_imgProj", imgProj);
            imageContextLen = (int)imgProj.Shape[0];
            encoderProj = WanDitOps.ConcatRows(imgProj, textProj, dim);
            imgProj.Dispose();
            textProj.Dispose();
        }
        WanVideoDebugDump.Dump("cond_encoderProj", encoderProj);
        backend.OffloadActivation(encoderProj);   // host-materialize (see cache note above)
        if (_ctxCache.Count >= 8)   // cap: prompts/images changed across gens; drop the stale contexts
        {
            foreach ((Tensor ctx, _, _) in _ctxCache.Values) ctx.Dispose();
            _ctxCache.Clear();
        }
        // Same-encoder re-entry with a different image replaces the stale entry (dispose the old context).
        if (_ctxCache.Remove((encoder, backend), out (Tensor Ctx, int ImageContextLen, Tensor? ImgKey) stale)) stale.Ctx.Dispose();
        _ctxCache[(encoder, backend)] = (encoderProj, imageContextLen, imageEmbeds);
        return (encoderProj, imageContextLen);
    }

    /// <summary>Builds the per-generation rope + text-context caches on the CALLING thread — load-bearing before
    /// context-parallel forks: two rank threads must never race the first-touch builds of the shared
    /// <c>_cosC</c>/<c>_sinC</c>/<c>_ctxCache</c> state (after this, in-forward access is read-only cache hits).</summary>
    public void PrewarmSequenceCaches(IBackend backend, int gridT, int gridH, int gridW, params Tensor[] encoders)
    {
        BuildRopeCache(gridT, gridH, gridW);
        foreach (Tensor encoder in encoders) GetOrBuildContext(backend, encoder, null, _config.InnerDim);
    }

    internal Tensor? CachedContextForTests(IBackend backend, Tensor encoder) =>
        _ctxCache.TryGetValue((encoder, backend), out (Tensor Ctx, int ImageContextLen, Tensor? ImgKey) cached) ? cached.Ctx : null;

    /// <summary>Host row slice of a host-authoritative <c>[rows, cols]</c> tensor (the rope cos/sin tables) — no
    /// backend involvement, safe from concurrent rank threads.</summary>
    private static Tensor SliceHostRows(Tensor src, int rowStart, int rowCount)
    {
        int cols = (int)src.Shape[1];
        Tensor o = new Tensor(new TensorShape(rowCount, cols), DType.F32);
        long bytes = (long)rowCount * cols * 4;
        Buffer.MemoryCopy((float*)src.DataPointer + (long)rowStart * cols, (float*)o.DataPointer, bytes, bytes);
        return o;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _patchW2d = _patchB = _projOutW = _projOutB = _finalScaleShift = null;
            _timeEmb1W = _timeEmb1B = _timeEmb2W = _timeEmb2B = _timeProjW = _timeProjB = null;
            _textW1 = _textB1 = _textW2 = _textB2 = null;
            _imgEmbedder.Clear();
            ClearContextRope();
        }
        GC.SuppressFinalize(this);
    }

    /// <summary>Reference identity on both the encoder and the backend (a context is owned by the rank that built it).</summary>
    private sealed class CtxKeyComparer : IEqualityComparer<(Tensor Encoder, IBackend Backend)>
    {
        public bool Equals((Tensor Encoder, IBackend Backend) a, (Tensor Encoder, IBackend Backend) b) =>
            ReferenceEquals(a.Encoder, b.Encoder) && ReferenceEquals(a.Backend, b.Backend);

        public int GetHashCode((Tensor Encoder, IBackend Backend) k) =>
            HashCode.Combine(RuntimeHelpers.GetHashCode(k.Encoder), RuntimeHelpers.GetHashCode(k.Backend));
    }
}
