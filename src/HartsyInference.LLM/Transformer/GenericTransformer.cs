using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Decode;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer.Compression;
using HartsyInference.LLM.Transformer.Quant;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Transformer;

/// <summary>Config-driven dense decoder transformer — the reusable spine for LLM text generation: one forward path serves Qwen2, Qwen3, and Llama-lineage models, the differences (QKV bias, per-head Q/K RMSNorm, decoupled head dimension, tied head) being <see cref="TransformerConfig"/> flags.</summary>
/// <remarks>Built for full GPU residency: every op is an <see cref="IBackend"/> call, no activation is read on the host mid-forward, weights are the raw loaded tensors (stable references) handed to <see cref="IBackend.PreloadWeights"/> so each uploads once and every projection hits the weight cache, and K/V grow on-device via <see cref="KvCache"/>. Validated against the per-family reference decoders. Scope: batch = 1, F32, pre-norm + SwiGLU + causal attention.</remarks>
public sealed unsafe class GenericTransformer : IDisposable, HartsyInference.LLM.Generation.IGraphDecodeRowSource, IExpertOffloadTarget
{
    /// <summary>Layers a cancellable forward lets the device have in flight: two keeps the next layer queued behind the
    /// running one, so the bound costs no device time, while a stop leaves at most that much to drain.</summary>
    private const int RunAheadLayers = 2;

    private readonly TransformerConfig _cfg;
    private readonly Layer[] _layers;
    // The two attention shapes the graph's device-position attention takes only where LlmGraphDecodeWindowSoftcap is set: a
    // sliding window in some layer (the per-layer test is the one every call site uses), and an attention logit soft-cap.
    private readonly bool _usesLocalWindow;
    private readonly bool _usesWindowOrSoftcap;
    private HashSet<Tensor>? _ownedHeadlessCopies;
    private Tensor? _embed;
    private Tensor? _posEmbed;   // GPT-2/StarCoder absolute position table [maxPos, hidden] (host gather); null otherwise
    private Tensor? _embedNorm, _embedNormBias;   // BLOOM word-embedding LayerNorm (applied before the first block)
    private Tensor? _finalNorm;
    private Tensor? _finalNormBias;   // zero bias for the LayerNorm path (Cohere)
    private Tensor? _lmHead;   // null when tied — reuse _embed.

    /// <summary>The host gather table of the embedding; with tied embeddings also the head a stage may make resident.</summary>
    internal Tensor? EmbeddingTable => _embed;

    /// <summary>Decoder layers actually built — the stack the preload ranges must cover.</summary>
    internal int LayerCount => _layers.Length;
    // Tied models: the original QUANTIZED embed, kept for the lm_head GEMV. The F32 _embed is host-only (gather);
    // this quantized copy is what goes to the GPU + the fused decode GEMV — 4-5× less HBM/token than the F32 head,
    // and ~0.5 GB less VRAM (we preload this instead of the F32 table).
    private Tensor? _lmHeadQuant;
    private int _disposed;
    // Graph-decode RoPE table (see EnsureRopeTableForGraphDecode): built once, lazily, at the first capacity a
    // caller needs; rebuilt only if a LATER call needs more positions than currently built. The old table is
    // disposed on rebuild (not leaked) — safe by construction, see that method's doc.
    private Tensor? _graphDecodeCos, _graphDecodeSin;
    // Gemma-3 dual-RoPE: local (sliding-window) layers rotate with a different base frequency. Built alongside
    // the global tables when RopeLocalTheta > 0; ForwardGraphDecodeStep selects per layer via IsGlobalLayer.
    private Tensor? _graphDecodeCosLocal, _graphDecodeSinLocal;
    private int _graphDecodeCapacity;
    // Granite/MiniCPM-family embedding scale, pre-applied once to a dedicated GPU copy of the embed table for the
    // graph-decode gather kernel (see EnsureEmbedResidentForGraphDecode) — EmbedGatherDecodeStep has no scale
    // parameter, unlike EmbedLookup's host gather which multiplies per call.
    private Tensor? _graphDecodeEmbedScaled;
    // The QUANTIZED embed table (Q8_0, Q5_0, Q4_K or Q6_K) as loaded. Graph decode gathers it directly on backends that report
    // CanGatherQuantEmbed, so no F32 device copy is made. For a tied model this is the same tensor as
    // _lmHeadQuant (no extra upload). Null for every other dtype, which keeps the F32 gather path.
    private Tensor? _embedGatherQuant;
    // An untied quantized embed table is never uploaded: graph decode embeds from a host row written before each replay
    // (see StagesGraphDecodeEmbedRows). _embed holds the same values on the host, and that is where the row is read from.
    private bool _embedRowsStaged;
    // Native scratch for the scaled row (embedding scale != 1), reused across steps.
    private float* _embedRowScratch;
    // Gemma-4 per-layer embeddings (PLE): a top-level small embedding table + projection, shared across every
    // layer (each layer additionally has its own gate/proj/post-norm — see Layer). Null when PerLayerEmbeddingDim=0.
    private Tensor? _perLayerTokEmbd, _perLayerModelProj, _perLayerProjNorm;
    private Tensor? _perLayerTokEmbdRaw;   // quantized original — device-resident PLE gather for graph decode

    /// <summary>The architecture this transformer was built for.</summary>
    public TransformerConfig Config => _cfg;

    /// <summary>Creates the transformer for the given architecture (weights loaded separately).</summary>
    public GenericTransformer(TransformerConfig cfg) : this(cfg, skipProjectionFusion: false) { }

    /// <summary>The profiled CPU loader can keep the original projections without also
    /// allocating concatenated copies. A checkpoint's own fused weights remain intact.</summary>
    internal GenericTransformer(TransformerConfig cfg, bool skipProjectionFusion)
    {
        RefuseCompressedKvLayers(cfg);
        _cfg = cfg;
        _layers = new Layer[cfg.NumLayers];
        for (int i = 0; i < cfg.NumLayers; i++) _layers[i] = new Layer(cfg, skipProjectionFusion);
        _usesLocalWindow = cfg.SlidingWindow > 0 && Enumerable.Range(0, cfg.NumLayers).Any(i => !cfg.IsGlobalLayer(i));
        _usesWindowOrSoftcap = _usesLocalWindow || cfg.AttnLogitSoftcap > 0f;
    }

    // Compressed-KV (HCA) and DSA layers are config-selectable but not wired into this decoder yet; refusing beats running them as standard attention.
    private static void RefuseCompressedKvLayers(TransformerConfig cfg)
    {
        if (cfg.CompressRatios is null) return;
        if (cfg.CompressRatios.Count != cfg.NumLayers)
            throw new ArgumentException("CompressRatios must hold one entry per layer.", nameof(cfg));
        for (int i = 0; i < cfg.NumLayers; i++)
        {
            LayerAttentionKind kind = cfg.AttentionKindFor(i);
            if (kind.IsStandard) continue;
            string name = kind.IsDsa ? "DSA sparse attention" : "compressed-KV attention";
            throw new NotSupportedException(
                $"Layer {i} uses {name} (compress_ratio {cfg.CompressRatios[i]}), which GenericTransformer does not run yet.");
        }
    }

    // F32 for the host-side embedding gather and the norm/bias vectors. Dequantizes quantized GGUF tensors
    // (rare for norms; possible for the embed table) so loading never throws on a quant dtype.
    /// <summary>Projection dispatch: float weights always take cuBLAS <see cref="IBackend.Linear"/>; quantized weights take the low-VRAM <see cref="IBackend.QuantizedMatMul"/> when <paramref name="lowVram"/> is set (weight stays compressed, transient dequant), else the faster <see cref="IBackend.Linear"/> path (dequants + caches an F16 weight).</summary>
    internal static void Project(IBackend backend, Tensor output, Tensor input, Tensor weight, Tensor? bias, bool lowVram)
    
    {
        ProjectionOps.Project(backend, output, input, weight, bias, lowVram);
    }

    /// <summary>F32 view-or-copy: dequantizes quantized tensors, casts 16-bit floats, returns the SAME reference when already F32 (callers check <c>ReferenceEquals</c> before disposing).</summary>
    /// <remarks>A ComfyUI <c>int8_tensorwise</c> weight is plain I8 whose scale — and, under ConvRot, whose basis —
    /// lives on <see cref="Tensor.QuantInfo"/>, so it is not <c>IsQuantized</c> and a cast would read a different
    /// weight rather than refuse. The embedding table of an int8 checkpoint reaches here, and it is host-gathered.</remarks>
    internal static Tensor EnsureF32(Tensor t)
    
    {
        return ProjectionOps.EnsureF32(t);
    }

    /// <summary>True when every part can be byte-concatenated without losing a quantization companion or a LoRA adjunct; see
    /// <see cref="ProjectionOps.Fusable"/>.</summary>
    private static bool Fusable(params Tensor?[] parts) => ProjectionOps.Fusable(parts);

    /// <summary>Record only new storage for GGUF rollback or an owned headless load.
    /// A mapped input, a row view or a previously converted weight keeps its original owner.</summary>
    private readonly struct WeightLoad(HashSet<Tensor>? rollback)
    {
        internal Tensor Own(Tensor copy)
        {
            try
            {
                rollback?.Add(copy);
                return copy;
            }
            catch
            {
                copy.Dispose();
                throw;
            }
        }

        internal Tensor F32(Tensor source) => Norm(source, addOne: false);

        internal Tensor Norm(Tensor source, bool addOne)
        {
            Tensor result = LoadNorm(source, addOne);
            return ReferenceEquals(result, source) ? result : Own(result);
        }

        internal Tensor ConcatRows(params Tensor[] parts) => Own(ProjectionOps.ConcatRows(parts));
    }

    /// <summary>Loads an RMSNorm weight to F32, optionally baking Gemma's <c>(1 + weight)</c> offset into a fresh tensor so the runtime norm op is the standard one and no borrowed GGUF mmap/cached weight is mutated in place.</summary>
    private static Tensor LoadNorm(Tensor t, bool addOne) => NormWeights.Load(t, addOne);

    /// <summary>A zeroed bias vector of length <paramref name="n"/> for the LayerNorm path (models that use LayerNorm but ship no norm bias, e.g. Cohere).</summary>
    private static Tensor ZeroBias(int n)
    {
        Tensor b = new(new TensorShape(n), DType.F32);
        float* p = (float*)b.DataPointer;
        for (int i = 0; i < n; i++) p[i] = 0f;
        return b;
    }

    /// <summary>An all-ones F32 vector of length <paramref name="n"/>: the weight a weightless RMSNorm passes to <see cref="IBackend.RmsNorm"/>.</summary>
    internal static Tensor Ones(int n)
    {
        Tensor ones = new(new TensorShape(n), DType.F32);
        ones.AsSpan<float>().Fill(1f);
        return ones;
    }

    /// <summary>Loads a LayerNorm bias (F32) under <paramref name="key"/>, or a zeroed length-<paramref name="n"/> vector when the checkpoint ships none (Cohere has no norm bias; StableLM/GPT-2-lineage do).</summary>
    private static Tensor LoadBiasOrZero(IReadOnlyDictionary<string, Tensor> w, string key, int n, WeightLoad load = default)
        => w.TryGetValue(key, out Tensor? b) ? load.F32(b) : load.Own(ZeroBias(n));

    /// <summary>A zeroed tensor of the given shape (used to pad MLA's value heads up to the q/k head dim so the shared FlashAttention kernel, which assumes equal k/v dims, can be reused).</summary>
    private static Tensor ZeroTensor(TensorShape shape)
    {
        Tensor z = new(shape, DType.F32);
        long n = z.ElementCount;
        float* p = (float*)z.DataPointer;
        for (long i = 0; i < n; i++) p[i] = 0f;
        return z;
    }

    /// <summary>Returns an owned copy of <paramref name="hidden"/> (used to pass a layer through unchanged, e.g. an mllama cross-attention layer with no image present).</summary>
    private static Tensor CopyHidden(IBackend backend, Tensor hidden)
    {
        Tensor copy = new(hidden.Shape, DType.F32);
        backend.CopyTo(copy, hidden);
        return copy;
    }

    /// <summary>Normalizes <paramref name="input"/> with <paramref name="weight"/> using LayerNorm (mean-centered, Cohere) or RMSNorm (everything else).</summary>
    private static void Normalize(IBackend backend, Tensor output, Tensor input, Tensor weight, Tensor? bias, bool layerNorm, float eps)
    
    {
        ProjectionOps.Normalize(backend, output, input, weight, bias, layerNorm, eps);
    }

    /// <summary>Loads weights from an HF-style key dict; <paramref name="prefix"/> is everything up to (not including) <c>embed_tokens</c> (e.g. <c>"model"</c> for a standalone checkpoint).</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, string? lmHeadKey = null)
        => LoadWeightsCore(w, prefix, lmHeadKey, rollback: null);

    internal void LoadWeightsCore(IReadOnlyDictionary<string, Tensor> w, string prefix, string? lmHeadKey, HashSet<Tensor>? rollback,
        bool keepPackedEmbedding = false)
    {
        ThrowIfDisposed();
        WeightLoad load = new(rollback);
        Tensor embedRaw = w[$"{prefix}.embed_tokens.weight"];
        _embed = keepPackedEmbedding ? embedRaw : load.F32(embedRaw);
        // Keep the raw (quantized OR 16-bit-float) tied embed for the lm_head so the decode projection runs the
        // fused GEMV over the native weight instead of a full-size F32 GEMM. For a large vocab this is the decode
        // bottleneck: Orpheus's 156,940×3072 head was 221 ms/token (~90% of decode) as an F32 GEMM vs ~a few ms
        // as a BF16 fused GEMV. (Qwen 151k×1024 quant head was ~28% of decode time — same fix, quant dtype.)
        if (_cfg.TieWordEmbeddings && (embedRaw.DType.IsQuantized || embedRaw.DType == DType.BF16 || embedRaw.DType == DType.F16))
            _lmHeadQuant = embedRaw;
        if (embedRaw.DType == DType.Q8_0 || embedRaw.DType == DType.Q5_0 || embedRaw.DType == DType.Q4_K || embedRaw.DType == DType.Q6_K)
            _embedGatherQuant = embedRaw;
        // An untied quantized table is staged from the host row instead of uploaded for the gather (the Qwen2.5 Q5_0 table is 89 MiB).
        _embedRowsStaged = !keepPackedEmbedding && !_cfg.TieWordEmbeddings && embedRaw.DType.IsQuantized;
        if (_cfg.AbsolutePositionEmbeddings) _posEmbed = load.F32(w[$"{prefix}.embed_positions.weight"]);
        if (_cfg.EmbeddingLayerNorm)
        {
            _embedNorm = load.F32(w[$"{prefix}.embed_norm.weight"]);
            _embedNormBias = load.F32(w[$"{prefix}.embed_norm.bias"]);
        }
        _finalNorm = load.Norm(w[$"{prefix}.norm.weight"], _cfg.RmsNormAddOne);
        if (_cfg.UseLayerNorm) _finalNormBias = LoadBiasOrZero(w, $"{prefix}.norm.bias", _cfg.HiddenSize, load);
        if (_cfg.PerLayerEmbeddingDim > 0)
        {
            _perLayerTokEmbdRaw = w[$"{prefix}.per_layer_token_embd.weight"];
            _perLayerTokEmbd = load.F32(_perLayerTokEmbdRaw);
            _perLayerModelProj = w[$"{prefix}.per_layer_model_proj.weight"];
            _perLayerProjNorm = load.Norm(w[$"{prefix}.per_layer_proj_norm.weight"], addOne: false);
        }
        for (int i = 0; i < _layers.Length; i++) _layers[i].LoadWeights(w, $"{prefix}.layers.{i}", i, load);
        // lm_head stays in its loaded dtype (quant kept for the dequant/fused matmul path); the matmul backend
        // handles quantized weights. Only the embed table is forced to F32 (host gather).
        if (!_cfg.TieWordEmbeddings) _lmHead = w[lmHeadKey ?? "lm_head.weight"];
    }

    /// <summary>Installs MXFP4-packed routed experts into MoE layer <paramref name="layer"/>, after <see cref="LoadWeights"/> loaded the rest of the layer.
    /// The packed bytes and their scales stay as the caller's tensors hold them (nothing is widened or copied), and both are listed by
    /// <see cref="EnumerateWeights"/> so a preload makes them resident together.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="layer"/> is outside the stack.</exception>
    /// <exception cref="InvalidOperationException">The layer is not a MoE layer.</exception>
    public void LoadPackedExperts(int layer, IReadOnlyList<PackedMxfp4Expert> experts)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(experts);
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(layer, _layers.Length);
        _layers[layer].LoadPackedExperts(experts);
    }

    /// <summary>Loads a headless transformer body — decoder layers + final RMSNorm only, no <c>embed_tokens</c>/<c>lm_head</c> — used when an outer model owns the embedding table(s) and output head(s) and drives the body via <see cref="ForwardEmbeds"/> (e.g. Sesame CSM, Kyutai, Qwen3-TTS). Do not call <see cref="Forward"/> or <see cref="ProjectLogits"/> on a headless instance.</summary>
    public void LoadWeightsHeadless(IReadOnlyDictionary<string, Tensor> w, string prefix)
        => LoadHeadlessCore(w, prefix, includeEmbedding: false, default);

    /// <summary>Loads <c>embed_tokens</c> + decoder layers + final norm — no <c>lm_head</c>. For a sub-stack whose output is consumed by something other than a vocabulary projection (VibeVoice-Realtime's 20-layer TTS backbone: its last hidden state feeds a diffusion head and a binary EOS classifier, never a <c>lm_head</c>). Same idea as <see cref="LoadWeightsNoFinalNorm"/> one tensor over.</summary>
    public void LoadWeightsNoLmHead(IReadOnlyDictionary<string, Tensor> w, string prefix)
        => LoadHeadlessCore(w, prefix, includeEmbedding: true, default);

    /// <summary>Builds a headless stack that owns its casts and fusion buffers. The caller retains all input tensors.</summary>
    internal static GenericTransformer LoadOwnedHeadless(TransformerConfig config, IReadOnlyDictionary<string, Tensor> weights,
        string prefix, bool includeEmbedding)
    {
        GenericTransformer model = new(config) { _ownedHeadlessCopies = new(ReferenceEqualityComparer.Instance) };
        try
        {
            model.LoadHeadlessCore(weights, prefix, includeEmbedding, new WeightLoad(model._ownedHeadlessCopies));
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    private void LoadHeadlessCore(IReadOnlyDictionary<string, Tensor> w, string prefix, bool includeEmbedding, WeightLoad load)
    {
        ThrowIfDisposed();
        if (includeEmbedding) _embed = load.F32(w[$"{prefix}.embed_tokens.weight"]);
        _finalNorm = load.Norm(w[$"{prefix}.norm.weight"], _cfg.RmsNormAddOne);
        if (_cfg.UseLayerNorm) _finalNormBias = LoadBiasOrZero(w, $"{prefix}.norm.bias", _cfg.HiddenSize, load);
        for (int i = 0; i < _layers.Length; i++) _layers[i].LoadWeights(w, $"{prefix}.layers.{i}", i, load);
    }

    /// <summary>Loads <c>embed_tokens</c> + decoder layers only — no final norm, no <c>lm_head</c>. For a sub-stack genuinely trained without a final norm (VibeVoice-Realtime's 4-layer text encoder, whose checkpoint has no <c>norm.weight</c> key at all — its reference implementation runs it through <c>nn.Identity()</c>). Always call <see cref="ForwardEmbeds"/> with <c>applyFinalNorm: false</c> on an instance loaded this way, since <see cref="_finalNorm"/> stays null.</summary>
    public void LoadWeightsNoFinalNorm(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        ThrowIfDisposed();
        Tensor embedRaw = w[$"{prefix}.embed_tokens.weight"];
        _embed = EnsureF32(embedRaw);
        for (int i = 0; i < _layers.Length; i++) _layers[i].LoadWeights(w, $"{prefix}.layers.{i}", i);
    }

    /// <summary>The separate output projection, exactly as <see cref="EnumerateWeights"/> lists it; null when the head is tied to the embedding table.</summary>
    public Tensor? OutputHead => _lmHead;

    /// <summary>All weight tensors (stable references) for <see cref="IBackend.PreloadWeights"/>/<see cref="IBackend.FreeWeights"/>.</summary>
    public IEnumerable<Tensor> EnumerateWeights(bool includeRedundantSplits = true)
    {
        // The embedding table is gathered host-side. Upload it to the GPU only when it doubles as the (tied)
        // lm_head; when the model has a separate lm_head, _embed is host-only — skip it (saves real VRAM, e.g.
        // ~0.8 GB for DeepSeek-V2-Lite's 102k×2048 F32 table).
        // Tied lm_head: upload the QUANTIZED head (fused GEMV, ~0.5 GB less VRAM) when available; else the F32
        // table. Untied: _embed is host-only (gather), skip it — the separate _lmHead covers the projection.
        if (_cfg.TieWordEmbeddings)
        {
            if (_lmHeadQuant is not null) yield return _lmHeadQuant;
            else if (_embed is not null) yield return _embed;
        }
        if (_embedNorm is not null) { yield return _embedNorm; yield return _embedNormBias!; }
        if (_finalNorm is not null) yield return _finalNorm;
        if (_finalNormBias is not null) yield return _finalNormBias;
        // _perLayerTokEmbd is gathered host-side (ComputePerLayerInputs), like _embed — never uploaded. It can be
        // huge (Gemma-4 E2B: [8960, 262144] — 6x wider than the main embed table) so skipping the GPU upload
        // matters, not just style: forcing it resident nearly OOM'd a 12GB card on a 2GB checkpoint.
        if (_perLayerModelProj is not null) { yield return _perLayerModelProj; yield return _perLayerProjNorm!; }
        if (_lmHead is not null) yield return _lmHead;
        foreach (Layer l in _layers)
            foreach (Tensor t in l.EnumerateWeights(includeRedundantSplits)) yield return t;
    }

    /// <summary><see cref="EnumerateWeights"/> arranged for <see cref="IBackend.PreloadWeightGroups"/>: each MoE layer's
    /// routed experts as one group per projection, and every other weight as a group of one. The same tensors as
    /// <see cref="EnumerateWeights"/>, each exactly once.</summary>
    /// <param name="includeRedundantSplits">Include split originals kept beside fused copies.</param>
    /// <param name="includeExperts">Include the routed experts; false for expert offload, where a cache owns their residency.</param>
    public IEnumerable<IReadOnlyList<Tensor>> EnumerateWeightGroups(bool includeRedundantSplits = true, bool includeExperts = true)
    {
        HashSet<Tensor> grouped = new(ReferenceEqualityComparer.Instance);
        foreach (Layer l in _layers)
        {
            foreach (IReadOnlyList<Tensor> group in l.EnumerateExpertGroups())
            {
                foreach (Tensor t in group) grouped.Add(t);
                if (includeExperts) yield return group;
            }
        }
        foreach (Tensor t in EnumerateWeights(includeRedundantSplits))
        {
            if (!grouped.Contains(t)) yield return [t];
        }
    }

    /// <inheritdoc/>
    public int ExpertHiddenSize => _cfg.HiddenSize;

    /// <summary>Per-row router indices (BailingMoeV2 named routers: 0 gate, 1 image_gate) for the next forward, one entry per row of its token batch;
    /// null (default) sends every row to the first router. Set by the caller before the forward. The MoE blocks refuse a length that does not match the rows.</summary>
    public int[]? MoeRowRouters
    {
        get => _layers.Length > 0 ? _layers[0].MoeRowRouters : null;
        set { foreach (Layer layer in _layers) layer.MoeRowRouters = value; }
    }

    /// <summary>The MoE block of a layer (test access to its routing), or null for a dense layer.</summary>
    internal MoeFeedForward? MoeBlockOf(int layer) => _layers[layer].MoeBlock;

    /// <inheritdoc/>
    public int ExpertIntermediateSize => _cfg.Moe?.MoeIntermediateSize ?? 0;

    /// <summary>Every routed expert projection of every MoE layer.</summary>
    public IEnumerable<Tensor> EnumerateExpertWeights()
    {
        foreach (Layer l in _layers)
            foreach (IReadOnlyList<Tensor> group in l.EnumerateExpertGroups())
                foreach (Tensor t in group) yield return t;
    }

    /// <summary>Routes every MoE layer's experts through <paramref name="offload"/> (see <see cref="MoeFeedForward.AttachOffload"/>).
    /// Returns each MoE layer with its expert count, for seeding the cache.</summary>
    public IReadOnlyList<(int Layer, int ExpertCount)> AttachExpertOffload(MoeExpertOffload offload)
    {
        ArgumentNullException.ThrowIfNull(offload);
        List<(int, int)> layers = [];
        for (int i = 0; i < _layers.Length; i++)
        {
            if (_layers[i].Moe is not MoeFeedForward moe) continue;
            moe.AttachOffload(offload, i);
            layers.Add((i, _cfg.Moe!.NumExperts));
        }
        return layers;
    }

    /// <summary><see cref="EnumerateStageWeights"/> arranged for <see cref="IBackend.PreloadWeightGroups"/>: the stage's MoE
    /// layers' experts as one group per projection, every other weight of the stage as a group of one, without the redundant
    /// split originals.</summary>
    public IEnumerable<IReadOnlyList<Tensor>> EnumerateStageWeightGroups(int startLayer, int endLayer, bool isFirstStage, bool isLastStage)
    {
        HashSet<Tensor> grouped = new(ReferenceEqualityComparer.Instance);
        for (int i = startLayer; i < endLayer; i++)
        {
            foreach (IReadOnlyList<Tensor> group in _layers[i].EnumerateExpertGroups())
            {
                foreach (Tensor t in group) grouped.Add(t);
                yield return group;
            }
        }
        foreach (Tensor t in EnumerateStageWeights(startLayer, endLayer, isFirstStage, isLastStage, includeRedundantSplits: false))
        {
            if (!grouped.Contains(t)) yield return [t];
        }
    }

    /// <summary>The weight subset one pipeline stage needs resident on ITS backend: the layer range's tensors, plus (first stage) the embedding norm and (last stage) the tied/untied head, final norm, and PLE projection. The union over a full contiguous stage tiling equals <see cref="EnumerateWeights"/> exactly — unit-asserted, since a dropped tensor here silently becomes a per-op PCIe re-upload.</summary>
    public IEnumerable<Tensor> EnumerateStageWeights(int startLayer, int endLayer, bool isFirstStage, bool isLastStage,
        bool includeRedundantSplits = true)
    {
        ThrowIfDisposed();
        if (startLayer < 0 || endLayer > _layers.Length || startLayer >= endLayer)
            throw new ArgumentException($"Invalid stage range [{startLayer}, {endLayer}) for a stack of {_layers.Length}.");
        if (isLastStage && _cfg.TieWordEmbeddings)
        {
            if (_lmHeadQuant is not null) yield return _lmHeadQuant;
            else if (_embed is not null) yield return _embed;
        }
        if (isFirstStage && _embedNorm is not null) { yield return _embedNorm; yield return _embedNormBias!; }
        if (isLastStage)
        {
            if (_finalNorm is not null) yield return _finalNorm;
            if (_finalNormBias is not null) yield return _finalNormBias;
            if (_perLayerModelProj is not null) { yield return _perLayerModelProj; yield return _perLayerProjNorm!; }
            if (_lmHead is not null) yield return _lmHead;
        }
        for (int i = startLayer; i < endLayer; i++)
            foreach (Tensor t in _layers[i].EnumerateWeights(includeRedundantSplits)) yield return t;
    }

    /// <summary>Runs the full stack across a layer-split placement: one <see cref="ForwardEmbeds"/> call per stage on that stage's backend, final norm and cache advance only on the last, and a HOST-staged hidden handoff between stages. Not supported for Gemma-4 PLE (per-layer inputs are computed against the full stack).</summary>
    /// <remarks>The host-staged handoff (the read fires the producing backend's lazy D2H; the next stage re-uploads — ~T×hidden F32 per boundary, 16-32 KB at decode) works on any hardware; a direct <c>CopyFromPeer</c> boundary is a measured follow-up. <paramref name="crossStates"/> (mllama gated cross-attention) is produced once by the caller — presumed resident/computed on stage 0's backend — and peer-copied fresh onto every OTHER stage that owns a cross-attention layer via <see cref="IBackend.CopyFromPeer"/> (mirrors <c>QwenImageTransformer.ForwardSharded</c>'s <c>temb</c> handoff, copied fresh from the master at each boundary since it never changes within one call). Paid on every call that reaches a cross-attention-owning stage — a persistent per-stage cache is a measured follow-up.
    /// <para><paramref name="rope"/> and <paramref name="layerAddends"/> (Qwen3-VL's M-RoPE tables and deepstack) are host tensors each stage reads as
    /// <see cref="ForwardEmbeds"/> does; an addend applies on the stage that runs its layer.</para></remarks>
    public Tensor ForwardEmbedsStaged(LlmPlacement placement, Tensor embeds, int t, int posStart, IKvCache cache,
        ReadOnlySpan<int> tokenIds = default, Tensor? crossStates = null, int crossLen = 0, CancellationToken cancel = default, Action<int, Tensor>? layerTap = null,
        MultimodalRope? rope = null, IReadOnlyList<Tensor?>? layerAddends = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(placement);
        if (placement.LayerCount != _layers.Length)
            throw new ArgumentException($"Placement covers {placement.LayerCount} layers; model has {_layers.Length}.");
        if (placement.IsSingle)
            return ForwardEmbeds(placement.Stages[0].Backend, embeds, t, posStart, cache,
                crossStates: crossStates, crossLen: crossLen, tokenIds: tokenIds, cancel: cancel, layerTap: layerTap, rope: rope,
                layerAddends: layerAddends);
        if (_cfg.PerLayerEmbeddingDim > 0)
            throw new NotSupportedException("Layer-split placement does not support Gemma-4 per-layer embeddings yet.");

        IBackend crossStatesHome = placement.Stages[0].Backend;
        Tensor hidden = embeds;
        bool owns = false;
        for (int s = 0; s < placement.Stages.Count; s++)
        {
            LlmStage stage = placement.Stages[s];
            bool last = s == placement.Stages.Count - 1;

            Tensor? stageCross = null;
            bool ownsStageCross = false;
            if (crossStates is not null && StageHasCrossAttn(stage))
            {
                if (ReferenceEquals(stage.Backend, crossStatesHome))
                {
                    stageCross = crossStates;
                }
                else
                {
                    stageCross = new Tensor(crossStates.Shape, crossStates.DType);
                    stage.Backend.CopyFromPeer(stageCross, crossStates, crossStatesHome);
                    ownsStageCross = true;
                }
            }

            Tensor next;
            try
            {
                next = ForwardEmbeds(stage.Backend, hidden, t, posStart, cache,
                    applyFinalNorm: last, startLayer: stage.StartLayer, endLayer: stage.EndLayer,
                    crossStates: stageCross, crossLen: crossLen, tokenIds: tokenIds, advanceCache: last, cancel: cancel, layerTap: layerTap,
                    rope: rope, layerAddends: layerAddends);
            }
            catch
            {
                // A stage stopped by cancellation (or failing) never hands its input back; release the previous one.
                if (owns) hidden.Dispose();
                throw;
            }
            finally
            {
                if (ownsStageCross) stageCross!.Dispose();
            }
            if (!last)
            {
                // LOAD-BEARING host materialization: this read IS the stage boundary — it syncs the hidden state
                // off the producing stage's device so the next stage's backend uploads from the host copy.
                _ = next.DataPointer;
            }
            if (owns) hidden.Dispose();
            hidden = next;
            owns = true;
        }
        return hidden;
    }

    /// <summary>True when any layer in <paramref name="stage"/>'s range is a gated cross-attention layer (mllama) — determines whether <see cref="ForwardEmbedsStaged"/> needs to peer-copy the vision features onto that stage's backend.</summary>
    private bool StageHasCrossAttn(LlmStage stage)
    {
        for (int i = stage.StartLayer; i < stage.EndLayer; i++)
        {
            if (_cfg.IsCrossAttnLayer(i)) return true;
        }
        return false;
    }

    /// <summary>Token-IDs-in convenience over <see cref="ForwardEmbedsStaged"/>, mirroring <see cref="Forward"/>.</summary>
    public Tensor ForwardStaged(LlmPlacement placement, ReadOnlySpan<int> tokenIds, int posStart, IKvCache cache,
        CancellationToken cancel = default, Action<int, Tensor>? layerTap = null)
    {
        ThrowIfDisposed();
        int t = tokenIds.Length;
        Tensor embeds = new(new TensorShape(1, t, _cfg.HiddenSize), DType.F32);
        try
        {
            EmbedLookup(embeds, tokenIds);
            return ForwardEmbedsStaged(placement, embeds, t, posStart, cache, tokenIds: tokenIds, cancel: cancel, layerTap: layerTap);
        }
        finally
        {
            embeds.Dispose();
        }
    }

    /// <summary>Token-IDs-in path: host embedding gather (one tiny H2D), then the resident transformer; returns the final <c>[1, T, hidden]</c> hidden state (post final RMSNorm). <paramref name="cancel"/> is checked between layers as <see cref="ForwardEmbeds"/> describes.</summary>
    public Tensor Forward(IBackend backend, ReadOnlySpan<int> tokenIds, int posStart, IKvCache cache,
        CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        int t = tokenIds.Length;
        Tensor embeds = new(new TensorShape(1, t, _cfg.HiddenSize), DType.F32);
        try
        {
            EmbedLookup(embeds, tokenIds);
            return ForwardEmbeds(backend, embeds, t, posStart, cache, tokenIds: tokenIds, cancel: cancel);
        }
        finally
        {
            embeds.Dispose();
        }
    }

    /// <summary>Runs the whole stack <see cref="TransformerConfig.LoopCount"/> times over <paramref name="embeds"/> with the same weights and returns the final <c>[1, T, hidden]</c> hidden state:
    /// visit <c>k</c> reads and writes the key/value slots <c>[k × NumLayers, (k + 1) × NumLayers)</c> of <paramref name="cache"/>, the final norm runs after every visit (after the last only with
    /// <see cref="TransformerConfig.SkipLoopFinalNorm"/>) and feeds the next, and the cache advances once.</summary>
    /// <remarks>The cache must hold <see cref="TransformerConfig.NumLayers"/> × <see cref="TransformerConfig.LoopCount"/> layers. Positions are the same on every visit. Standard attention only.</remarks>
    public Tensor ForwardLooped(IBackend backend, Tensor embeds, int t, int posStart, IKvCache cache, CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        int loops = _cfg.LoopCount;
        if (loops < 2) throw new InvalidOperationException("ForwardLooped needs TransformerConfig.LoopCount above 1; run a single-visit stack through ForwardEmbeds.");
        if (_cfg.Mla is not null || _cfg.Indexer is not null || _cfg.Bidirectional || _cfg.PerLayerEmbeddingDim > 0 || _cfg.CrossAttnLayers.Count > 0
            || _cfg.AbsolutePositionEmbeddings || _cfg.EmbeddingLayerNorm)
            throw new NotSupportedException("A looped stack runs standard causal attention over plain token embeddings only (no absolute position embeddings, no embedding norm).");
        int layers = _layers.Length;
        if (cache.NumLayers < layers * loops)
            throw new ArgumentException($"A {loops}-visit stack of {layers} layers needs a cache of {layers * loops} layers; it has {cache.NumLayers}.", nameof(cache));
        Tensor current = embeds;
        bool ownsCurrent = false;
        try
        {
            for (int k = 0; k < loops; k++)
            {
                bool norm = !_cfg.SkipLoopFinalNorm || k == loops - 1;
                using LayerWindowKvCache visit = new(cache, k * layers, layers);
                Tensor next = ForwardEmbedsVisit(backend, current, t, posStart, visit, norm, 0, null, null, 0, default, advanceCache: false, cancel, null, null, null, null);
                if (ownsCurrent) current.Dispose();
                current = next;
                ownsCurrent = true;
            }
            cache.AdvanceLength(t);
            return current;
        }
        catch
        {
            if (ownsCurrent) current.Dispose();
            throw;
        }
    }

    /// <summary>Embedding-in path: runs decoder layers <c>[startLayer, endLayer)</c> (default the full stack) and returns the <c>[1, T, hidden]</c> hidden state, final-normed when <paramref name="applyFinalNorm"/> is true.</summary>
    /// <remarks>The cache advances once per call (after the layers run) UNLESS <paramref name="advanceCache"/> is false: a staged (layer-split) driver calls this once per stage over ONE shared cache, and only the final stage may advance, or the write cursor moves stages× per token. <paramref name="tokenIds"/> is required when <see cref="TransformerConfig.PerLayerEmbeddingDim"/> is set (Gemma-4), whose per-layer embedding mixing needs the actual token ids, not just their embedding — every other architecture ignores it.
    /// <para><paramref name="layerTap"/>, when set, is invoked as <c>(layerIndex, hidden)</c> with every executed layer's RAW output (before the final norm, so it matches HF <c>output_hidden_states[i + 1]</c> for layers before the last); the last layer's tap is also raw, and the final-normed value is the returned tensor. The tensor is borrowed: it is disposed when the next layer finishes, so the tap must consume or copy it before returning and must not retain it. A null tap leaves the forward unchanged.</para>
    /// <para><paramref name="cancel"/> is checked before the call starts and before every layer, so a long prefill stops at the next layer boundary with <see cref="OperationCanceledException"/>. While the token can be cancelled, the host also stays at most <see cref="RunAheadLayers"/> layers ahead of the device (<see cref="DeviceRunAhead"/>): an asynchronous backend would otherwise have queued the whole forward before a late cancel lands, leaving it all to run. The math and kernel shapes are those of an uncancelled call. A stopped call commits nothing: the cache length is not advanced, and the K/V rows the finished layers wrote past it are never read (attention takes the valid length explicitly) and are overwritten by the next call.</para>
    /// <para><paramref name="layerAddends"/>, when set, adds entry <c>i</c> (<c>[1, T, hidden]</c> F32, or null for none) to layer <c>i</c>'s output before
    /// the next layer and before <paramref name="layerTap"/> sees it: Qwen3-VL's deepstack, which adds visual features to the visual rows of the first
    /// layers. Entries past the executed range are ignored; the tensors are borrowed.</para></remarks>
    public Tensor ForwardEmbeds(IBackend backend, Tensor embeds, int t, int posStart, IKvCache cache,
        bool applyFinalNorm = true, int startLayer = 0, int? endLayer = null, Tensor? crossStates = null,
        int crossLen = 0, ReadOnlySpan<int> tokenIds = default, bool advanceCache = true, CancellationToken cancel = default,
        Action<int, Tensor>? layerTap = null, MultimodalRope? rope = null, Multimodal.CrossKvCache? crossKv = null,
        IReadOnlyList<Tensor?>? layerAddends = null)
    {
        RefuseLoopedStack("Forward");
        return ForwardEmbedsVisit(backend, embeds, t, posStart, cache, applyFinalNorm, startLayer, endLayer, crossStates, crossLen, tokenIds, advanceCache, cancel,
            layerTap, rope, crossKv, layerAddends);
    }

    /// <summary>The body of <see cref="ForwardEmbeds"/>: one visit of layers <c>[startLayer, endLayer)</c>. <see cref="ForwardLooped"/> calls it once per loop; every public entry point goes through <see cref="ForwardEmbeds"/>, which refuses a looped stack.</summary>
    private Tensor ForwardEmbedsVisit(IBackend backend, Tensor embeds, int t, int posStart, IKvCache cache,
        bool applyFinalNorm, int startLayer, int? endLayer, Tensor? crossStates,
        int crossLen, ReadOnlySpan<int> tokenIds, bool advanceCache, CancellationToken cancel,
        Action<int, Tensor>? layerTap, MultimodalRope? rope, Multimodal.CrossKvCache? crossKv,
        IReadOnlyList<Tensor?>? layerAddends)
    {
        ThrowIfDisposed();
        if (_cfg.Bidirectional)
        {
            if (_cfg.Mla is not null || _cfg.Indexer is not null)
                throw new NotSupportedException("Bidirectional attention is built for standard attention only; MLA and sparse-indexer attention are causal.");
            if (posStart != 0 || cache.CurrentLength != 0 || !advanceCache)
                throw new NotSupportedException("Bidirectional attention runs one prefill from an empty cache at position 0; a continued or chunked call is not defined.");
        }
        int last = endLayer ?? _layers.Length;
        if (startLayer < 0 || last > _layers.Length || startLayer > last)
            throw new ArgumentException($"Invalid layer range [{startLayer}, {last}) for a stack of {_layers.Length}.");
        if (layerAddends is not null)
        {
            foreach (Tensor? addend in layerAddends)
            {
                if (addend is not null && (addend.DType != DType.F32 || addend.ElementCount != (long)t * _cfg.HiddenSize))
                    throw new ArgumentException($"A layer addend must be F32 [1, {t}, {_cfg.HiddenSize}], got {addend.Shape} {addend.DType}.", nameof(layerAddends));
            }
        }
        cancel.ThrowIfCancellationRequested();

        // Absolute position embeddings (GPT-2/StarCoder): add posEmbed[posStart+s] to each token embedding,
        // host-side (the embeds buffer is host F32 on the token path). These models use no RoPE.
        // startLayer gate: on a staged (layer-split) run only the FIRST stage sees token embeddings — for
        // stages > 0 `embeds` is the previous stage's hidden state, and re-adding position rows there would
        // silently corrupt the output once per extra stage (EnumerateStageWeights already tiles _posEmbed
        // and _embedNorm to the first stage only; this makes the forward match that contract).
        if (_posEmbed is not null && startLayer == 0)
        {
            int h = _cfg.HiddenSize;
            float* ep = (float*)embeds.DataPointer;
            float* pp = (float*)_posEmbed.DataPointer;
            for (int s = 0; s < t; s++)
            {
                long src = (long)(posStart + s) * h;
                long dst = (long)s * h;
                for (int j = 0; j < h; j++) ep[dst + j] += pp[src + j];
            }
        }

        int d = _cfg.HeadDim;
        // MLA ropes only its decoupled rope-part, so the cos/sin table is sized to that (full rotary over it).
        int ropeTableDim = _cfg.Mla is not null ? _cfg.Mla.QkRopeHeadDim : d;

        // Global RoPE table (all layers when single-base; the full-attention layers under Gemma-3 dual-RoPE).
        // A caller-supplied MultimodalRope (MOSS-VL) replaces the position ramp: its tables are copied resident and owned here.
        Tensor cos, sin;
        MultimodalRope? resident = null;
        bool ownsResidentVision = false;
        if (rope is null)
        {
            cos = new(new TensorShape(1, t, ropeTableDim), DType.F32);
            sin = new(new TensorShape(1, t, ropeTableDim), DType.F32);
            BuildRope(cos, sin, t, posStart, ropeTableDim, _cfg.RotaryDim, _cfg.RopeTheta, _cfg.RopeScaling);
            (cos, sin) = MakeRopeTableResident(backend, cos, sin);
        }
        else
        {
            if (_cfg.Mla is not null) throw new NotSupportedException("MultimodalRope is not supported with MLA.");
            // The vision tables are read only when a cross layer projects new vision keys, i.e. when this call brings vision tokens.
            // A call over vision already in the cache (a decode step) has none to copy.
            bool visionRead = crossStates is not null && rope.VisionCos is not null;
            // Each copy is released if a later one fails; once the record exists the finally below owns them.
            Tensor? textCos = null, textSin = null, visionCos = null, visionSin = null, rowMask = null;
            List<CrossImageGroup>? groups = null;
            try
            {
                textCos = MakeResident(backend, rope.TextCos);
                textSin = MakeResident(backend, rope.TextSin);
                if (visionRead)
                {
                    visionCos = MakeResident(backend, rope.VisionCos!);
                    visionSin = MakeResident(backend, rope.VisionSin!);
                }
                rowMask = rope.RowMask is null ? null : MakeResident(backend, rope.RowMask);
                if (rope.ImageGroups is not null)
                {
                    groups = [];
                    foreach (CrossImageGroup group in rope.ImageGroups)
                        groups.Add(group.Select is null ? group : group with { Select = MakeResident(backend, group.Select) });
                }
                resident = new MultimodalRope(textCos, textSin, visionCos ?? rope.VisionCos, visionSin ?? rope.VisionSin, rowMask, groups);
                ownsResidentVision = visionRead;
            }
            catch
            {
                textCos?.Dispose();
                textSin?.Dispose();
                visionCos?.Dispose();
                visionSin?.Dispose();
                rowMask?.Dispose();
                if (groups is not null)
                    foreach (CrossImageGroup group in groups) group.Select?.Dispose();
                throw;
            }
            cos = resident.TextCos;
            sin = resident.TextSin;
        }
        // Gemma-3 dual-RoPE: local (sliding-window) layers use a smaller base frequency. Gemma-4 additionally
        // narrows the local head dimension itself (HeadDimSwa) — not just the RoPE base. Built once, reused.
        Tensor? cosLocal = null, sinLocal = null;
        if (_cfg.RopeLocalTheta > 0)
        {
            int dLocal = _cfg.HeadDimSwa > 0 ? _cfg.HeadDimSwa : d;
            int rotaryLocal = _cfg.HeadDimSwa > 0 ? _cfg.RotaryDimSwa : _cfg.RotaryDim;
            cosLocal = new(new TensorShape(1, t, dLocal), DType.F32);
            sinLocal = new(new TensorShape(1, t, dLocal), DType.F32);
            BuildRope(cosLocal, sinLocal, t, posStart, dLocal, rotaryLocal, _cfg.RopeLocalTheta, _cfg.RopeScaling);
            (cosLocal, sinLocal) = MakeRopeTableResident(backend, cosLocal, sinLocal);
        }

        // BLOOM applies a LayerNorm to the token embeddings before the first block (same startLayer gate as
        // _posEmbed above — first stage only).
        Tensor work = embeds;
        bool ownsWork = false;
        if (_embedNorm is not null && startLayer == 0)
        {
            work = new(embeds.Shape, DType.F32);
            backend.LayerNorm(work, embeds, _embedNorm, _embedNormBias!, _cfg.RmsNormEps);
            ownsWork = true;
        }
        // Layer 0 reads this tensor twice (norm input, then residual add) before either op binds it as a
        // cached activation — same uncached-input bug as the RoPE tables above, smaller blast radius (one
        // tensor, twice, vs. 36 layers × ~4), but it is the exact RmsNorm → GpuTransferHelper.UploadTo frame
        // that read a retired StreamHandle. `ownsWork` becomes unconditionally true here: we now own this
        // buffer regardless of whether `work` was the caller's `embeds` or BLOOM's fresh LayerNorm output, and
        // the caller's own `embeds` is never disposed (MakeResident never touches `source`'s disposal).
        Tensor residentWork = MakeResident(backend, work);
        if (ownsWork) work.Dispose();
        work = residentWork;
        ownsWork = true;

        // Gemma-4 per-layer embeddings: computed once per call (needs the real token ids, not just their
        // embedding), then each layer consumes (disposes) its own slice inside Layer.Forward.
        Tensor[]? perLayerInputs = null;
        if (_cfg.PerLayerEmbeddingDim > 0)
        {
            if (tokenIds.Length != t)
                throw new NotSupportedException("Gemma-4 per-layer embeddings require token ids; raw-embedding input (e.g. multimodal) is not yet supported.");
            perLayerInputs = ComputePerLayerInputs(backend, embeds, tokenIds, t);
        }

        DeviceRunAhead runAhead = new(backend, stackalloc nint[RunAheadLayers], cancel.CanBeCanceled);
        try
        {
            Tensor hidden = work;
            bool ownsHidden = ownsWork;
            for (int i = startLayer; i < last; i++)
            {
                if (cancel.IsCancellationRequested)
                {
                    StopBetweenLayers(cancel, hidden, ownsHidden, perLayerInputs, i);
                }
                runAhead.BeforeStep();
                if (cancel.IsCancellationRequested)
                {
                    StopBetweenLayers(cancel, hidden, ownsHidden, perLayerInputs, i);
                }
                bool global = _cfg.IsGlobalLayer(i);
                Tensor lc = global ? cos : cosLocal ?? cos;
                Tensor ls = global ? sin : sinLocal ?? sin;
                Tensor next;
                if (_cfg.IsCrossAttnLayer(i))
                {
                    // mllama: cross-attend the vision features. With no image present the layer is skipped (HF masks
                    // it out), so the hidden state passes through unchanged. A MOSS-VL session's cache holds the vision seen so far,
                    // so a call that brings none (a decode step) still cross-attends it.
                    next = crossStates is not null || crossKv is { Length: > 0 }
                        ? _layers[i].CrossForward(backend, hidden, t, crossStates, crossLen, resident, crossKv, i)
                        : CopyHidden(backend, hidden);
                }
                else
                {
                    next = _cfg.Mla is not null
                        ? _layers[i].MlaForward(backend, hidden, t, posStart, cache, i, cos, sin)
                        : _layers[i].Forward(backend, hidden, t, posStart, cache, i, lc, ls, perLayerInputs?[i]);
                }
                runAhead.AfterStep();
                if (ownsHidden) hidden.Dispose();
                hidden = next;
                ownsHidden = true;
                if (layerAddends is not null && i < layerAddends.Count && layerAddends[i] is Tensor addend)
                {
                    Tensor summed = new(hidden.Shape, DType.F32);
                    backend.Add(summed, hidden, addend.Shape == hidden.Shape ? addend : addend.Reshape(hidden.Shape));
                    hidden.Dispose();
                    hidden = summed;
                }
                layerTap?.Invoke(i, hidden);
            }
            if (advanceCache)
            {
                cache.AdvanceLength(t);
                // The new vision rows every cross layer appended become part of the cache only now that the whole call has run.
                if (crossKv is not null && crossStates is not null) crossKv.Commit(crossLen);
            }

            if (applyFinalNorm)
            {
                Tensor normed = new(new TensorShape(1, t, _cfg.HiddenSize), DType.F32);
                Normalize(backend, normed, hidden, _finalNorm!, _finalNormBias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
                if (ownsHidden) hidden.Dispose();
                return normed;
            }
            if (!ownsHidden)
            {
                // Unreachable since the residency fix above: `ownsHidden` starts at `ownsWork`, which is now
                // unconditionally true before this `try` even begins (see the MakeResident call above), and the
                // loop only ever sets it to true too. Left as a defensive fallback rather than deleted — reviewed
                // and confirmed dead for both the populated-range and empty-range (startLayer == last) cases, not
                // relied on by either.
                Tensor copy = new(embeds.Shape, DType.F32);
                backend.CopyTo(copy, embeds);
                return copy;
            }
            return hidden;
        }
        finally
        {
            runAhead.Dispose();
            if (resident is null)
            {
                cos.Dispose();
                sin.Dispose();
            }
            else
            {
                resident.TextCos.Dispose();
                resident.TextSin.Dispose();
                if (ownsResidentVision)
                {
                    resident.VisionCos?.Dispose();
                    resident.VisionSin?.Dispose();
                }
                resident.RowMask?.Dispose();
                if (resident.ImageGroups is not null)
                    foreach (CrossImageGroup group in resident.ImageGroups) group.Select?.Dispose();
            }
            cosLocal?.Dispose();
            sinLocal?.Dispose();
        }
    }

    /// <summary>Ends a forward stopped by <paramref name="cancel"/> before layer <paramref name="layer"/>: releases the
    /// running hidden state when this call owns it and the per-layer inputs the remaining layers would have consumed,
    /// then throws. Never returns.</summary>
    [DoesNotReturn]
    private static void StopBetweenLayers(CancellationToken cancel, Tensor hidden, bool ownsHidden, Tensor[]? perLayerInputs,
        int layer)
    {
        if (ownsHidden) hidden.Dispose();
        if (perLayerInputs is not null)
        {
            for (int i = layer; i < perLayerInputs.Length; i++) perLayerInputs[i].Dispose();
        }
        throw new OperationCanceledException(cancel);
    }

    /// <summary>Gemma-4 per-layer embeddings (PLE): for each layer, mixes a small extra embedding derived two ways — a direct per-token gather from <see cref="_perLayerTokEmbd"/>, and a projection of the main hidden state through <see cref="_perLayerModelProj"/> — averaged via a fixed 1/√2 scale after each is independently normalized/scaled. Returns one <c>[1, T, PerLayerEmbeddingDim]</c> tensor per layer, each consumed (disposed) by its layer's <see cref="Layer.Forward"/>. Ported from llama.cpp's <c>build_inp_per_layer</c>/<c>project_per_layer_inputs</c>.</summary>
    private unsafe Tensor[] ComputePerLayerInputs(IBackend backend, Tensor embeds, ReadOnlySpan<int> tokenIds, int t)
    {
        int ple = _cfg.PerLayerEmbeddingDim;
        int layers = _layers.Length;
        int h = _cfg.HiddenSize;

        // Direct per-token gather from the per-layer token table (row width ple*layers per vocab id, laid out as
        // `layers` consecutive ple-sized chunks — same flat row-major layout as the main embed table), scaled by
        // sqrt(ple) (llama.cpp's tok_embd_scale).
        Tensor tokDirect = new(new TensorShape(1, t, ple * layers), DType.F32);
        float* td = (float*)tokDirect.DataPointer;
        float* te = (float*)_perLayerTokEmbd!.DataPointer;
        int width = ple * layers;
        float tokScale = MathF.Sqrt(ple);
        for (int s = 0; s < t; s++)
        {
            int id = tokenIds[s];
            float* row = te + (long)id * width;
            float* outRow = td + (long)s * width;
            for (int j = 0; j < width; j++) outRow[j] = row[j] * tokScale;
        }

        // Projected path: per_layer_model_proj(embeds) / sqrt(hidden) — one [1,T,ple] chunk per layer, packed
        // layer-major in the last dim (chunk `il` occupies [il*ple, (il+1)*ple)).
        Tensor projFlat = new(new TensorShape(1, t, ple * layers), DType.F32);
        Project(backend, projFlat, embeds, _perLayerModelProj!, null, _cfg.LowVramQuant);
        backend.Scale(projFlat, projFlat, 1f / MathF.Sqrt(h));

        Tensor[] result = new Tensor[layers];
        float invSqrt2 = 1f / MathF.Sqrt(2f);
        TensorShape chunkShape = new(1, t, ple);
        for (int il = 0; il < layers; il++)
        {
            Tensor projChunk = new(chunkShape, DType.F32);
            backend.SliceLastDim(projChunk, projFlat, il * ple);
            Tensor projNormed = new(chunkShape, DType.F32);
            backend.RmsNorm(projNormed, projChunk, _perLayerProjNorm!, _cfg.RmsNormEps);
            projChunk.Dispose();

            Tensor tokChunk = new(chunkShape, DType.F32);
            backend.SliceLastDim(tokChunk, tokDirect, il * ple);

            Tensor summed = new(chunkShape, DType.F32);
            backend.Add(summed, projNormed, tokChunk);
            projNormed.Dispose(); tokChunk.Dispose();
            backend.Scale(summed, summed, invSqrt2);
            result[il] = summed;
        }
        projFlat.Dispose();
        tokDirect.Dispose();
        return result;
    }

    /// <summary>True when this architecture is simple enough for CUDA-graph decode capture: the pre-norm GQA/RoPE decoder shape (Llama/Qwen/Mistral family), including the Gemma-2/3 trio of sliding-window attention, attention-logit soft-cap, and dual local/global RoPE. A backend without <see cref="IBackend.LlmGraphDecodeWindowSoftcap"/> (Vulkan) refuses the window and soft-cap, so Gemma-2/3 are false there.</summary>
    /// <remarks>Excludes anything <see cref="Layer.ForwardGraphStep"/> doesn't implement: MLA, MoE, cross-attention, attention sink, ALiBi, parallel residual, absolute-position embeddings, post-norm placement (OLMo-2), BLOOM's embedding LayerNorm, Gemma-4's per-layer SWA head dim. Non-1.0 embedding scale (Gemma/Granite/MiniCPM) is NOT excluded — <see cref="EnsureEmbedResidentForGraphDecode"/> pre-applies it once to a dedicated GPU copy of an F32 embed table; a quantized table is scaled by its gather kernel on device.</remarks>
    public bool SupportsGraphDecode(IBackend backend)
    {
        bool ok = SupportsGraphDecodeCore(backend);
        if (!ok && EngineKnobs.GraphGateLog.Value)
            HartsyInference.Core.Logging.Logs.Info(
                $"[GraphGate] backend={backend.LlmGraphDecodeSupported} mla={_cfg.Mla is null} moe={MoeGraphReady(backend)} " +
                $"cross={_cfg.CrossAttnLayers.Count == 0} sink={!_cfg.AttnSink} alibi={_cfg.AlibiMaxBias <= 0f} " +
                $"parRes={!_cfg.ParallelResidual} absPos={!_cfg.AbsolutePositionEmbeddings} " +
                $"noRopeGlobal={!_cfg.NoRopeOnGlobalLayers} preNorm={_cfg.NormPlacement == NormPlacement.PreNorm} " +
                $"embedLn={!_cfg.EmbeddingLayerNorm} kvShared={_cfg.KvSharedFromLayer == 0} " +
                $"ple={_cfg.PerLayerEmbeddingDim == 0 || _perLayerTokEmbdRaw?.DType == DType.Q5_K} " +
                $"windowSoftcap={!_usesWindowOrSoftcap || backend.LlmGraphDecodeWindowSoftcap} " +
                $"(pleDim={_cfg.PerLayerEmbeddingDim} pleRaw={_perLayerTokEmbdRaw?.DType.ToString() ?? "null"})");
        return ok;
    }

    /// <summary>True when the model has no MoE layers, or every one runs its routed stage on the device (<see cref="MoeFeedForward.CanRunIndexed"/>), so a captured decode step never reads the host between the router and the combine. Gemma-4's parallel dense branch is not part of the graph step.</summary>
    private bool MoeGraphReady(IBackend backend)
    {
        if (_cfg.Moe is null) return true;
        if (_cfg.ParallelDenseMoeBranch) return false;
        foreach (Layer layer in _layers)
        {
            if (layer.Moe is MoeFeedForward moe && !moe.CanRunIndexed(backend)) return false;
        }
        return true;
    }

    private bool SupportsGraphDecodeCore(IBackend backend) =>
        GraphShapeSupported(backend) && (backend.LlmGraphDecodeWindowSoftcap || !_usesWindowOrSoftcap);

    /// <summary>Every graph-decode condition except the sliding window and soft-cap, which <see cref="SupportsGraphDecodeCore"/> checks against the backend.</summary>
    private bool GraphShapeSupported(IBackend backend) =>
        backend.LlmGraphDecodeSupported && _cfg.LoopCount == 1 && _cfg.Mla is null && _cfg.Indexer is null && MoeGraphReady(backend) && _cfg.CrossAttnLayers.Count == 0
        // Sliding-window, attention soft-cap, and dual local/global RoPE (the Gemma-2/3 trio) are CUDA graph-supported
        // as of 2026-07-22: the split-K decode-attention kernel handles window/softcap with a device position,
        // FlashAttentionDev plumbs them through as per-layer capture constants, and ForwardGraphDecodeStep
        // selects the local-theta rope table per layer. Vulkan's device-position attention takes neither the window
        // nor the soft-cap, so those two are gated per backend by LlmGraphDecodeWindowSoftcap. Gemma-4's per-layer
        // SWA head-dim (HeadDimSwa) is NOT supported — the graph rope tables are built at a single head dim.
        && !_cfg.AttnSink
        && _cfg.AlibiMaxBias <= 0f
        && !_cfg.ParallelResidual
        && !_cfg.AbsolutePositionEmbeddings
        && !_cfg.NoRopeOnGlobalLayers
        && _cfg.NormPlacement == NormPlacement.PreNorm
        && !_cfg.EmbeddingLayerNorm
        && !_cfg.UsesGatedResidualBlock
        // Gemma-4 (2026-07-23 bring-up): per-layer SWA head dim (dual-DIM rope tables), the weightless
        // V-norm, PLE (device-side Q5_K row gather by the device token id), and KV-SHARING (shared layers
        // run a q-only path against the donor layer's cache) are all graph-supported now.
        && (_cfg.PerLayerEmbeddingDim == 0 || _perLayerTokEmbdRaw?.DType == DType.Q5_K);

    /// <summary>The reason an explicit graph-decode request must be refused for this model on <paramref name="backend"/>, or null. Refused only when the sliding window or attention soft-cap is the one thing in the way: every other graph condition holds, so the graph would run here if the backend had that attention shape. Any other blocker keeps the silent eager fallback, and CUDA never refuses.</summary>
    /// <remarks>Names the architecture (GGUF <c>general.architecture</c>, e.g. <c>gemma2</c>) so the caller can see which model was refused; "this model" when the config was built in code.</remarks>
    public string? GraphDecodeRefusal(IBackend backend)
    {
        if (!_usesWindowOrSoftcap || backend.LlmGraphDecodeWindowSoftcap || !GraphShapeSupported(backend)) return null;
        string who = string.IsNullOrEmpty(_cfg.Architecture) ? "this model" : _cfg.Architecture;
        bool both = _usesLocalWindow && _cfg.AttnLogitSoftcap > 0f;
        string shape = both ? "sliding-window attention and attention logit soft-cap"
            : _usesLocalWindow ? "sliding-window attention" : "attention logit soft-cap";
        return $"{who}: {shape} {(both ? "are" : "is")} not supported by the Vulkan decode graph; decode eagerly or use CUDA";
    }

    /// <summary>Ensures the embedding table is GPU-resident and returns it for <see cref="ForwardGraphDecodeStep"/>'s on-device embed gather (untied models normally skip uploading <c>_embed</c> since <see cref="EmbedLookup"/>'s host gather doesn't need it there). When <see cref="TransformerConfig.EmbeddingScale"/> isn't 1.0 (Granite/MiniCPM), returns a separate, lazily-built, pre-scaled GPU copy instead, since the plain <c>_embed</c> table stays unscaled for <see cref="EmbedLookup"/>'s own per-call host scale. Call once before entering a graph-decode session.</summary>
    public Tensor EnsureEmbedResidentForGraphDecode(IBackend backend)
    {
        ThrowIfDisposed();
        // An untied quantized table is never uploaded: graph decode embeds from the host row (StagesGraphDecodeEmbedRows).
        if (StagesGraphDecodeEmbedRows(backend)) return _embed!;
        // Q8_0, Q5_0, Q4_K and Q6_K tables stay quantized on device and are gathered by the backend (no F32 copy).
        // Other dtypes, and backends without the quantized gather, take the F32 path below unchanged.
        if (_embedGatherQuant is { } quant && QuantEmbedGatherFits(backend, quant))
        {
            backend.PreloadWeights([quant]);
            return quant;
        }
        backend.PreloadWeights([_embed!]);
        if (_cfg.EmbeddingScale == 1f) return _embed!;
        if (_graphDecodeEmbedScaled is null)
        {
            _graphDecodeEmbedScaled = new Tensor(_embed!.Shape, DType.F32);
            backend.Scale(_graphDecodeEmbedScaled, _embed!, _cfg.EmbeddingScale);
        }
        return _graphDecodeEmbedScaled;
    }

    /// <summary>True when the backend can gather this quantized embed table on device: the backend accepts a table of
    /// this size (one storage-buffer descriptor), the table is block-aligned for its row width, and every row offset
    /// fits the device's uint32 byte addressing.</summary>
    private bool QuantEmbedGatherFits(IBackend backend, Tensor quant)
    {
        int block = quant.DType.BlockElementCount;
        int blockBytes = quant.DType.BlockByteSize;
        if (_cfg.HiddenSize % block != 0) return false;
        long rows = quant.ElementCount / _cfg.HiddenSize;
        long rowBytes = (long)(_cfg.HiddenSize / block) * blockBytes;
        return rows * rowBytes <= uint.MaxValue && backend.CanGatherQuantEmbed(Tensor.ComputeByteSize(quant.Shape, quant.DType));
    }

    /// <summary>Device bytes graph decode adds for its embed table, beyond the weights the decode preload already uploads:
    /// 0 for a tied quantized table (already one of the weights, gathered in place), the table's size for an untied
    /// quantized table (uploaded only for the gather), and the F32 copy's size otherwise.</summary>
    public long GraphDecodeEmbedExtraBytes(IBackend backend)
    {
        // A staged row lives in host-visible memory and is a few KB: nothing is added to the device.
        if (StagesGraphDecodeEmbedRows(backend)) return 0;
        if (_embedGatherQuant is { } quant && QuantEmbedGatherFits(backend, quant))
            return ReferenceEquals(quant, _lmHeadQuant) ? 0 : Tensor.ComputeByteSize(quant.Shape, quant.DType);
        return (long)EmbedRows * _cfg.HiddenSize * sizeof(float);
    }

    /// <summary>Rows of the token-embedding table, which can exceed the logit width (<see cref="TransformerConfig.VocabSize"/>).</summary>
    private int EmbedRows => (int)(_embed!.ElementCount / _cfg.HiddenSize);

    /// <summary>Uploads the QUANTIZED per-layer token embedding table for graph decode's device-side PLE gather (Q5_K: 1.6 GB for E2B vs 9.4 GB F32 — the F32 host copy stays host-only for the eager path).</summary>
    public void EnsurePleResidentForGraphDecode(IBackend backend)
    {
        ThrowIfDisposed();
        if (_perLayerTokEmbdRaw is not null) backend.PreloadWeights([_perLayerTokEmbdRaw, _perLayerModelProj!, _perLayerProjNorm!]);
    }

    /// <summary>Returns the graph-decode RoPE table, building (or rebuilding, if <paramref name="minCapacity"/> exceeds what's already built) it via <see cref="IBackend.BuildRopeTableDevice"/>, cached on this instance.</summary>
    /// <remarks>A rebuild disposes the orphaned old tensors instead of leaking them — safe because a rebuild only replaces THIS field; any graph that already captured the old tensors' address keeps them alive by reference regardless of what this field points to next, and a new capture can only happen while zero other graph-sessioned sequences are active (see <see cref="Generation.DynamicBatchScheduler"/>'s admission-time solo gate), so there is never a LIVE captured graph still depending on the table being replaced here.</remarks>
    public (Tensor cos, Tensor sin) EnsureRopeTableForGraphDecode(IBackend backend, int minCapacity)
    {
        ThrowIfDisposed();
        if (_graphDecodeCos is null || _graphDecodeCapacity < minCapacity)
        {
            Tensor? oldCos = _graphDecodeCos, oldSin = _graphDecodeSin;
            Tensor? oldCosL = _graphDecodeCosLocal, oldSinL = _graphDecodeSinLocal;
            (_graphDecodeCos, _graphDecodeSin) = backend.BuildRopeTableDevice(minCapacity, _cfg.HeadDim, _cfg.RotaryDim, _cfg.RopeTheta, _cfg.RopeScaling);
            if (_cfg.RopeLocalTheta > 0)
            {
                // Same dims/rotary span/scaling as the eager dual-RoPE build (Forward's cosLocal/sinLocal):
                // Gemma-4's local layers use a NARROWER head dim (HeadDimSwa) — their table must be built at
                // that width, not the global HeadDim (rows are [pos, headDim]-indexed by the rope kernels).
                int dLocal = _cfg.HeadDimSwa > 0 ? _cfg.HeadDimSwa : _cfg.HeadDim;
                int rotaryLocal = _cfg.HeadDimSwa > 0 ? _cfg.RotaryDimSwa : _cfg.RotaryDim;
                (_graphDecodeCosLocal, _graphDecodeSinLocal) =
                    backend.BuildRopeTableDevice(minCapacity, dLocal, rotaryLocal, _cfg.RopeLocalTheta, _cfg.RopeScaling);
            }
            _graphDecodeCapacity = minCapacity;
            oldCos?.Dispose();
            oldSin?.Dispose();
            oldCosL?.Dispose();
            oldSinL?.Dispose();
        }
        return (_graphDecodeCos!, _graphDecodeSin!);
    }

    /// <summary>One full decode step (embed → every layer → final norm → logits → [repetition penalty] → greedy argmax) using the device-indexed graph-decode ops throughout, so the entire step is capturable into one CUDA graph and replayed with a single launch.</summary>
    /// <remarks><paramref name="deviceTokenId"/> is read at the start (this step's input token) and written at the end (the sampled next token) — the SAME buffer, so replaying the captured graph repeatedly chains greedy decode entirely on-device. When <paramref name="repetitionPenalty"/> != 1.0 (and <paramref name="history"/>/<paramref name="historyCount"/> are non-zero device buffers), the current input token is appended to the on-device history and repetition penalty is applied to the logits before argmax — replicating <c>RepetitionPenaltyStep</c>, the only sampler stage that can change greedy's picked token. Caller guarantees <see cref="SupportsGraphDecode"/> and that <paramref name="devicePos"/>/<paramref name="deviceTokenId"/> were refreshed (outside any capture region) for this step.</remarks>
    public void ForwardGraphDecodeStep(IBackend backend, Tensor embedTable, IKvCache cache,
        Tensor cosTable, Tensor sinTable, ulong devicePos, ulong deviceTokenId,
        ulong history = 0, ulong historyCount = 0, float repetitionPenalty = 1.0f,
        HartsyInference.LLM.Generation.DeviceSamplerConfig? sampler = null, ulong rngState = 0, ulong embedRow = 0)
    {
        ThrowIfDisposed();
        RefuseBidirectional("Graph decode");
        RefuseLoopedStack("Graph decode");
        bool applyRepPenalty = repetitionPenalty != 1.0f && history != 0 && historyCount != 0;
        if (applyRepPenalty) backend.AppendTokenHistoryStep(history, historyCount, deviceTokenId);

        Tensor embeds = new(new TensorShape(1, 1, _cfg.HiddenSize), DType.F32);
        // An untied quantized table is never on the device: the step copies the row the host staged for the token it embeds.
        if (StagesGraphDecodeEmbedRows(backend))
        {
            if (embedRow == 0) throw new InvalidOperationException("An untied quantized embed table needs its staged embedding row to graph-decode.");
            backend.EmbedStagedRowDecodeStep(embeds, embedRow);
        }
        // A quantized table (EnsureEmbedResidentForGraphDecode's gated path) is dequantized and scaled on device here;
        // an F32 table was already pre-scaled, so it takes the plain gather.
        else if (embedTable.DType.IsQuantized)
            backend.EmbedGatherQuantDecodeStep(embeds, embedTable, _cfg.EmbeddingScale, deviceTokenId);
        else
            backend.EmbedGatherDecodeStep(embeds, embedTable, deviceTokenId);

        // Gemma-4 PLE (graph flavor of ComputePerLayerInputs): device Q5_K row gather by the device token
        // id replaces the host gather; the projected path and per-layer mixing use the same ops in the same
        // order as eager, so the math matches the eager reference exactly.
        Tensor[]? perLayerInputs = null;
        if (_cfg.PerLayerEmbeddingDim > 0)
        {
            int ple = _cfg.PerLayerEmbeddingDim;
            int layers = _layers.Length;
            Tensor tokDirect = new(new TensorShape(1, 1, ple * layers), DType.F32);
            backend.PleGatherDecodeStep(tokDirect, _perLayerTokEmbdRaw!, MathF.Sqrt(ple), deviceTokenId);
            Tensor projFlat = new(new TensorShape(1, 1, ple * layers), DType.F32);
            Project(backend, projFlat, embeds, _perLayerModelProj!, null, _cfg.LowVramQuant);
            backend.Scale(projFlat, projFlat, 1f / MathF.Sqrt(_cfg.HiddenSize));
            perLayerInputs = new Tensor[layers];
            float invSqrt2 = 1f / MathF.Sqrt(2f);
            TensorShape chunkShape = new(1, 1, ple);
            for (int il = 0; il < layers; il++)
            {
                Tensor projChunk = new(chunkShape, DType.F32);
                backend.SliceLastDim(projChunk, projFlat, il * ple);
                Tensor projNormed = new(chunkShape, DType.F32);
                backend.RmsNorm(projNormed, projChunk, _perLayerProjNorm!, _cfg.RmsNormEps);
                projChunk.Dispose();
                Tensor tokChunk = new(chunkShape, DType.F32);
                backend.SliceLastDim(tokChunk, tokDirect, il * ple);
                Tensor summed = new(chunkShape, DType.F32);
                backend.Add(summed, projNormed, tokChunk);
                projNormed.Dispose(); tokChunk.Dispose();
                backend.Scale(summed, summed, invSqrt2);
                perLayerInputs[il] = summed;
            }
            projFlat.Dispose();
            tokDirect.Dispose();
        }

        // Residual folding (numerics.decodeResidualFold): layer i's final residual add (and an MoE layer's expert combine) runs inside
        // layer i+1's input norm launch — or the final norm's — instead of as its own kernel(s). Bit-identical on a backend that opts in.
        bool fold = backend.FoldsDecodeResidual && !_cfg.UseLayerNorm && _finalNormBias is null;
        Tensor? hidden = embeds;
        GraphResidual? pending = null;
        for (int i = 0; i < _layers.Length; i++)
        {
            // Gemma-3 dual-RoPE: local (sliding-window) layers rotate with the local-theta table.
            bool localRope = _graphDecodeCosLocal is not null && !_cfg.IsGlobalLayer(i);
            bool nextTakes = i + 1 < _layers.Length ? _layers[i + 1].CanTakeGraphResidual : true;
            bool defer = fold && nextTakes && _layers[i].CanDeferGraphResidual(perLayerInputs is not null);
            Tensor? next = _layers[i].ForwardGraphStep(backend, hidden, pending, defer, out GraphResidual? deferred, cache, i,
                localRope ? _graphDecodeCosLocal! : cosTable, localRope ? _graphDecodeSinLocal! : sinTable, devicePos,
                perLayerInputs?[i]);
            hidden?.Dispose();
            hidden = next;
            pending = deferred;
        }

        Tensor normed = new(new TensorShape(1, 1, _cfg.HiddenSize), DType.F32);
        if (pending is { } last)
        {
            // The last layer's deferred residual joins the final RMSNorm (whose Q8_1 sidecar the lm_head GEMV then reads).
            using Tensor resid = new(new TensorShape(1, 1, _cfg.HiddenSize), DType.F32);
            if (last.Moe is { } m)
                backend.MoeCombineAddRmsNormEmitQ8(resid, normed, last.A, m.SlotOut, m.TopkWeight, m.Shared, m.SharedGate, m.TopK,
                    _finalNorm!, _cfg.RmsNormEps);
            else
                backend.AddRmsNormEmitQ8(resid, normed, last.A, last.Delta!, _finalNorm!, _cfg.RmsNormEps);
            last.Dispose();
        }
        else
        {
            Normalize(backend, normed, hidden!, _finalNorm!, _finalNormBias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
            hidden!.Dispose();
        }

        Tensor logits = ProjectLogits(backend, normed, 1);
        normed.Dispose();
        if (applyRepPenalty) backend.ApplyRepetitionPenaltyStep(logits, history, historyCount, repetitionPenalty);
        if (sampler is { } s && rngState != 0) backend.SampleTopKInto(deviceTokenId, logits, s.TopK, s.Temperature, s.TopP, s.MinP, rngState);
        else backend.ArgMaxInto(deviceTokenId, logits);
        logits.Dispose();
    }

    /// <summary>Graph-capturable single-token body step for embedding-driven callers (Sesame CSM's backbone and depth decoder), where the input is a host-built embedding — not a token id — and the output hidden feeds a separate head + a second transformer rather than an on-device argmax.</summary>
    /// <remarks>Reads the step's input from the fixed-address <paramref name="inEmbed"/> <c>[1,1,H]</c> (the caller refreshes its contents OUTSIDE the capture region) and writes the post-final-norm hidden into the fixed-address <paramref name="outHidden"/> <c>[1,1,H]</c> (read back after the launch). Every layer uses the device-position graph-step ops, so the whole call captures into one graph and replays with a single launch. Neither <paramref name="inEmbed"/> nor <paramref name="outHidden"/> is disposed — both are the caller's persistent buffers whose baked addresses the graph reuses across replays. Caller guarantees <see cref="SupportsGraphDecode"/> and a refreshed <paramref name="devicePos"/> for this step.</remarks>
    public void ForwardGraphDecodeStepEmbeds(IBackend backend, Tensor inEmbed, IKvCache cache,
        Tensor cosTable, Tensor sinTable, ulong devicePos, Tensor outHidden)
    {
        ThrowIfDisposed();
        RefuseBidirectional("Graph decode");
        RefuseLoopedStack("Graph decode");
        Tensor hidden = inEmbed;
        for (int i = 0; i < _layers.Length; i++)
        {
            Tensor next = _layers[i].ForwardGraphStep(backend, hidden, cache, i, cosTable, sinTable, devicePos);
            if (!ReferenceEquals(hidden, inEmbed)) hidden.Dispose();   // never dispose the caller's fixed input buffer
            hidden = next;
        }
        Normalize(backend, outHidden, hidden, _finalNorm!, _finalNormBias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
        if (!ReferenceEquals(hidden, inEmbed)) hidden.Dispose();
    }

    /// <summary>True when this architecture can run the two-stream shared-position graph decode step (<see cref="ForwardGraphDecodeStepDualEmbeds"/>): everything <see cref="SupportsGraphDecode"/> requires, minus the features <see cref="Layer.ForwardGraphStepDual"/> doesn't implement (per-layer SWA head dims, dual local/global RoPE tables, KV-sharing, per-layer embeddings, V-norm, LayerNorm/full-dim QK-norm). CSM/HeartMuLa's Llama backbone satisfies all of these.</summary>
    public bool SupportsDualGraphDecode(IBackend backend) =>
        SupportsGraphDecodeCore(backend) && _cfg.KvSharedFromLayer == 0 && _cfg.PerLayerEmbeddingDim == 0
        && _cfg.HeadDimSwa == 0 && _cfg.RopeLocalTheta <= 0 && !_cfg.VNorm
        && !(_cfg.QkNorm && (_cfg.QkNormFullDim || _cfg.UseLayerNorm));

    /// <summary>Two-stream variant of <see cref="ForwardGraphDecodeStepEmbeds"/> for CSM/HeartMuLa's CFG decode: <paramref name="inEmbed"/> is <c>[1,2,H]</c> (row 0 = conditional, row 1 = unconditional), the rows are POSITION-ALIGNED so ONE shared <paramref name="devicePos"/> serves RoPE/KV scatters/attention for both, and each row writes into its OWN cache (<paramref name="cacheA"/>/<paramref name="cacheB"/>).</summary>
    /// <remarks>Deliberately a separate method — NOT a batch parameter on <see cref="ForwardGraphDecodeStepEmbeds"/> — because the text-LLM fleet replays that path's captured graphs and it is verified byte-stable, so it must not gain new dispatch branches. Same fixed-buffer contract: refresh <paramref name="inEmbed"/> and <paramref name="devicePos"/> outside any capture, read both rows' post-final-norm hiddens from <paramref name="outHidden"/> <c>[1,2,H]</c> after the launch. Caller guarantees <see cref="SupportsDualGraphDecode"/>.</remarks>
    public void ForwardGraphDecodeStepDualEmbeds(IBackend backend, Tensor inEmbed, IKvCache cacheA, IKvCache cacheB,
        Tensor cosTable, Tensor sinTable, ulong devicePos, Tensor outHidden)
    {
        ThrowIfDisposed();
        RefuseBidirectional("Graph decode");
        RefuseLoopedStack("Graph decode");
        Tensor hidden = inEmbed;
        for (int i = 0; i < _layers.Length; i++)
        {
            Tensor next = _layers[i].ForwardGraphStepDual(backend, hidden, cacheA, cacheB, i, cosTable, sinTable, devicePos);
            if (!ReferenceEquals(hidden, inEmbed)) hidden.Dispose();   // never dispose the caller's fixed input buffer
            hidden = next;
        }
        Normalize(backend, outHidden, hidden, _finalNorm!, _finalNormBias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
        if (!ReferenceEquals(hidden, inEmbed)) hidden.Dispose();
    }

    /// <summary>Batched decode step for continuous batching: <paramref name="embeds"/> is <c>[1, B, hidden]</c> (one decode token per active sequence), <paramref name="positions"/>[b] is sequence b's absolute position, and <paramref name="caches"/>[b] is sequence b's own KV cache. Returns the post-norm hidden state, ready for <see cref="ProjectLogits"/>; the heavy projections/MLP run as one batched GEMM over all B tokens while attention is per-sequence. Advances each cache by 1.</summary>
    public Tensor ForwardBatchDecode(IBackend backend, Tensor embeds, ReadOnlySpan<int> positions, IKvCache[] caches)
    {
        ThrowIfDisposed();
        RefuseBidirectional("Batched decode");
        RefuseLoopedStack("Batched decode");
        if (_cfg.Indexer is not null) throw new NotSupportedException("Batched decode does not run sparse-attention indexer models.");
        int b = (int)embeds.Shape[1];
        if (positions.Length != b || caches.Length != b)
            throw new ArgumentException($"positions ({positions.Length}) / caches ({caches.Length}) must match batch B={b}.");
        int d = _cfg.HeadDim;

        Tensor cos = new(new TensorShape(1, b, d), DType.F32);
        Tensor sin = new(new TensorShape(1, b, d), DType.F32);
        BuildRopeBatched(cos, sin, positions, d, _cfg.RotaryDim, _cfg.RopeTheta, _cfg.RopeScaling);
        (cos, sin) = MakeRopeTableResident(backend, cos, sin);
        Tensor? cosLocal = null, sinLocal = null;
        if (_cfg.RopeLocalTheta > 0)
        {
            cosLocal = new(new TensorShape(1, b, d), DType.F32);
            sinLocal = new(new TensorShape(1, b, d), DType.F32);
            BuildRopeBatched(cosLocal, sinLocal, positions, d, _cfg.RotaryDim, _cfg.RopeLocalTheta, _cfg.RopeScaling);
            (cosLocal, sinLocal) = MakeRopeTableResident(backend, cosLocal, sinLocal);
        }
        try
        {
            // Same uncached-input bug as the RoPE tables: layer 0 would otherwise read the caller's `embeds`
            // twice (norm input, then residual add) before anything binds it as a cached activation. Make our
            // OWN resident copy and run the loop on that — `embeds` is the caller's and is never disposed here
            // (MakeResident never touches `source`'s disposal, so this is safe even though `embeds` is borrowed).
            Tensor hidden = MakeResident(backend, embeds);
            bool ownsHidden = true;
            for (int i = 0; i < _layers.Length; i++)
            {
                bool global = _cfg.IsGlobalLayer(i);
                Tensor lc = global ? cos : cosLocal ?? cos;
                Tensor ls = global ? sin : sinLocal ?? sin;
                Tensor next = _layers[i].ForwardBatchDecode(backend, hidden, b, positions, lc, ls, caches, i);
                if (ownsHidden) hidden.Dispose();
                hidden = next;
                ownsHidden = true;
            }
            for (int s = 0; s < b; s++) caches[s].AdvanceLength(1);

            Tensor normed = new(new TensorShape(1, b, _cfg.HiddenSize), DType.F32);
            Normalize(backend, normed, hidden, _finalNorm!, _finalNormBias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
            if (ownsHidden) hidden.Dispose();
            return normed;
        }
        finally
        {
            cos.Dispose();
            sin.Dispose();
            cosLocal?.Dispose();
            sinLocal?.Dispose();
        }
    }

    /// <summary>Per-row RoPE table for a ragged decode batch: row b uses absolute position <paramref name="positions"/>[b] (same split-half layout as <see cref="BuildRope"/>, so both RoPE styles consume it identically).</summary>
    private static void BuildRopeBatched(Tensor cos, Tensor sin, ReadOnlySpan<int> positions, int headDim, int rotaryDim, float theta, RopeScaling scaling)
    
    {
        RopeTables.BuildRopeBatched(cos, sin, positions, headDim, rotaryDim, theta, scaling);
    }

    /// <summary>Projects hidden <c>[1, T, hidden]</c> → logits <c>[1, T, vocab]</c> via the (tied) lm_head.</summary>
    public Tensor ProjectLogits(IBackend backend, Tensor hidden, int t)
    {
        ThrowIfDisposed();
        Tensor headW = _lmHead ?? _lmHeadQuant ?? _embed ?? throw new InvalidOperationException("weights not loaded.");
        Tensor logits = new(new TensorShape(1, t, _cfg.VocabSize), DType.F32);
        // Fused decode GEMV supports the K-quants (K % 256) and the 32-block quants (K % 32) directly from the
        // F32 hidden — no F16 cast, no whole-weight dequant, no F32 staging (so no large-vocab OOM). This is the
        // fast path for the (tied or not) lm_head. The divisibility gate MUST mirror CudaBackend.LinearImpl's
        // per-dtype dispatch: a blanket %256 here silently sent every model with hidden ≡ 128 (mod 256) — e.g.
        // qwen2.5-0.5b (896) and gemma3-1b (1152), whose heads are Q8_0 — down the dequant-to-F16-then-cuBLAS
        // route EVERY token; nsys measured that at 55% of qwen2.5-0.5b's total decode GPU time (2026-07-22).
        ProjectionOps.ProjectHead(backend, logits, hidden, headW, _cfg.HiddenSize, t, _cfg.LowVramQuant);
        // Granite divides the logits by logit_scale.
        if (_cfg.LogitScale != 1f) backend.Scale(logits, logits, 1f / _cfg.LogitScale);
        // Gemma-2 final-logit soft-cap: cap·tanh(logit/cap), elementwise in place.
        if (_cfg.FinalLogitSoftcap > 0f)
        {
            float cap = _cfg.FinalLogitSoftcap;
            backend.Scale(logits, logits, 1f / cap);
            backend.Tanh(logits, logits);
            backend.Scale(logits, logits, cap);
        }
        return logits;
    }

    /// <summary>True when graph decode takes this model's embedding from a host row written before each replay: an untied
    /// quantized embed table, which then has no device copy at all (eager has never uploaded it). Needs a backend that stages rows.</summary>
    public bool StagesGraphDecodeEmbedRows(IBackend backend) => _embedRowsStaged && backend.StagesDecodeEmbedRows;

    /// <summary>The embedding row graph decode writes into its step input for <paramref name="tokenId"/>: the host F32 table row
    /// times the embedding scale, which is <see cref="EmbedLookup"/>'s arithmetic bit for bit. Valid until the next call.</summary>
    public unsafe nint GraphDecodeEmbedRow(int tokenId)
    {
        ThrowIfDisposed();
        if ((uint)tokenId >= (uint)EmbedRows)
            throw new ArgumentException($"token id {tokenId} out of range [0, {EmbedRows}).", nameof(tokenId));
        int h = _cfg.HiddenSize;
        float* row = (float*)_embed!.DataPointer + (long)tokenId * h;
        if (_cfg.EmbeddingScale == 1f) return (nint)row;
        if (_embedRowScratch is null)
            _embedRowScratch = (float*)NativeMemory.AlignedAlloc((nuint)(h * sizeof(float)), 64);
        float scale = _cfg.EmbeddingScale;
        for (int i = 0; i < h; i++) _embedRowScratch[i] = row[i] * scale;
        return (nint)_embedRowScratch;
    }

    /// <summary>Host embedding gather into <paramref name="output"/> <c>[1, T, hidden]</c>.</summary>
    public void EmbedLookup(Tensor output, ReadOnlySpan<int> tokenIds)
    {
        ThrowIfDisposed();
        int h = _cfg.HiddenSize;
        float* op = (float*)output.DataPointer;
        Tensor table = _embed!;
        byte* ep = (byte*)table.DataPointer;
        long rowBytes = table.DType.ComputeByteCount(h);
        IGgufCodec? codec = table.DType.IsQuantized ? GgufCodecRegistry.Get(table.DType) : null;
        int rows = EmbedRows;
        for (int s = 0; s < tokenIds.Length; s++)
        {
            int id = tokenIds[s];
            if ((uint)id >= (uint)rows)
                throw new ArgumentException($"token id {id} out of range [0, {rows}).");
            byte* source = ep + id * rowBytes;
            float* destination = op + (long)s * h;
            if (codec is null) Buffer.MemoryCopy(source, destination, rowBytes, rowBytes);
            else codec.DequantizeToF32(source, destination, h);
        }
        // Gemma scales token embeddings by sqrt(hidden) (the embedding normalizer); 1.0 for Qwen/Llama.
        if (_cfg.EmbeddingScale != 1f)
        {
            float scale = _cfg.EmbeddingScale;
            long total = (long)tokenIds.Length * h;
            for (long i = 0; i < total; i++) op[i] *= scale;
        }
        if (_cfg.EmbeddingRmsNorm)
        {
            for (int s = 0; s < tokenIds.Length; s++) RmsNormRowInPlace(new Span<float>(op + (long)s * h, h), _cfg.RmsNormEps);
        }
    }

    /// <summary>Applies the model's input RMSNorm to external embedding rows before the decoder consumes them.</summary>
    internal void NormalizeEmbeddingRows(Tensor embeddings)
    {
        ThrowIfDisposed();
        if (!_cfg.EmbeddingRmsNorm) return;
        int width = _cfg.HiddenSize;
        if (embeddings.DType != DType.F32 || embeddings.Shape[embeddings.Shape.Rank - 1] != width)
            throw new ArgumentException("External embeddings must end in the model's F32 hidden width.", nameof(embeddings));
        float* features = (float*)embeddings.DataPointer;
        long rows = embeddings.ElementCount / width;
        for (long row = 0; row < rows; row++)
            RmsNormRowInPlace(new Span<float>(features + row * width, width), _cfg.RmsNormEps);
    }

    /// <summary>Weightless RMSNorm of one host row in place, accumulated in double so the row's scale matches the F32 reference to rounding.</summary>
    private static void RmsNormRowInPlace(Span<float> row, float eps)
    {
        double sumSq = 0;
        foreach (float v in row) sumSq += (double)v * v;
        float inv = (float)(1.0 / Math.Sqrt(sumSq / row.Length + eps));
        for (int i = 0; i < row.Length; i++) row[i] *= inv;
    }

    /// <summary>Builds duplicated-half cos/sin: <c>cos[s,i] = cos[s,i+half] = cos((posStart+s)·freq_i)</c>, <c>freq_i = theta^(-2i/headDim)</c> — the split-half rotate-half convention of <c>RotaryCall.TokenMajor</c> (shared by Qwen2/Qwen3/Llama).</summary>
    internal static void BuildRope(Tensor cos, Tensor sin, int t, int posStart, int headDim, int rotaryDim, float theta, RopeScaling scaling)

    {
        RopeTables.BuildRope(cos, sin, t, posStart, headDim, rotaryDim, theta, scaling);
    }

    /// <summary>Uploads a host-built RoPE table once and returns a GPU-resident replacement, so every layer's
    /// rope-apply read of it hits the activation cache instead of re-uploading over PCIe every time (see
    /// <see cref="MakeResident"/> for the mechanism and why). <paramref name="cos"/>/<paramref name="sin"/> are
    /// always owned by the caller at this point (freshly built immediately above), so this disposes them
    /// unconditionally — unlike <see cref="MakeResident"/>, which leaves a borrowable source's disposal to its
    /// own caller.</summary>
    private static (Tensor Cos, Tensor Sin) MakeRopeTableResident(IBackend backend, Tensor cos, Tensor sin)
        => ProjectionOps.MakeRopeTableResident(backend, cos, sin);

    /// <summary>Uploads <paramref name="source"/> once via a cheap, backend-agnostic <c>Scale(_, _, 1f)</c>
    /// identity op and returns the resident replacement — its output gets the ordinary <c>CacheActivation</c>
    /// binding every op's output already gets, which is the whole point: no new backend API, no change to any
    /// shared op another caller (eg the diffusion stack's own rope-apply calls) also uses. Worth it for a
    /// <paramref name="source"/> read on every iteration of a loop, not for one read once (see PR #221 for why
    /// and the measurements). Disposes the half-built resident tensor and rethrows on failure so nothing leaks;
    /// <paramref name="source"/>'s own disposal is the caller's — it may be borrowed, not owned, at the call
    /// site, and this helper neither knows nor assumes.</summary>
    private static Tensor MakeResident(IBackend backend, Tensor source) => ProjectionOps.MakeResident(backend, source);

    /// <summary>Refuses a bidirectional model on a decode path that is causal-only (graph decode, batched decode).</summary>
    private void RefuseBidirectional(string path)
    {
        if (_cfg.Bidirectional)
            throw new NotSupportedException($"{path} is causal; a bidirectional model (TransformerConfig.Bidirectional) runs only through ForwardEmbeds prefill.");
    }

    /// <summary>Refuses an entry point that would run a looped stack (<see cref="TransformerConfig.LoopCount"/> above 1) once: only <see cref="ForwardLooped"/> runs every visit.</summary>
    private void RefuseLoopedStack(string path)
    {
        if (_cfg.LoopCount > 1)
            throw new NotSupportedException($"{path} would run the layer stack once, but this model runs it {_cfg.LoopCount} times per token (TransformerConfig.LoopCount); use ForwardLooped, through LoopedStackModel.");
    }

    private void ThrowIfDisposed()
    {
        if (_disposed != 0) throw new ObjectDisposedException(nameof(GenericTransformer));
    }

    /// <summary>Releases weight references (GPU copies are freed via <see cref="IBackend.FreeWeights"/>).</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _embed = null; _posEmbed = null; _embedNorm = null; _embedNormBias = null; _finalNorm = null; _lmHead = null; _lmHeadQuant = null; _embedGatherQuant = null;
        _perLayerTokEmbd = null; _perLayerModelProj = null; _perLayerProjNorm = null;
        _graphDecodeEmbedScaled?.Dispose(); _graphDecodeEmbedScaled = null;
        foreach (Layer layer in _layers) layer.ReleaseMoeCopies();
        if (_ownedHeadlessCopies is not null)
        {
            foreach (Tensor copy in _ownedHeadlessCopies) copy.Dispose();
            _ownedHeadlessCopies = null;
        }
        if (_embedRowScratch is not null) { NativeMemory.AlignedFree(_embedRowScratch); _embedRowScratch = null; }
    }

    /// <summary>One resident decoder layer: RMSNorm → GQA self-attn (optional Q/K norm, +KV cache) → residual → RMSNorm → SwiGLU → residual; all <see cref="IBackend"/> ops.</summary>
    /// <summary>A graph-decode layer's output residual whose final add was deferred into the next norm: <c>A + Delta</c>, or
    /// <c>A + combine(Moe)</c> for a device-routed MoE layer. Disposing it frees the terms.</summary>
    private sealed record GraphResidual(Tensor A, Tensor? Delta, MoeCombineParts? Moe) : IDisposable
    {
        public void Dispose()
        {
            A.Dispose();
            Delta?.Dispose();
            Moe?.Dispose();
        }
    }

    private sealed class Layer
    {
        /// <summary>The MoE block of this layer, or null for a dense layer.</summary>
        internal MoeFeedForward? MoeBlock => _moe;

        /// <summary>Per-row router indices for the next forward (see <see cref="GenericTransformer.MoeRowRouters"/>); set by the owner, read by the MoE block.</summary>
        internal int[]? MoeRowRouters;

        private readonly TransformerConfig _cfg;
        private Tensor? _inNorm, _postNorm;       // pre-attn norm; pre-MLP norm (Gemma: pre_feedforward)
        private Tensor? _postAttnNorm, _postFfnNorm;   // Gemma sandwich norms (post-attn / post-FFN, pre-residual)
        private Tensor? _normBias, _postNormBias;   // LayerNorm biases (input / pre-MLP); zero for Cohere, real for StableLM
        private Tensor? _parFfnNorm, _parFfnNormBias;   // GPT-NeoX parallel-residual: a SECOND norm feeding the FFN from the raw residual (Cohere has none → reuses the attn norm)
        private Tensor? _qW, _qB, _kW, _kB, _vW, _vB, _oW, _oB;
        // Fused Q+K+V projection weight/bias, built once at load time by concatenating _qW/_kW/_vW row-wise
        // (byte-level — safe for any dtype including block-quantized formats, since quant blocks never span
        // rows). Non-null only when this layer has its own K/V (not Gemma-4 KV-sharing). One GEMV dispatch
        // instead of three: at decode (N small), each of Q/K/V independently under-occupies the GPU (measured
        // via ncu: the K/V shapes specifically hit as few as 0.38 full waves across all SMs on a 28-SM GPU) —
        // fusing raises the effective N so the SAME kernel fills the GPU properly. QK-norm (Qwen3) is applied
        // AFTER slicing the fused output back into q/k/v, exactly as it was applied after the separate
        // projections before — fusion only changes the projection dispatch, not anything downstream.
        private Tensor? _qkvW, _qkvB;
        // True when q, k and v are row views of a checkpoint's own fused weight: they share its storage, so a preload never lists them beside it.
        private bool _qkvSplitsAreViews;
        // Partial fused Q+K projection for layers where v's dtype differs (mixed-quant GGUF schemes put
        // Q6_K/Q8_0 on attn_v in roughly half the layers of a Q4_K_M/Q5_0-style file, which blocks the full
        // QKV fusion above). Q and K always share a dtype in those schemes, so [q|k] still fuses: one GEMV
        // (and one activation-quantize) launch replaces two, and V keeps its own projection.
        private Tensor? _qkW, _qkB;
        private Tensor? _qNorm, _kNorm, _qNormBias, _kNormBias;
        private Tensor? _sink;   // GPT-OSS: per-head attention-sink logits [Hq]
        private Tensor? _idxQW, _idxKW, _idxQNorm, _idxKNorm;   // MiniMax sparse attention: indexer q/k projections and their norms
        private Tensor? _alibiSlopes;   // ALiBi: per-head slopes [Hq] (MPT/BLOOM/Falcon-classic); these models use no RoPE
        private Tensor? _kvAProj, _kvANorm, _kvBProj;   // MLA: KV down-proj (+latent norm) and up-proj
        private Tensor? _qAProj, _qANorm, _qBProj;      // MLA q-LoRA: Q down-proj (+norm) and up-proj (DeepSeek-V3/Kimi)
        private Tensor? _gateW, _upW, _downW;
        private Tensor? _gateB, _upB, _downB;   // FFN biases (GPT-2 / Falcon / BLOOM / MPT lineage)
        // Fused gate+up projection weight/bias (dense SwiGLU/GeGLU layers only — MoE routes separately and
        // never reaches DenseFfn's non-MoE path). Same rationale/technique as _qkvW above.
        private Tensor? _gateUpW, _gateUpB;
        private MoeFeedForward? _moe;   // non-null on MoE layers (replaces the dense SwiGLU above)
        private Multimodal.MllamaCrossAttentionLayer? _crossAttn;   // non-null on mllama gated cross-attention layers
        private AttentionLayer? _attn;   // the attention operator and KV stage; null on cross-attention layers
        // Gemma-4 per-layer embeddings (PLE): this layer's own gate/proj/post-norm (the top-level token
        // table/projection/norm shared across all layers lives on GenericTransformer).
        private Tensor? _pleInpGate, _pleProj, _plePostNorm;
        // Gemma-4: optional learned per-layer output scale (a single scalar, read to host once — TENSOR_NOT_REQUIRED,
        // absent on most checkpoints), and the weightless V RMSNorm's constant (all-ones) "weight".
        private float? _outScale;
        private Tensor? _vNormOnes;
        // Gemma-4 parallel dense+MoE branch (26B-A4B only): the MoE branch's own pre-norm and post-norm, and the
        // dense/"shared" branch's own post-norm (its pre-norm reuses the plain _postNorm/ffn_norm slot). The
        // router's per-channel input scale is pre-multiplied by 1/sqrt(hidden) at load time (see LoadWeights) so
        // a single RmsNorm call against it reproduces llama.cpp's rms_norm→scale(1/√h)→mul(scale) chain exactly.
        private Tensor? _ffnPreNorm2, _ffnPostNorm1, _ffnPostNorm2, _moeGateInpScale;
        // Muse Spark: the attention output gate projection, the weightless per-head output norm's ones, the residual gates'
        // per-channel alpha/beta, and the ones the input-scaled post-FFN norm normalizes with.
        private Tensor? _attnGateW, _headNormOnes, _attnAlpha, _attnBeta, _ffnAlpha, _ffnBeta, _postFfnOnes;

        private readonly bool _skipProjectionFusion;
        private List<Tensor>? _ownedMoeCopies;

        internal void ReleaseMoeCopies()
        {
            if (_ownedMoeCopies is null) return;
            foreach (Tensor tensor in _ownedMoeCopies) tensor.Dispose();
            _ownedMoeCopies.Clear();
        }

        public Layer(TransformerConfig cfg, bool skipProjectionFusion)
        {
            _cfg = cfg;
            _skipProjectionFusion = skipProjectionFusion;
        }

        public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, int layerIndex, WeightLoad load = default)
        {
            // Norms and biases are forced to F32; projection weights keep their loaded dtype (quant or float)
            // so the matmul backend can dequant-on-the-fly (or run a fused quantized GEMV) without an F32 copy.
            bool addOne = _cfg.RmsNormAddOne;
            // mllama gated cross-attention layer (Llama-3.2-Vision): a self-contained block that reads vision
            // features instead of the causal text K/V. Loads its own weights and skips the self-attn/FFN path.
            if (_cfg.IsCrossAttnLayer(layerIndex))
            {
                _crossAttn = new Multimodal.MllamaCrossAttentionLayer(
                    _cfg.HiddenSize, _cfg.NumHeads, _cfg.NumKvHeads, _cfg.HeadDim, _cfg.IntermediateSize, _cfg.RmsNormEps, _cfg.LowVramQuant);
                _crossAttn.LoadWeights(w, prefix);
                return;
            }
            // MLA scale: DeepSeek YaRN folds mscale²/√qkHead into AttnScale; 0 is the plain 1/√qkHead.
            _attn = new AttentionLayer(_cfg.Mla is { } mlaCfg
                ? new AttentionLayerConfig
                {
                    Heads = _cfg.NumHeads, KvHeads = _cfg.NumHeads, HeadDim = mlaCfg.QkHeadDim, ComputeDType = DType.F32,
                    Scale = mlaCfg.AttnScale > 0f ? mlaCfg.AttnScale : 1f / MathF.Sqrt(mlaCfg.QkHeadDim),
                }
                : new AttentionLayerConfig
                {
                    Heads = _cfg.NumHeads, KvHeads = _cfg.NumKvHeads, HeadDim = _cfg.HeadDimFor(layerIndex), ComputeDType = DType.F32,
                    Scale = _cfg.AttnScale,
                });
            if (_cfg.NormPlacement == NormPlacement.PostNorm)
            {
                // OLMo-2: no input / pre-FFN norm. The attention and FFN outputs are each RMSNorm'd before being
                // added to the residual (post_attention_norm / post_ffw_norm, mapped to the sandwich-norm slots).
                _postAttnNorm = load.Norm(w[$"{prefix}.post_attention_layernorm.weight"], addOne);
                _postFfnNorm = load.Norm(w[$"{prefix}.post_feedforward_layernorm.weight"], addOne);
            }
            else
            {
            _inNorm = load.Norm(w[$"{prefix}.input_layernorm.weight"], addOne);
            if (_cfg.UseLayerNorm) _normBias = LoadBiasOrZero(w, $"{prefix}.input_layernorm.bias", _cfg.HiddenSize, load);
            if (_cfg.ParallelResidual)
            {
                // Cohere: one norm for both sublayers (attn + FFN read the same normed input). GPT-NeoX instead
                // carries a SEPARATE FFN norm (post_attention_layernorm) applied to the raw residual — load it when
                // present so the FFN reads its own norm rather than reusing the attention norm.
                if (w.ContainsKey($"{prefix}.post_attention_layernorm.weight"))
                {
                    _parFfnNorm = load.Norm(w[$"{prefix}.post_attention_layernorm.weight"], addOne);
                    if (_cfg.UseLayerNorm) _parFfnNormBias = LoadBiasOrZero(w, $"{prefix}.post_attention_layernorm.bias", _cfg.HiddenSize, load);
                }
            }
            else if (_cfg.SandwichNorm)
            {
                // Gemma layout: input → attn → post_attention_layernorm → +res → pre_feedforward_layernorm →
                // mlp → post_feedforward_layernorm → +res. The pre-MLP norm reuses the _postNorm slot.
                _postAttnNorm = _cfg.PostAttnNormWeightless ? load.Own(Ones(_cfg.HiddenSize))
                    : load.Norm(w[$"{prefix}.post_attention_layernorm.weight"], addOne);
                _postNorm = load.Norm(w[$"{prefix}.pre_feedforward_layernorm.weight"], addOne);
                _postFfnNorm = load.Norm(w[$"{prefix}.post_feedforward_layernorm.weight"], addOne);
            }
            else
            {
                // Sequential pre-norm: a pre-MLP norm (StableLM/GPT-2-lineage carry a LayerNorm bias here too).
                _postNorm = load.Norm(w[$"{prefix}.post_attention_layernorm.weight"], addOne);
                if (_cfg.UseLayerNorm) _postNormBias = LoadBiasOrZero(w, $"{prefix}.post_attention_layernorm.bias", _cfg.HiddenSize, load);
            }
            }
            if (_cfg.Mla is not null)
            {
                // MLA: KV down (a) + latent norm + KV up (b), o_proj. The query is either a direct projection
                // (V2-Lite, q_lora_rank=0) or compressed via q-LoRA: q_a_proj → q_a_norm → q_b_proj (V3 / Kimi-K2).
                if (_cfg.Mla.QLoraRank > 0)
                {
                    _qAProj = w[$"{prefix}.self_attn.q_a_proj.weight"];
                    _qANorm = load.Norm(w[$"{prefix}.self_attn.q_a_norm.weight"], addOne);
                    _qBProj = w[$"{prefix}.self_attn.q_b_proj.weight"];
                }
                else
                {
                    _qW = w[$"{prefix}.self_attn.q_proj.weight"];
                }
                _kvAProj = w[$"{prefix}.self_attn.kv_a_proj.weight"];
                _kvANorm = load.Norm(w[$"{prefix}.self_attn.kv_a_norm.weight"], addOne);
                _kvBProj = w[$"{prefix}.self_attn.kv_b_proj.weight"];
                _oW = w[$"{prefix}.self_attn.o_proj.weight"];
                LoadFfn(w, prefix, layerIndex, load);
                return;
            }
            // Gemma-4 KV-sharing layers compute no K/V of their own (see KvSharedFromLayer) — those tensors are
            // simply absent from the checkpoint for these layers; Forward reads an earlier donor layer's cache.
            bool hasOwnKv = _cfg.HasOwnKv(layerIndex);
            // A checkpoint that stores q|k|v as one tensor (Ergo's wqkv) is used as the fused weight as it is; q, k and v become row views of it,
            // so nothing is split and re-fused (a host copy of the whole projection per layer) and no byte is held twice.
            bool fusedCheckpoint = hasOwnKv && w.TryGetValue($"{prefix}.self_attn.qkv_proj.weight", out _);
            if (fusedCheckpoint && w.ContainsKey($"{prefix}.self_attn.q_proj.weight"))
                throw new InvalidDataException($"{prefix} has both a fused qkv_proj and a separate q_proj; which one is the weight is ambiguous.");
            if (fusedCheckpoint)
            {
                if (_cfg.AttentionBias) throw new NotSupportedException("A fused qkv_proj checkpoint with attention biases is not supported; the biases would have to be fused with it.");
                Tensor fused = w[$"{prefix}.self_attn.qkv_proj.weight"];
                // Per-row scales narrow with their rows (QuantWeightInfo.SliceRows); only int8_tensorwise is sliced. Every other format keeps the refusal.
                if (fused.QuantInfo is { } fusedQuant && fusedQuant.Format != "int8_tensorwise")
                    throw new NotSupportedException($"{prefix}.self_attn.qkv_proj.weight is {fusedQuant.Format}; its row views would lose the per-row scales. Only int8_tensorwise splits.");
                long qRows = (long)_cfg.NumHeads * _cfg.HeadDimFor(layerIndex), kvRows = (long)_cfg.NumKvHeads * _cfg.HeadDimFor(layerIndex);
                if (fused.Shape.Rank != 2 || fused.Shape[0] != qRows + 2 * kvRows)
                    throw new InvalidDataException($"{prefix}.self_attn.qkv_proj.weight must have {qRows + 2 * kvRows} rows (q {qRows} + k {kvRows} + v {kvRows}), got {fused.Shape}.");
                _qkvW = fused;
                _qW = fused.SliceRows(0, qRows);
                _kW = fused.SliceRows(qRows, kvRows);
                _vW = fused.SliceRows(qRows + kvRows, kvRows);
                if (fused.QuantInfo is { } qkvInfo)
                {
                    string key = $"{prefix}.self_attn.qkv_proj.weight";
                    _qW.QuantInfo = qkvInfo.SliceRows(0, qRows, key);
                    _kW.QuantInfo = qkvInfo.SliceRows(qRows, kvRows, key);
                    _vW.QuantInfo = qkvInfo.SliceRows(qRows + kvRows, kvRows, key);
                }
                _qkvSplitsAreViews = true;
            }
            else
            {
                _qW = w[$"{prefix}.self_attn.q_proj.weight"];
                if (hasOwnKv)
                {
                    _kW = w[$"{prefix}.self_attn.k_proj.weight"];
                    _vW = w[$"{prefix}.self_attn.v_proj.weight"];
                }
            }
            _oW = w[$"{prefix}.self_attn.o_proj.weight"];
            if (_cfg.AttentionBias)
            {
                _qB = load.F32(w[$"{prefix}.self_attn.q_proj.bias"]);
                if (hasOwnKv)
                {
                    _kB = load.F32(w[$"{prefix}.self_attn.k_proj.bias"]);
                    _vB = load.F32(w[$"{prefix}.self_attn.v_proj.bias"]);
                }
                // GPT-2 / Falcon / BLOOM also bias the output projection (Qwen2 does not — load only if present).
                if (w.TryGetValue($"{prefix}.self_attn.o_proj.bias", out Tensor? ob)) _oB = load.F32(ob);
            }
            // Fused Q+K+V dispatch (see _qkvW's doc comment) — only when this layer has its own K/V and all
            // three share a dtype (mixed-quant GGUF schemes occasionally substitute a different quant type per
            // tensor based on shape; K is shared across Q/K/V so this is expected to always hold in practice,
            // but the check keeps an edge case safely falling back to the existing separate-projection path
            // instead of building a nonsensical concatenation).
            if (fusedCheckpoint || _skipProjectionFusion)
            {
                // Use the checkpoint as loaded, including any existing fused weight above.
            }
            else if (hasOwnKv && _qW.DType == _kW!.DType && _qW.DType == _vW!.DType && Fusable(_qW, _kW, _vW))
            {
                _qkvW = load.ConcatRows(_qW, _kW, _vW);
                if (_qB is not null && _kB is not null && _vB is not null)
                    _qkvB = load.ConcatRows(_qB, _kB, _vB);
            }
            else if (hasOwnKv && _qW.DType == _kW!.DType && Fusable(_qW, _kW)
                && EngineKnobs.QkFusion.Value)
            {
                // Mixed-dtype v (see _qkW's doc comment): fuse what still matches.
                _qkW = load.ConcatRows(_qW, _kW);
                if (_qB is not null && _kB is not null)
                    _qkB = load.ConcatRows(_qB, _kB);
            }
            if (_cfg.QkNorm)
            {
                _qNorm = load.Norm(w[$"{prefix}.self_attn.q_norm.weight"], _cfg.RmsNormAddOne);
                _kNorm = load.Norm(w[$"{prefix}.self_attn.k_norm.weight"], _cfg.RmsNormAddOne);
                // StableLM's per-head q/k norm is LayerNorm (with an optional bias), not RMSNorm.
                if (_cfg.UseLayerNorm)
                {
                    _qNormBias = LoadBiasOrZero(w, $"{prefix}.self_attn.q_norm.bias", (int)_qNorm.ElementCount, load);
                    _kNormBias = LoadBiasOrZero(w, $"{prefix}.self_attn.k_norm.bias", (int)_kNorm.ElementCount, load);
                }
            }
            if (_cfg.AttnSink) _sink = load.F32(w[$"{prefix}.self_attn.sinks.weight"]);
            if (_cfg.Indexer is not null)
            {
                _idxQW = w[$"{prefix}.self_attn.indexer.q_proj.weight"];
                _idxKW = w[$"{prefix}.self_attn.indexer.k_proj.weight"];
                _idxQNorm = load.Norm(w[$"{prefix}.self_attn.indexer.q_norm.weight"], _cfg.RmsNormAddOne);
                _idxKNorm = load.Norm(w[$"{prefix}.self_attn.indexer.k_norm.weight"], _cfg.RmsNormAddOne);
            }
            // ALiBi slopes are a config constant (geometric per-head schedule), not a checkpoint tensor — materialize
            // a small [Hq] device tensor so the attention kernel can add the per-head distance bias.
            if (_cfg.AlibiMaxBias > 0f && _cfg.AlibiSlopes.Count >= _cfg.NumHeads)
            {
                _alibiSlopes = load.Own(new Tensor(new TensorShape(_cfg.NumHeads), DType.F32));
                float* ap = (float*)_alibiSlopes.DataPointer;
                for (int i = 0; i < _cfg.NumHeads; i++) ap[i] = _cfg.AlibiSlopes[i];
            }
            if (_cfg.VNorm)
            {
                // Sized to THIS layer's own head dim (local/SWA layers are narrower than global — HeadDimFor).
                int vNormWidth = _cfg.HeadDimFor(layerIndex);
                _vNormOnes = load.Own(new Tensor(new TensorShape(vNormWidth), DType.F32));
                float* vp = (float*)_vNormOnes.DataPointer;
                for (int i = 0; i < vNormWidth; i++) vp[i] = 1f;
            }
            if (w.TryGetValue($"{prefix}.layer_out_scale.weight", out Tensor? outScaleT)) _outScale = ReadScalarF32(outScaleT);
            if (_cfg.PerLayerEmbeddingDim > 0)
            {
                _pleInpGate = w[$"{prefix}.per_layer_inp_gate.weight"];
                _pleProj = w[$"{prefix}.per_layer_proj.weight"];
                _plePostNorm = load.Norm(w[$"{prefix}.per_layer_post_norm.weight"], addOne: false);
            }
            LoadGatedResidualBlock(w, prefix, layerIndex, load);
            LoadFfn(w, prefix, layerIndex, load);
        }

        /// <summary>Loads the Muse Spark block tensors the config asks for: the attention output gate, the residual gates and the
        /// constant weights of the weightless per-head and input-scaled post-FFN norms.</summary>
        private void LoadGatedResidualBlock(IReadOnlyDictionary<string, Tensor> w, string prefix, int layerIndex, WeightLoad load)
        {
            if (_cfg.AttnOutputGate) _attnGateW = w[$"{prefix}.self_attn.gate_proj.weight"];
            if (_cfg.AttnHeadOutputNorm) _headNormOnes = load.Own(Ones(_cfg.HeadDimFor(layerIndex)));
            if (_cfg.PostFfnNormScalesInput) _postFfnOnes = load.Own(Ones(_cfg.HiddenSize));
            if (!_cfg.ResidualGates) return;
            _attnAlpha = load.F32(w[$"{prefix}.post_attention_residual_gate.alpha"]);
            _attnBeta = load.F32(w[$"{prefix}.post_attention_residual_gate.beta"]);
            _ffnAlpha = load.F32(w[$"{prefix}.post_feedforward_residual_gate.alpha"]);
            _ffnBeta = load.F32(w[$"{prefix}.post_feedforward_residual_gate.beta"]);
        }

        /// <summary>Reads a single-element tensor's value to the host (Gemma-4's optional per-layer output scale).</summary>
        private static unsafe float ReadScalarF32(Tensor t)
        {
            Tensor f32 = EnsureF32(t);
            float v = *(float*)f32.DataPointer;
            if (!ReferenceEquals(f32, t)) f32.Dispose();
            return v;
        }

        /// <summary>Loads the per-layer FFN: the MoE block on MoE layers, the dense gated/non-gated projections otherwise. Gemma-4's <see cref="TransformerConfig.ParallelDenseMoeBranch"/> MoE layers load BOTH — the dense projections back the "shared"/dense branch (reusing the plain <c>ffn_gate</c>/<c>ffn_up</c>/<c>ffn_down</c> tensor names) plus that branch's own post-norm, and the MoE branch's own pre-norm/post-norm/router-input-scale.</summary>
        private void LoadFfn(IReadOnlyDictionary<string, Tensor> w, string prefix, int layerIndex, WeightLoad load)
        {
            bool moeLayer = _cfg.IsMoeLayer(layerIndex);
            bool dualBranch = moeLayer && _cfg.ParallelDenseMoeBranch;
            if (moeLayer)
            {
                _moe = new MoeFeedForward(_cfg.Moe!, _cfg.HiddenSize, _cfg.LowVramQuant);
                ReleaseMoeCopies();
                try
                {
                    _moe.LoadWeights(w, prefix, _ownedMoeCopies ??= []);
                }
                catch
                {
                    ReleaseMoeCopies();
                    throw;
                }
            }
            if (dualBranch)
            {
                _ffnPreNorm2 = load.Norm(w[$"{prefix}.mlp.ffn_pre_norm_2.weight"], addOne: false);
                _ffnPostNorm1 = load.Norm(w[$"{prefix}.mlp.ffn_post_norm_1.weight"], addOne: false);
                _ffnPostNorm2 = load.Norm(w[$"{prefix}.mlp.ffn_post_norm_2.weight"], addOne: false);
                // Pre-bake the router's 1/sqrt(hidden) scale into its per-channel weight so a single RmsNorm(attnOut,
                // this) call reproduces llama.cpp's rms_norm(attn_out) -> scale(1/sqrt(h)) -> mul(gate_inp_s) chain.
                Tensor scale = w[$"{prefix}.mlp.gate_inp_scale.weight"];
                Tensor rawScale = EnsureF32(scale);
                using Tensor? widened = ReferenceEquals(rawScale, scale) ? null : rawScale;
                _moeGateInpScale = load.Own(new Tensor(rawScale.Shape, DType.F32));
                float invSqrtH = 1f / MathF.Sqrt(_cfg.HiddenSize);
                unsafe
                {
                    float* src = (float*)rawScale.DataPointer;
                    float* dst = (float*)_moeGateInpScale.DataPointer;
                    for (long i = 0; i < rawScale.ElementCount; i++) dst[i] = src[i] * invSqrtH;
                }
            }
            if (!moeLayer || dualBranch)
            {
                // Non-gated FFN (GPT-2 / Falcon / Nemotron) has no gate_proj — only up (fc1) and down (fc2).
                if (_cfg.GatedFfn) _gateW = w[$"{prefix}.mlp.gate_proj.weight"];
                _upW = w[$"{prefix}.mlp.up_proj.weight"];
                _downW = w[$"{prefix}.mlp.down_proj.weight"];
                // FFN biases (GPT-2 / Falcon / BLOOM / MPT). Loaded only when present.
                if (_cfg.FfnBias)
                {
                    if (_cfg.GatedFfn && w.TryGetValue($"{prefix}.mlp.gate_proj.bias", out Tensor? gb)) _gateB = load.F32(gb);
                    if (w.TryGetValue($"{prefix}.mlp.up_proj.bias", out Tensor? ub)) _upB = load.F32(ub);
                    if (w.TryGetValue($"{prefix}.mlp.down_proj.bias", out Tensor? db)) _downB = load.F32(db);
                }
                // Fused gate+up dispatch — same rationale/technique as _qkvW (see its doc comment). Dense
                // SwiGLU/GeGLU only (non-gated FFNs have no gate_proj to fuse with); dtype-match guard for the
                // same mixed-quant-scheme edge case.
                if (!_skipProjectionFusion && _cfg.GatedFfn && _gateW is not null && _gateW.DType == _upW!.DType && Fusable(_gateW, _upW))
                {
                    _gateUpW = load.ConcatRows(_gateW, _upW);
                    if (_gateB is not null && _upB is not null)
                        _gateUpB = load.ConcatRows(_gateB, _upB);
                }
            }
        }

        /// <summary>Applies the configured FFN activation to <paramref name="inp"/> into <paramref name="outp"/> (same shape): SiLU (SwiGLU), tanh-GELU (GeGLU/GPT-2-lineage), ReLU, or ReLU² (Nemotron).</summary>
        private void Activate(IBackend backend, Tensor outp, Tensor inp)
        
        {
            GatedFfn.Activate(backend, _cfg.Activation, outp, inp);
        }

        /// <summary>FFN: routes to the dense SwiGLU/GeGLU, the non-gated MLP, or the MoE block. Consumes (disposes) <paramref name="preMlp"/> and returns the FFN output. On a Gemma-4 <see cref="TransformerConfig.ParallelDenseMoeBranch"/> layer this is still the MoE block ONLY (the parallel dense branch is handled separately by <see cref="GemmaMoeFfn"/>, which calls <see cref="DenseFfn"/> directly instead of going through here).</summary>
        private Tensor Mlp(IBackend backend, Tensor preMlp, int n, bool emitQ = false)
        {
            if (_moe is not null)
            {
                Tensor moeOut = _moe.Forward(backend, preMlp, n, null, MoeRowRouters);
                preMlp.Dispose();
                return moeOut;
            }
            return DenseFfn(backend, preMlp, n, emitQ);
        }

        /// <summary>The dense gated (SwiGLU/GeGLU) or non-gated FFN only — never the MoE block. Consumes (disposes) <paramref name="preMlp"/>. Used by <see cref="Mlp"/> for every non-MoE layer, and directly by <see cref="GemmaMoeFfn"/> for Gemma-4's parallel dense/"shared" branch (which has a live <see cref="_moe"/> on the SAME layer, so it cannot go through <see cref="Mlp"/>'s dispatch).</summary>
        private Tensor DenseFfn(IBackend backend, Tensor preMlp, int n, bool emitQ = false)
        {
            // Derived from the loaded weight's own shape, not _cfg.IntermediateSize — Gemma-4's KV-sharing
            // layers use a WIDER FFN than the rest (E2B: 12288 vs 6144), so a single global config value would
            // under/over-allocate the intermediate buffer for those layers regardless of what governs the split.
            // Shape[0] is outDim (matches CudaBackend.LinearImpl's own N = weight.Shape[0] reading).
            TensorShape ff = new(1, n, (int)_upW!.Shape[0]);
            Tensor up = new(ff, DType.F32);
            Tensor comb;
            if (_cfg.GatedFfn)
            {
                // Gated SwiGLU/GeGLU/SiTU: down(act(gate(x)) · up(x)). When the load-time fused gate|up weight
                // exists and the activation is SiLU, GELU-tanh or SiTU, the whole epilogue (2× SliceLastDim +
                // activation + Mul, four kernels and three intermediates) collapses into ONE fused
                // Glu pass over the concatenated projection output.
                bool gluFusable = _gateUpW is not null && _gateW!.Shape[0] == _upW!.Shape[0]
                    && _cfg.Activation is not (ActivationKind.Relu or ActivationKind.ReluSquared or ActivationKind.SwigluOai);
                if (gluFusable)
                {
                    int ffDim = (int)_gateW!.Shape[0];
                    Tensor gateUpOut = new(new TensorShape(1, n, ffDim * 2), DType.F32);
                    Project(backend, gateUpOut, preMlp, _gateUpW!, _gateUpB, _cfg.LowVramQuant);
                    comb = new(ff, DType.F32);
                    GluSpec spec = GatedFfn.GluFor(_cfg.Activation, _cfg.ActivationSituBeta, _cfg.ActivationSituLinearBeta);
                    if (emitQ) backend.GluEmitQ8(comb, gateUpOut, spec);
                    else backend.Glu(comb, gateUpOut, spec);
                    gateUpOut.Dispose();
                    up.Dispose();
                }
                else
                {
                    Tensor gate = new(ff, DType.F32);
                    ProjectGateUp(backend, gate, up, preMlp, n, _cfg.LowVramQuant);
                    if (_skipProjectionFusion && backend.Device.IsCpu && _cfg.Activation == ActivationKind.Silu && _cfg.SwigluLimit <= 0f)
                    {
                        // Keep the fused CPU GLU's sign-aware sigmoid, including its rounding for negative gates.
                        // Both projections are private F32 results, so no packed activation copy is needed.
                        using (gate)
                        using (up)
                        {
                            GluSpec spec = GatedFfn.GluFor(_cfg.Activation, _cfg.ActivationSituBeta, _cfg.ActivationSituLinearBeta);
                            comb = new(ff, DType.F32);
                            float* g = (float*)gate.DataPointer;
                            float* u = (float*)up.DataPointer;
                            float* dst = (float*)comb.DataPointer;
                            for (long i = 0; i < comb.ElementCount; i++)
                                dst[i] = GluReference.Gate(g[i], spec) * GluReference.Value(u[i], spec);
                        }
                    }
                    else
                    {
                        comb = GatedFfn.SwiGlu(backend, _cfg.Activation, gate, up, _cfg.SwigluLimit, _cfg.SwigluAlpha,
                            _cfg.ActivationSituBeta, _cfg.ActivationSituLinearBeta);
                    }
                }
            }
            else
            {
                // Non-gated MLP (GPT-2 / Falcon / BLOOM / MPT / Nemotron): down(act(up(x))).
                Project(backend, up, preMlp, _upW!, _upB, _cfg.LowVramQuant);
                comb = new(ff, DType.F32);
                Activate(backend, comb, up);
                up.Dispose();
            }
            preMlp.Dispose();
            Tensor mlpOut = new(new TensorShape(1, n, _cfg.HiddenSize), DType.F32);
            Project(backend, mlpOut, comb, _downW!, _downB, _cfg.LowVramQuant);
            comb.Dispose();
            return mlpOut;
        }

        /// <summary>Projects gate+up, using the fused <see cref="_gateUpW"/> dispatch when available (one GEMV instead of two), falling back to two separate calls otherwise. Splitting back apart is <see cref="IBackend.SliceLastDim"/> — a real device copy, not a zero-cost view, but tiny relative to the GEMV bandwidth the fusion saves.</summary>
        private void ProjectGateUp(IBackend backend, Tensor gate, Tensor up, Tensor preMlp, int n, bool lowVram)
        {
            if (_gateUpW is not null)
            {
                int nGate = (int)_gateW!.Shape[0], nUp = (int)_upW!.Shape[0];
                Tensor combined = new(new TensorShape(1, n, nGate + nUp), DType.F32);
                Project(backend, combined, preMlp, _gateUpW, _gateUpB, lowVram);
                backend.SliceLastDim(gate, combined, 0);
                backend.SliceLastDim(up, combined, nGate);
                combined.Dispose();
                return;
            }
            Project(backend, gate, preMlp, _gateW!, _gateB, lowVram);
            Project(backend, up, preMlp, _upW!, _upB, lowVram);
        }

        /// <summary>Gemma-4's parallel dense+MoE FFN (only on <see cref="TransformerConfig.ParallelDenseMoeBranch"/> layers): the dense/"shared" branch and the routed-expert branch each read <paramref name="attnOut"/> through their OWN pre-norm, are each normed again after their own FFN, then summed. Neither branch's norm is <see cref="_postFfnNorm"/> — that shared norm is applied by the caller (<see cref="Forward"/>) to the sum. Does not consume <paramref name="attnOut"/> (the caller still needs it for the residual add).</summary>
        private Tensor GemmaMoeFfn(IBackend backend, Tensor attnOut, int n)
        {
            TensorShape flat = new(1, n, _cfg.HiddenSize);

            // Branch 1: dense ("shared") FFN — pre-norm reuses the plain ffn_norm slot (_postNorm), own post-norm.
            Tensor dNorm = new(flat, DType.F32);
            backend.RmsNorm(dNorm, attnOut, _postNorm!, _cfg.RmsNormEps);
            Tensor dOut = DenseFfn(backend, dNorm, n);   // consumes dNorm
            Tensor dNormed = new(flat, DType.F32);
            backend.RmsNorm(dNormed, dOut, _ffnPostNorm1!, _cfg.RmsNormEps);
            dOut.Dispose();

            // Branch 2: routed MoE — its own pre-norm feeds the experts; the router reads a SEPARATELY normalized
            // view of attn_out (RmsNorm against the pre-scaled gate_inp_scale "weight" — see LoadWeights).
            Tensor mIn = new(flat, DType.F32);
            backend.RmsNorm(mIn, attnOut, _ffnPreNorm2!, _cfg.RmsNormEps);
            Tensor routerIn = new(flat, DType.F32);
            backend.RmsNorm(routerIn, attnOut, _moeGateInpScale!, _cfg.RmsNormEps);
            Tensor routerLogits = _moe!.ComputeRouterLogits(backend, routerIn, n);
            routerIn.Dispose();
            Tensor mOut = _moe.Forward(backend, mIn, n, routerLogits);
            routerLogits.Dispose();
            mIn.Dispose();
            Tensor mNormed = new(flat, DType.F32);
            backend.RmsNorm(mNormed, mOut, _ffnPostNorm2!, _cfg.RmsNormEps);
            mOut.Dispose();

            Tensor summed = new(flat, DType.F32);
            backend.Add(summed, dNormed, mNormed);
            dNormed.Dispose(); mNormed.Dispose();
            return summed;
        }

        /// <summary>Gemma-4 per-layer embedding mixing (see <see cref="GenericTransformer.ComputePerLayerInputs"/> for how <paramref name="perLayerInput"/> is built); consumes (disposes) both <paramref name="cur"/> and <paramref name="perLayerInput"/>, returning the mixed result.</summary>
        private Tensor ApplyPerLayerEmbedding(IBackend backend, Tensor cur, Tensor perLayerInput, int n)
        {
            TensorShape flat = new(1, n, _cfg.HiddenSize);
            TensorShape ffShape = new(1, n, _cfg.PerLayerEmbeddingDim);
            Tensor gate = new(ffShape, DType.F32);
            Project(backend, gate, cur, _pleInpGate!, null, _cfg.LowVramQuant);
            Tensor gateAct = new(ffShape, DType.F32);
            backend.Gelu(gateAct, gate);
            gate.Dispose();
            Tensor mixed = new(ffShape, DType.F32);
            backend.Mul(mixed, gateAct, perLayerInput);
            gateAct.Dispose();
            perLayerInput.Dispose();
            Tensor projected = new(flat, DType.F32);
            Project(backend, projected, mixed, _pleProj!, null, _cfg.LowVramQuant);
            mixed.Dispose();
            Tensor projNormed = new(flat, DType.F32);
            backend.RmsNorm(projNormed, projected, _plePostNorm!, _cfg.RmsNormEps);
            projected.Dispose();
            Tensor result = new(flat, DType.F32);
            backend.Add(result, cur, projNormed);
            cur.Dispose(); projNormed.Dispose();
            return result;
        }

        /// <summary>This layer's MoE block; null on a dense layer.</summary>
        public MoeFeedForward? Moe => _moe;

        /// <summary>Installs MXFP4-packed routed experts into this layer's MoE block (see <see cref="MoeFeedForward.LoadPackedExperts"/>).</summary>
        public void LoadPackedExperts(IReadOnlyList<PackedMxfp4Expert> experts)
        {
            if (_moe is null) throw new InvalidOperationException("Packed experts can only be installed on a loaded MoE layer.");
            _moe.LoadPackedExperts(experts);
        }

        /// <summary>This layer's routed experts grouped by projection; none on a dense layer.</summary>
        public IEnumerable<IReadOnlyList<Tensor>> EnumerateExpertGroups() => _moe?.EnumerateExpertGroups() ?? [];

        public IEnumerable<Tensor> EnumerateWeights(bool includeRedundantSplits = true)
        {
            // Partial Q+K fusion is decode-only. Both multi-token prefill and batched decode need the originals.
            bool qkvFused = _qkvW is not null;
            bool gluFused = _gateUpW is not null;
            Tensor?[] primary = [_inNorm, _postNorm, _postAttnNorm, _postFfnNorm, _normBias, _postNormBias, _parFfnNorm, _parFfnNormBias,
                qkvFused ? null : _qW, _qB, qkvFused ? null : _kW, _kB, qkvFused ? null : _vW, _vB, _oW, _oB,
                _qkvW, _qkvB, _qkW, _qkB, _qNorm, _kNorm, _qNormBias, _kNormBias, _sink, _idxQW, _idxKW, _idxQNorm, _idxKNorm, _alibiSlopes, _vNormOnes,
                _kvAProj, _kvANorm, _kvBProj, _qAProj, _qANorm, _qBProj,
                gluFused ? null : _gateW, _gateB, gluFused ? null : _upW, _upB, _gateUpW, _gateUpB, _downW, _downB,
                _pleInpGate, _pleProj, _plePostNorm, _ffnPreNorm2, _ffnPostNorm1, _ffnPostNorm2, _moeGateInpScale,
                _attnGateW, _headNormOnes, _attnAlpha, _attnBeta, _ffnAlpha, _ffnBeta, _postFfnOnes];
            bool splitQkv = qkvFused && !_qkvSplitsAreViews;
            Tensor?[] redundant = [splitQkv ? _qW : null, splitQkv ? _kW : null, splitQkv ? _vW : null,
                gluFused ? _gateW : null, gluFused ? _upW : null];
            foreach (Tensor? t in primary) if (t is not null) yield return t;
            if (_moe is not null) foreach (Tensor t in _moe.EnumerateWeights()) yield return t;
            if (_crossAttn is not null) foreach (Tensor t in _crossAttn.EnumerateWeights()) yield return t;
            if (includeRedundantSplits)
                foreach (Tensor? t in redundant) if (t is not null) yield return t;
        }

        /// <summary>mllama gated cross-attention forward: reads the encoded <paramref name="vision"/> features instead of the causal text K/V; used at the cross-attention layer indices, where the self-attention <see cref="Forward"/> path is bypassed.</summary>
        public Tensor CrossForward(IBackend backend, Tensor hidden, int t, Tensor? vision, int visionLen, MultimodalRope? rope = null,
            Multimodal.CrossKvCache? kvCache = null, int layer = 0)
            => _crossAttn!.Forward(backend, hidden, t, vision, visionLen, rope, kvCache, layer);

        /// <summary>Pre-sublayer norm: for pre-norm models (Llama/Qwen/Gemma) normalizes <paramref name="inp"/> into <paramref name="outp"/>; for post-norm models (OLMo-2) the sublayer reads the raw residual, so this copies through unchanged (the norm applies to the sublayer <i>output</i> instead, via PostSublayer).</summary>
        private void PreSublayer(IBackend backend, Tensor outp, Tensor inp, Tensor? norm, Tensor? bias)
        {
            if (_cfg.NormPlacement == NormPlacement.PostNorm) backend.CopyTo(outp, inp);
            else Normalize(backend, outp, inp, norm!, bias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
        }

        /// <summary>Projects Q/K/V, using the fused <see cref="_qkvW"/> dispatch when available (one GEMV instead of three) — QK-norm, if any, is applied by the caller AFTER this returns. Falls back to three separate calls when there's no fused weight (KV-sharing layers, MLA, the mixed-dtype edge case) or no K/V this layer owns. <paramref name="q"/>/<paramref name="k"/>/<paramref name="v"/> must already be allocated at their target shape by the caller.</summary>
        private void ProjectQkv(IBackend backend, Tensor q, Tensor? k, Tensor? v, Tensor pre, int t, bool hasOwnKv, bool lowVram)
        {
            if (_qkvW is not null && hasOwnKv && k is not null && v is not null)
            {
                int nq = (int)_qW!.Shape[0], nk = (int)_kW!.Shape[0], nv = (int)_vW!.Shape[0];
                Tensor qkvOut = new(new TensorShape(1, t, nq + nk + nv), DType.F32);
                Project(backend, qkvOut, pre, _qkvW, _qkvB, lowVram);
                backend.SliceLastDim(q, qkvOut, 0);
                backend.SliceLastDim(k, qkvOut, nq);
                backend.SliceLastDim(v, qkvOut, nq + nk);
                qkvOut.Dispose();
                return;
            }
            if (_qkW is not null && hasOwnKv && k is not null && v is not null && t == 1)
            {
                // Partial fusion (mixed-dtype v): one [q|k] GEMV, v projects separately. DECODE ONLY (t=1):
                // the fusion's entire win is per-launch overhead, which prefill's single big GEMM already
                // amortizes — and fusing prefill would change the cuBLAS GEMM shape (one [q|k] GEMM instead
                // of two), shifting prefill numerics at float-rounding level. The decode GEMV is bit-exact
                // row-for-row (row-independent kernel), so t=1 fusion preserves outputs exactly.
                int nq = (int)_qW!.Shape[0], nk = (int)_kW!.Shape[0];
                Tensor qkOut = new(new TensorShape(1, t, nq + nk), DType.F32);
                Project(backend, qkOut, pre, _qkW, _qkB, lowVram);
                backend.SliceLastDim(q, qkOut, 0);
                backend.SliceLastDim(k, qkOut, nq);
                qkOut.Dispose();
                Project(backend, v, pre, _vW!, _vB, lowVram);
                return;
            }
            Project(backend, q, pre, _qW!, _qB, lowVram);
            if (hasOwnKv && k is not null && v is not null)
            {
                Project(backend, k, pre, _kW!, _kB, lowVram);
                Project(backend, v, pre, _vW!, _vB, lowVram);
            }
        }

        /// <summary>MiniMax sparse attention: projects, norms and rotates the index queries and keys of <paramref name="pre"/>, extends the sequence's index keys, and returns the per-head block-selection bias for this step's attention. The caller disposes it.</summary>
        private Tensor SelectBlocks(IBackend backend, Tensor pre, int t, int posStart, IKvCache cache, int layerIndex, Tensor cos, Tensor sin)
        {
            IndexerConfig index = _cfg.Indexer!;
            int rotary = _cfg.RotaryDimFor(layerIndex);
            Tensor qRaw = new(new TensorShape(1, t, index.Heads, index.KeyLength), DType.F32);
            Project(backend, qRaw, pre, _idxQW!, null, _cfg.LowVramQuant);
            Tensor qNormed = new(qRaw.Shape, DType.F32);
            backend.RmsNorm(qNormed, qRaw, _idxQNorm!, _cfg.RmsNormEps);
            qRaw.Dispose();
            backend.Rotary(RotaryCall.TokenMajor(qNormed, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, rotary));
            Tensor kRaw = new(new TensorShape(1, t, 1, index.KeyLength), DType.F32);
            Project(backend, kRaw, pre, _idxKW!, null, _cfg.LowVramQuant);
            Tensor kNormed = new(kRaw.Shape, DType.F32);
            backend.RmsNorm(kNormed, kRaw, _idxKNorm!, _cfg.RmsNormEps);
            kRaw.Dispose();
            backend.Rotary(RotaryCall.TokenMajor(kNormed, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, rotary));
            try
            {
                SparseBlockIndexer.RequireBiasFits(_cfg.NumHeads, t, posStart + t);
                ReadOnlySpan<float> keys = SparseBlockIndexer.AppendKeys(cache, layerIndex, posStart, kNormed.AsReadOnlySpan<float>(), index.KeyLength);
                return SparseBlockIndexer.BuildBias(qNormed.AsReadOnlySpan<float>(), keys, t, posStart, _cfg.NumHeads, index);
            }
            finally
            {
                qNormed.Dispose();
                kNormed.Dispose();
            }
        }

        public Tensor Forward(IBackend backend, Tensor hidden, int t, int posStart,
            IKvCache cache, int layerIndex, Tensor cos, Tensor sin, Tensor? perLayerInput = null)
        {
            int h = _cfg.HiddenSize;
            int hq = _cfg.NumHeads;
            int hkv = _cfg.NumKvHeads;
            int d = _cfg.HeadDimFor(layerIndex);   // Gemma-4: local/SWA layers use a narrower head dim than global
            TensorShape flat = new(1, t, h);

            Tensor pre = new(flat, DType.F32);
            PreSublayer(backend, pre, hidden, _inNorm, _normBias);

            // Q/K/V projections written straight into head layout [1, T, heads, D] (Linear derives N from the
            // weight, not the output rank, so the byte-identical reshape is free and stays resident). For OLMoE's
            // whole-vector Q/K norm the projection output is shaped [1, T, QDim] so the following RMSNorm reduces
            // over the full vector (RmsNorm reduces over the input's last dim).
            // Gemma-4 KV-sharing layers (see KvSharedFromLayer) have no k/v of their own — k/v stay null and the
            // layer reads an earlier donor layer's already-populated cache slot below instead.
            bool hasOwnKv = _cfg.HasOwnKv(layerIndex);
            bool fullNorm = _cfg.QkNorm && _cfg.QkNormFullDim;
            Tensor q = new(fullNorm ? new TensorShape(1, t, _cfg.QDim) : new TensorShape(1, t, hq, d), DType.F32);
            Tensor? k = null, v = null;
            if (hasOwnKv)
            {
                k = new(fullNorm ? new TensorShape(1, t, _cfg.KvDim) : new TensorShape(1, t, hkv, d), DType.F32);
                v = new(new TensorShape(1, t, hkv, d), DType.F32);
            }
            ProjectQkv(backend, q, k, v, pre, t, hasOwnKv, _cfg.LowVramQuant);
            Tensor? gate = ProjectAttnGate(backend, pre, t);
            Tensor? blockBias = _idxQW is null ? null : SelectBlocks(backend, pre, t, posStart, cache, layerIndex, cos, sin);
            if (!_cfg.ParallelResidual) pre.Dispose();   // parallel residual reuses `pre` for the FFN below

            // Gemma-4: weightless RMSNorm on V (v / rms(v), no learned scale — the "weight" is a constant ones
            // vector materialized at load time). Every other architecture skips this (_vNormOnes is null).
            if (_cfg.VNorm && v is not null)
            {
                Tensor vN = new(v.Shape, DType.F32);
                backend.RmsNorm(vN, v, _vNormOnes!, _cfg.RmsNormEps);
                v.Dispose();
                v = vN;
            }

            // Q/K RMSNorm before RoPE: per-head over head_dim (Qwen3, q is [1,T,Hq,D]) or whole-vector over QDim
            // (OLMoE, q is [1,T,QDim]) — same call, the input's last dim sets the reduction width. Output is
            // always head-shaped for RoPE. k may be null (Gemma-4 KV-sharing layer) — nothing to normalize then.
            if (_cfg.QkNorm)
            {
                Tensor qN = new(new TensorShape(1, t, hq, d), DType.F32);
                if (_cfg.UseLayerNorm) backend.LayerNorm(qN, q, _qNorm!, _qNormBias!, _cfg.RmsNormEps);   // StableLM: q/k LayerNorm (with optional bias), not RMSNorm
                else backend.RmsNorm(qN, q, _qNorm!, _cfg.RmsNormEps);
                q.Dispose();
                q = qN;
                if (k is not null)
                {
                    Tensor kN = new(new TensorShape(1, t, hkv, d), DType.F32);
                    if (_cfg.UseLayerNorm) backend.LayerNorm(kN, k, _kNorm!, _kNormBias!, _cfg.RmsNormEps);
                    else backend.RmsNorm(kN, k, _kNorm!, _cfg.RmsNormEps);
                    k.Dispose();
                    k = kN;
                }
            }

            // ALiBi / absolute-position models use no RoPE (bias added in attention / positions added to embeds);
            // Cohere2's global (full-attention) layers also skip RoPE; all other layers/models rope.
            if (_cfg.AlibiMaxBias <= 0f && !_cfg.AbsolutePositionEmbeddings && !(_cfg.NoRopeOnGlobalLayers && _cfg.IsGlobalLayer(layerIndex)))
            {
                if (_cfg.Rope == RopeStyle.Interleaved)
                {
                    int rotaryI = _cfg.RotaryDimFor(layerIndex);
                    backend.Rotary(RotaryCall.TokenMajor(q, cos, sin, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, rotaryI));
                    if (k is not null) backend.Rotary(RotaryCall.TokenMajor(k, cos, sin, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, rotaryI));
                }
                else
                {
                    int rotary = _cfg.RotaryDimFor(layerIndex);
                    backend.Rotary(RotaryCall.TokenMajor(q, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, rotary));
                    if (k is not null) backend.Rotary(RotaryCall.TokenMajor(k, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, rotary));
                }
            }

            // Local (sliding-window) layers attend only the most recent SlidingWindow keys; global layers attend
            // the full causal prefix (window 0). No-op for non-SWA models.
            int window = _cfg.SlidingWindow > 0 && !_cfg.IsGlobalLayer(layerIndex) ? _cfg.SlidingWindow : 0;
            // k == null is a Gemma-4 KV-sharing layer: it reads its donor's slot, written earlier this forward.
            Tensor attn = _attn!.AttendOverKv(backend, q, k, v, cache, layerIndex, hasOwnKv ? layerIndex : _cfg.KvDonorLayer(layerIndex),
                new KvAttentionCall
                {
                    KvLength = posStart + t, QueryOffset = posStart, SlidingWindow = window, Softcap = _cfg.AttnLogitSoftcap,
                    Sinks = _sink, AlibiSlopes = _alibiSlopes, Bias = blockBias, Bidirectional = _cfg.Bidirectional, Numerics = _cfg.AttentionNumerics,
                });
            blockBias?.Dispose();
            attn = NormHeads(backend, attn);

            // hq*d (not _cfg.QDim, which is the GLOBAL head dim) — Gemma-4 local/SWA layers project to a
            // narrower width than global layers, and _oW's own shape (loaded from the checkpoint) already
            // matches whichever width this specific layer actually uses.
            Tensor attnFlat = _attn.MergeHeads(backend, attn, new TensorShape(1, t, hq * d));
            attnFlat = GateAttention(backend, attnFlat, gate);
            Tensor attnOut = new(flat, DType.F32);
            Project(backend, attnOut, attnFlat, _oW!, _oB, _cfg.LowVramQuant);
            attnFlat.Dispose();

            if (_cfg.ParallelResidual)
            {
                // Cohere / GPT-NeoX: attention and the FFN both read the same normed `pre`; their outputs are
                // summed into the residual once. No post-attn norm, no intermediate residual, no pre-FFN norm.
                attnOut = PostSublayer(backend, attnOut, null, flat);   // applies the residual multiplier if any
                Tensor? ffnNormed = null;
                if (_parFfnNorm is not null)   // GPT-NeoX: FFN reads its own norm of the raw residual, not `pre`
                {
                    ffnNormed = new(flat, DType.F32);
                    Normalize(backend, ffnNormed, hidden, _parFfnNorm, _parFfnNormBias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
                }
                Tensor mlpPar = Mlp(backend, ffnNormed ?? pre, t);      // consumes `pre` (Cohere) or its own norm (NeoX)
                ffnNormed?.Dispose();
                mlpPar = PostSublayer(backend, mlpPar, null, flat);
                Tensor sum1 = new(flat, DType.F32);
                backend.Add(sum1, hidden, attnOut);
                Tensor parResult = new(flat, DType.F32);
                backend.Add(parResult, sum1, mlpPar);
                attnOut.Dispose(); mlpPar.Dispose(); sum1.Dispose();
                return parResult;
            }

            attnOut = PostSublayer(backend, attnOut, _postAttnNorm, flat);   // Gemma post-attn norm (pre-residual)
            Tensor afterAttn = ResidualJoin(backend, hidden, attnOut, _attnAlpha, _attnBeta, flat);
            attnOut.Dispose();

            Tensor mlpOut;
            if (_ffnPreNorm2 is not null)   // Gemma-4 parallel dense+MoE branch (26B-A4B MoE layers only)
            {
                mlpOut = GemmaMoeFfn(backend, afterAttn, t);
            }
            else
            {
                Tensor preMlp = new(flat, DType.F32);
                PreSublayer(backend, preMlp, afterAttn, _postNorm, _postNormBias);
                mlpOut = Mlp(backend, preMlp, t);
            }

            mlpOut = PostSublayer(backend, mlpOut, _postFfnNorm, flat, _postFfnOnes);   // Gemma post-FFN norm (pre-residual)
            Tensor result = ResidualJoin(backend, afterAttn, mlpOut, _ffnAlpha, _ffnBeta, flat);
            afterAttn.Dispose(); mlpOut.Dispose();

            if (perLayerInput is not null) result = ApplyPerLayerEmbedding(backend, result, perLayerInput, t);
            if (_outScale is float os) backend.Scale(result, result, os);
            return result;
        }

        /// <summary>Single-token decode step for CUDA-graph capture/replay: identical math to <see cref="Forward"/> (t=1, non-parallel-residual, pre-norm path) but RoPE/KV-append/attention read their position from a device buffer instead of host ints, so the whole layer is graph-capturable.</summary>
        /// <remarks>Caller (<see cref="GenericTransformer"/>'s graph-decode eligibility check) guarantees this layer has none of the config this doesn't handle (MLA, MoE, cross-attention, sliding window, softcap, sink, ALiBi, parallel residual, sandwich norm) — this method does not re-check, it assumes the plain GQA/RoPE decoder shape.</remarks>
        public Tensor ForwardGraphStep(IBackend backend, Tensor hidden, IKvCache cache, int layerIndex,
            Tensor cosTable, Tensor sinTable, ulong devicePos, Tensor? perLayerInput = null)
            => ForwardGraphStep(backend, hidden, null, deferOut: false, out _, cache, layerIndex, cosTable, sinTable, devicePos,
                perLayerInput)!;

        /// <summary>True when this layer's output residual add can be deferred into the next layer's input norm
        /// (<see cref="ForwardGraphStep(IBackend, Tensor?, GraphResidual?, bool, out GraphResidual?, IKvCache, int, Tensor, Tensor, ulong, Tensor?)"/>):
        /// a plain add (no post-FFN norm, residual multiplier, per-layer embedding or output scale).</summary>
        internal bool CanDeferGraphResidual(bool hasPerLayerInput) =>
            _postFfnNorm is null && _cfg.ResidualMultiplier == 1f && !hasPerLayerInput && _outScale is null;

        /// <summary>True when this layer's input norm can absorb the previous layer's deferred residual add: a plain pre-norm RMSNorm.</summary>
        internal bool CanTakeGraphResidual =>
            _cfg.NormPlacement == NormPlacement.PreNorm && !_cfg.UseLayerNorm && _normBias is null && _inNorm is not null;

        /// <summary>Graph-decode layer step with residual folding. When <paramref name="residIn"/> is given, <paramref name="hidden"/> is null and the
        /// layer's input is <c>residIn.A + residIn.Delta</c> (or plus the MoE combine), computed inside the input norm's launch. When
        /// <paramref name="deferOut"/> is true (caller checked <see cref="CanDeferGraphResidual"/>), the final residual add is NOT run: the
        /// method returns null and hands the two terms back in <paramref name="residOut"/> for the next layer (or the final norm) to fold.</summary>
        internal Tensor? ForwardGraphStep(IBackend backend, Tensor? hidden, GraphResidual? residIn, bool deferOut, out GraphResidual? residOut,
            IKvCache cache, int layerIndex, Tensor cosTable, Tensor sinTable, ulong devicePos, Tensor? perLayerInput)
        {
            const int t = 1;
            residOut = null;
            int h = _cfg.HiddenSize;
            int hq = _cfg.NumHeads;
            int hkv = _cfg.NumKvHeads;
            int d = _cfg.HeadDimFor(layerIndex);        // Gemma-4: local/SWA layers are narrower than global
            int rotaryDim = _cfg.RotaryDimFor(layerIndex);
            TensorShape flat = new(1, t, h);

            Tensor pre = new(flat, DType.F32);
            Tensor? ownHidden = null;   // the residual materialized by a folded input norm; this method owns it
            if (residIn is { } rin)
            {
                // Folded residual: the previous layer's FFN output joins the residual inside this norm's launch.
                ownHidden = new(flat, DType.F32);
                if (rin.Moe is { } m)
                    backend.MoeCombineAddRmsNormEmitQ8(ownHidden, pre, rin.A, m.SlotOut, m.TopkWeight, m.Shared, m.SharedGate, m.TopK,
                        _inNorm!, _cfg.RmsNormEps);
                else
                    backend.AddRmsNormEmitQ8(ownHidden, pre, rin.A, rin.Delta!, _inNorm!, _cfg.RmsNormEps);
                rin.Dispose();
                hidden = ownHidden;
            }
            // Quantize-at-producer: the plain-RMS pre-attn norm feeds the QKV GEMV directly, so emit its
            // Q8_1 sidecar in the same launch (identical output bytes; the GEMV skips its quantize).
            else if (_cfg.NormPlacement == NormPlacement.PreNorm && !_cfg.UseLayerNorm && _normBias is null)
                backend.RmsNormEmitQ8(pre, hidden!, _inNorm!, _cfg.RmsNormEps);
            else
                PreSublayer(backend, pre, hidden!, _inNorm, _normBias);

            // t=1 makes [1,1,heads,d] and [1,heads,1,d] byte-identical contiguous layouts, so q/k/v are
            // allocated DIRECTLY in the head-major shape attention and KV-append expect — the four per-layer
            // Permute0213 copies the eager path needs (and their intermediates' alloc/free graph nodes) do
            // not exist on this path. Every producer/consumer between projection and attention is layout-
            // agnostic at t=1: Linear/SliceLastDim size by element count, per-head Q/K-norm reduces over the
            // last dim (d either way), the decode RoPE kernel derives heads from elementCount/headDim, and
            // KvCacheAppendDev reads tNew from Shape[2] (1 in both layouts).
            bool fullNorm = _cfg.QkNorm && _cfg.QkNormFullDim;
            bool interleaved = _cfg.Rope == RopeStyle.Interleaved;
            RotaryPairing pairing = interleaved ? RotaryPairing.Interleaved : RotaryPairing.RotateHalf;
            // Interleaved decode tables carry identity rows past the rotated pairs, so the epilogue rotates the whole head.
            int rotaryWidth = interleaved ? 0 : rotaryDim;
            // Gemma-4 KV-sharing: shared layers (no k/v of their own) attend an earlier donor layer's
            // cache — the donor ran earlier in this same captured step, so its cache tensors are the same
            // device buffers the capture already references. Donor pairing preserves the head dim.
            bool hasOwnKv = _cfg.HasOwnKv(layerIndex);
            int kvLayer = hasOwnKv ? layerIndex : _cfg.KvDonorLayer(layerIndex);
            Tensor kFull = cache.KeyPrefix(kvLayer);
            Tensor vFull = cache.ValuePrefix(kvLayer);
            Tensor q;
            if (!hasOwnKv)
            {
                // Q-only path (mirrors eager): project q, per-head q-norm, rope in place — no scatter.
                q = new(new TensorShape(1, hq, t, d), DType.F32);
                Project(backend, q, pre, _qW!, _qB, _cfg.LowVramQuant);
                pre.Dispose();
                if (_cfg.QkNorm)
                {
                    Tensor qN = new(new TensorShape(1, hq, t, d), DType.F32);
                    if (_cfg.UseLayerNorm) backend.LayerNorm(qN, q, _qNorm!, _qNormBias!, _cfg.RmsNormEps);
                    else backend.RmsNorm(qN, q, _qNorm!, _cfg.RmsNormEps);
                    q.Dispose();
                    q = qN;
                }
                backend.Rotary(RotaryCall.DecodeStep(q, cosTable, sinTable, rotaryDim, interleaved, devicePos));
            }
            else if (!_cfg.VNorm && (!_cfg.QkNorm || !_cfg.UseLayerNorm) && (_qkvW is not null || _qkW is not null)
                && (!fullNorm || (_qNorm!.ElementCount == (long)hq * d && _kNorm!.ElementCount == (long)hkv * d)))
            {
                // The projection output feeds the decode epilogue as packed: q, k, v cut from [q|k|v] or from [q|k] plus
                // v's own projection, the RMS QK-norm (per head for Qwen3/Gemma-3, full width for OLMoE) applied inside,
                // then the rotation and the K/V scatter. LayerNorm QK-norm (StableLM) and V-norm (Gemma-4) take the
                // composed path below, where the norms run before the call.
                int nq = (int)_qW!.Shape[0], nk = (int)_kW!.Shape[0];
                q = new(new TensorShape(1, hq, t, d), DType.F32);
                QkvNormKind norm = !_cfg.QkNorm ? QkvNormKind.None : fullNorm ? QkvNormKind.FullWidth : QkvNormKind.PerHead;
                Tensor packed;
                Tensor? vOwn = null;
                QkvDecodeCall call;
                if (_qkvW is not null)
                {
                    int nv = (int)_vW!.Shape[0];
                    packed = new(new TensorShape(1, t, nq + nk + nv), DType.F32);
                    Project(backend, packed, pre, _qkvW, _qkvB, _cfg.LowVramQuant);
                    call = QkvDecodeCall.Fused(q, kFull, vFull, packed, hq, hkv, d, cosTable, sinTable, rotaryWidth, pairing, devicePos);
                }
                else
                {
                    packed = new(new TensorShape(1, t, nq + nk), DType.F32);
                    Project(backend, packed, pre, _qkW!, _qkB, _cfg.LowVramQuant);
                    vOwn = new(new TensorShape(1, hkv, t, d), DType.F32);
                    Project(backend, vOwn, pre, _vW!, _vB, _cfg.LowVramQuant);
                    call = QkvDecodeCall.QkPlusV(q, kFull, vFull, packed, vOwn, hq, hkv, d, cosTable, sinTable, rotaryWidth, pairing, devicePos);
                }
                pre.Dispose();
                if (norm != QkvNormKind.None) call = call.WithNorm(norm, _qNorm!, _kNorm!, _cfg.RmsNormEps);
                backend.QkvDecodeEpilogue(in call);
                packed.Dispose();
                vOwn?.Dispose();
            }
            else
            {
                q = new(fullNorm ? new TensorShape(1, t, _cfg.QDim) : new TensorShape(1, hq, t, d), DType.F32);
                Tensor k = new(fullNorm ? new TensorShape(1, t, _cfg.KvDim) : new TensorShape(1, hkv, t, d), DType.F32);
                Tensor v = new(new TensorShape(1, hkv, t, d), DType.F32);
                ProjectQkv(backend, q, k, v, pre, t, hasOwnKv: true, _cfg.LowVramQuant);
                pre.Dispose();

                // Gemma-4 weightless V RMSNorm (v / rms(v), constant-ones weight) — mirrors eager Forward.
                if (_cfg.VNorm)
                {
                    Tensor vN = new(v.Shape, DType.F32);
                    backend.RmsNorm(vN, v, _vNormOnes!, _cfg.RmsNormEps);
                    v.Dispose();
                    v = vN;
                }

                if (_cfg.QkNorm)
                {
                    Tensor qN = new(new TensorShape(1, hq, t, d), DType.F32);
                    Tensor kN = new(new TensorShape(1, hkv, t, d), DType.F32);
                    if (_cfg.UseLayerNorm)
                    {
                        backend.LayerNorm(qN, q, _qNorm!, _qNormBias!, _cfg.RmsNormEps);
                        backend.LayerNorm(kN, k, _kNorm!, _kNormBias!, _cfg.RmsNormEps);
                    }
                    else
                    {
                        backend.RmsNorm(qN, q, _qNorm!, _cfg.RmsNormEps);
                        backend.RmsNorm(kN, k, _kNorm!, _cfg.RmsNormEps);
                    }
                    q.Dispose(); k.Dispose();
                    q = qN; k = kN;
                }

                // The separate-source form of the epilogue: rotate q into qRoped, rotate k into the cache, copy v into the cache.
                Tensor qRoped = new(new TensorShape(1, hq, t, d), DType.F32);
                backend.QkvDecodeEpilogue(QkvDecodeCall.Separate(qRoped, kFull, vFull, q, k, v, hq, hkv, d, cosTable, sinTable, rotaryWidth, pairing, devicePos));
                q.Dispose(); k.Dispose(); v.Dispose();
                q = qRoped;
            }

            // Local (sliding-window) layers attend only the most recent SlidingWindow keys — same per-layer
            // selection as the eager path; the window and soft-cap are constants baked into the captured graph.
            int window = _cfg.SlidingWindow > 0 && !_cfg.IsGlobalLayer(layerIndex) ? _cfg.SlidingWindow : 0;
            Tensor attn = _attn!.AttendDevice(backend, q, kFull, vFull, devicePos,
                new KvAttentionCall { SlidingWindow = window, Softcap = _cfg.AttnLogitSoftcap });

            Tensor attnOut = new(flat, DType.F32);
            Project(backend, attnOut, attn, _oW!, _oB, _cfg.LowVramQuant);
            attn.Dispose();

            bool plainPreNorm = _cfg.NormPlacement == NormPlacement.PreNorm && !_cfg.UseLayerNorm
                && _postNormBias is null && _postNorm is not null && _cfg.ResidualMultiplier == 1f;
            bool sandwichFusion = EngineKnobs.SandwichFusion.Value;   // kill-switch
            Tensor afterAttn = new(flat, DType.F32);
            Tensor preMlp = new(flat, DType.F32);
            // Sandwich layers (Gemma-2/3, GLM-4): post-attn norm + residual add + pre-FFN norm collapse
            // into ONE launch (bit-identical reductions/expressions — see lm_norm_add_rmsnorm_q8_1_f32);
            // plain pre-norm layers keep the fused add+RMSNorm; LayerNorm/biased/post-norm keep the
            // composed sequence.
            if (plainPreNorm && _postAttnNorm is not null && sandwichFusion)
            {
                backend.NormAddRmsNormEmitQ8(afterAttn, preMlp, hidden!, attnOut, _postAttnNorm, _postNorm!, _cfg.RmsNormEps);
            }
            else if (plainPreNorm && _postAttnNorm is null)
            {
                backend.AddRmsNormEmitQ8(afterAttn, preMlp, hidden!, attnOut, _postNorm!, _cfg.RmsNormEps);
            }
            else
            {
                attnOut = PostSublayer(backend, attnOut, _postAttnNorm, flat);
                backend.Add(afterAttn, hidden!, attnOut);
                PreSublayer(backend, preMlp, afterAttn, _postNorm, _postNormBias);
            }
            attnOut.Dispose();
            ownHidden?.Dispose();   // folded residual: consumed by the post-attention add above
            if (deferOut)
            {
                // Residual folding: hand (afterAttn, FFN output) to the next layer's input norm instead of adding here. An MoE
                // layer on the device-routed path also defers its combine, so the next norm's launch does all three.
                MoeCombineParts? parts = _moe?.TryForwardDeferred(backend, preMlp);
                if (parts is not null)
                {
                    preMlp.Dispose();
                    residOut = new GraphResidual(afterAttn, null, parts);
                }
                else
                {
                    residOut = new GraphResidual(afterAttn, Mlp(backend, preMlp, t, emitQ: true), null);
                }
                return null;
            }
            Tensor mlpOut = Mlp(backend, preMlp, t, emitQ: true);

            Tensor result = new(flat, DType.F32);
            // Same collapse for the post-FFN norm + final residual add (2 launches -> 1).
            if (_postFfnNorm is not null && _cfg.ResidualMultiplier == 1f && sandwichFusion)
            {
                backend.RmsNormAdd(result, afterAttn, mlpOut, _postFfnNorm, _cfg.RmsNormEps);
            }
            else
            {
                mlpOut = PostSublayer(backend, mlpOut, _postFfnNorm, flat);
                backend.Add(result, afterAttn, mlpOut);
            }
            afterAttn.Dispose(); mlpOut.Dispose();
            // Gemma-4: mix in this layer's per-layer embedding and apply the learned output scale —
            // identical ops and order to the eager Forward's tail.
            if (perLayerInput is not null) result = ApplyPerLayerEmbedding(backend, result, perLayerInput, t);
            if (_outScale is float os) backend.Scale(result, result, os);
            return result;
        }

        /// <summary>Two-stream (B=2, shared-position) variant of <see cref="ForwardGraphStep"/> for CSM/HeartMuLa's CFG decode: the two rows of <paramref name="hidden"/> <c>[1,2,H]</c> are one decode token per stream at the SAME absolute position (one shared <paramref name="devicePos"/>), each stream appending into its own KV cache.</summary>
        /// <remarks>The heavy batched parts (norms, QKV/o-proj/FFN projections) run ONCE over both rows — each weight matrix streams from HBM once per frame instead of twice, the entire win of the CFG-batched path — while RoPE+KV-scatter and attention run per row against that row's cache. Copy-adapted from <see cref="ForwardGraphStep"/> rather than parameterizing it, since the text-LLM fleet replays that method's captured graphs and it must stay bit-identical. Caller guarantees <see cref="GenericTransformer.SupportsDualGraphDecode"/>.</remarks>
        public Tensor ForwardGraphStepDual(IBackend backend, Tensor hidden, IKvCache cacheA, IKvCache cacheB,
            int layerIndex, Tensor cosTable, Tensor sinTable, ulong devicePos)
        {
            const int b = 2;
            int h = _cfg.HiddenSize;
            int hq = _cfg.NumHeads;
            int hkv = _cfg.NumKvHeads;
            int d = _cfg.HeadDim;
            int rotaryDim = _cfg.RotaryDim;
            bool interleaved = _cfg.Rope == RopeStyle.Interleaved;
            RotaryPairing pairing = interleaved ? RotaryPairing.Interleaved : RotaryPairing.RotateHalf;
            // Interleaved decode tables carry identity rows past the rotated pairs, so the epilogue rotates the whole head.
            int rotaryWidth = interleaved ? 0 : rotaryDim;
            TensorShape flat = new(1, b, h);

            // Rows=2 → the Q8-sidecar emit self-disables inside RmsNormEmitQ8/AddRmsNormEmitQ8/GluEmitQ8
            // (falls back to the plain fused kernels); the M=2 GEMVs quantize their own activations instead.
            Tensor pre = new(flat, DType.F32);
            PreSublayer(backend, pre, hidden, _inNorm, _normBias);

            // Row s's [heads, d] block of a token-major [1, b, heads, d] projection is contiguous — byte-identical
            // to the head-major [1, heads, 1, d] single-token layout the scatter/attention kernels expect — so a
            // row slice feeds them directly. The row offsets are capture CONSTANTS (row 0 = stream A, row 1 =
            // stream B on every frame); only the shared devicePos varies per replay.
            IKvCache[] caches = [cacheA, cacheB];
            Tensor[] qRows = new Tensor[b];
            if (!_cfg.QkNorm && _qkvW is not null)
            {
                // Fused-QKV path: one M=2 GEMV over the concatenated [q|k|v] weight, then per row the same
                // rope-q + rope-k-into-cache + copy-v-into-cache kernel the B=1 graph step uses.
                int nq = (int)_qW!.Shape[0], nk = (int)_kW!.Shape[0], nv = (int)_vW!.Shape[0];
                Tensor qkvOut = new(new TensorShape(1, b, nq + nk + nv), DType.F32);
                Project(backend, qkvOut, pre, _qkvW, _qkvB, _cfg.LowVramQuant);
                pre.Dispose();
                for (int s = 0; s < b; s++)
                {
                    Tensor qkvRow = new(new TensorShape(1, 1, nq + nk + nv), DType.F32);
                    backend.SliceRows(qkvRow, qkvOut, s);
                    Tensor qRow = new(new TensorShape(1, hq, 1, d), DType.F32);
                    backend.QkvDecodeEpilogue(QkvDecodeCall.Fused(qRow, caches[s].KeyPrefix(layerIndex), caches[s].ValuePrefix(layerIndex),
                        qkvRow, hq, hkv, d, cosTable, sinTable, rotaryWidth, pairing, devicePos));
                    qkvRow.Dispose();
                    qRows[s] = qRow;
                }
                qkvOut.Dispose();
            }
            else
            {
                // Composed path (separate/mixed-dtype projections, optional per-head RMS QK-norm): batched
                // projections + norms, then the separate-source rope+scatter kernel per row.
                Tensor q = new(new TensorShape(1, b, hq, d), DType.F32);
                Tensor k = new(new TensorShape(1, b, hkv, d), DType.F32);
                Tensor v = new(new TensorShape(1, b, hkv, d), DType.F32);
                ProjectQkv(backend, q, k, v, pre, b, hasOwnKv: true, _cfg.LowVramQuant);
                pre.Dispose();
                if (_cfg.QkNorm)
                {
                    Tensor qN = new(new TensorShape(1, b, hq, d), DType.F32);
                    Tensor kN = new(new TensorShape(1, b, hkv, d), DType.F32);
                    backend.RmsNorm(qN, q, _qNorm!, _cfg.RmsNormEps);
                    backend.RmsNorm(kN, k, _kNorm!, _cfg.RmsNormEps);
                    q.Dispose(); k.Dispose();
                    q = qN; k = kN;
                }
                for (int s = 0; s < b; s++)
                {
                    Tensor qIn = new(new TensorShape(1, hq, 1, d), DType.F32);
                    Tensor kRow = new(new TensorShape(1, hkv, 1, d), DType.F32);
                    Tensor vRow = new(new TensorShape(1, hkv, 1, d), DType.F32);
                    backend.SliceRows(qIn, q, s * hq);
                    backend.SliceRows(kRow, k, s * hkv);
                    backend.SliceRows(vRow, v, s * hkv);
                    Tensor qRow = new(new TensorShape(1, hq, 1, d), DType.F32);
                    backend.QkvDecodeEpilogue(QkvDecodeCall.Separate(qRow, caches[s].KeyPrefix(layerIndex), caches[s].ValuePrefix(layerIndex),
                        qIn, kRow, vRow, hq, hkv, d, cosTable, sinTable, rotaryWidth, pairing, devicePos));
                    qIn.Dispose(); kRow.Dispose(); vRow.Dispose();
                    qRows[s] = qRow;
                }
                q.Dispose(); k.Dispose(); v.Dispose();
            }

            // Attention per row (each token attends only its own stream's prefix; ~1.4 ms/frame — the GEMV
            // batching above is where the win lives). Head-major like the Q rows: FlashAttention requires
            // output.Shape to EQUAL Q's and CudaBackend enforces it (a token-major [1,1,hq,d] segment threw on
            // every CUDA dual-graph step, invisible on CpuBackend, which does not validate). At Tq=1 the two
            // layouts are byte-identical, so the segments still concatenate — along dim 0 now — into the
            // token-major o_proj input.
            int window = _cfg.SlidingWindow > 0 && !_cfg.IsGlobalLayer(layerIndex) ? _cfg.SlidingWindow : 0;
            KvAttentionCall attention = new() { SlidingWindow = window, Softcap = _cfg.AttnLogitSoftcap };
            Tensor[] segs = new Tensor[b];
            for (int s = 0; s < b; s++)
                segs[s] = _attn!.AttendDevice(backend, qRows[s], caches[s].KeyPrefix(layerIndex), caches[s].ValuePrefix(layerIndex), devicePos, in attention);
            Tensor attnConcat = new(new TensorShape(b, hq, 1, d), DType.F32);
            backend.Concat(attnConcat, segs, dim: 0);
            foreach (Tensor seg in segs) seg.Dispose();

            Tensor attnOut = new(flat, DType.F32);
            Project(backend, attnOut, attnConcat, _oW!, _oB, _cfg.LowVramQuant);
            attnConcat.Dispose();

            // Residual/norm tail: identical op sequence to ForwardGraphStep, just over 2 rows.
            bool plainPreNorm = _cfg.NormPlacement == NormPlacement.PreNorm && !_cfg.UseLayerNorm
                && _postNormBias is null && _postNorm is not null && _cfg.ResidualMultiplier == 1f;
            bool sandwichFusion = EngineKnobs.SandwichFusion.Value;   // kill-switch
            Tensor afterAttn = new(flat, DType.F32);
            Tensor preMlp = new(flat, DType.F32);
            if (plainPreNorm && _postAttnNorm is not null && sandwichFusion)
            {
                backend.NormAddRmsNormEmitQ8(afterAttn, preMlp, hidden, attnOut, _postAttnNorm, _postNorm!, _cfg.RmsNormEps);
            }
            else if (plainPreNorm && _postAttnNorm is null)
            {
                backend.AddRmsNormEmitQ8(afterAttn, preMlp, hidden, attnOut, _postNorm!, _cfg.RmsNormEps);
            }
            else
            {
                attnOut = PostSublayer(backend, attnOut, _postAttnNorm, flat);
                backend.Add(afterAttn, hidden, attnOut);
                PreSublayer(backend, preMlp, afterAttn, _postNorm, _postNormBias);
            }
            attnOut.Dispose();
            Tensor mlpOut = Mlp(backend, preMlp, b, emitQ: true);

            Tensor result = new(flat, DType.F32);
            if (_postFfnNorm is not null && _cfg.ResidualMultiplier == 1f && sandwichFusion)
            {
                backend.RmsNormAdd(result, afterAttn, mlpOut, _postFfnNorm, _cfg.RmsNormEps);
            }
            else
            {
                mlpOut = PostSublayer(backend, mlpOut, _postFfnNorm, flat);
                backend.Add(result, afterAttn, mlpOut);
            }
            afterAttn.Dispose(); mlpOut.Dispose();
            if (_outScale is float os) backend.Scale(result, result, os);
            return result;
        }

        /// <summary>Multi-head Latent Attention forward (DeepSeek-V2/V3): Q is projected directly (V2-Lite); K/V come from a compressed latent (down-proj → RMSNorm → up-proj) plus a shared RoPE key. Each head's Q/K is [no-position | rope] (rope applied only to the rope part); scores use the full qk head dim while values use v_head_dim. To reuse the equal-dim FlashAttention kernel, V is zero-padded up to the qk head dim and the output sliced back (naive decode: caches the per-head decompressed K/V).</summary>
        public Tensor MlaForward(IBackend backend, Tensor hidden, int t, int posStart,
            IKvCache cache, int layerIndex, Tensor cos, Tensor sin)
        {
            MlaConfig mla = _cfg.Mla!;
            int h = _cfg.HiddenSize;
            int hq = _cfg.NumHeads;
            int qkHead = mla.QkHeadDim;        // nope + rope (cache/flash head dim)
            int qkNope = mla.QkNopeHeadDim;
            int qkRope = mla.QkRopeHeadDim;
            int vDim = mla.VHeadDim;
            int kvLora = mla.KvLoraRank;
            TensorShape flat = new(1, t, h);

            Tensor pre = new(flat, DType.F32);
            PreSublayer(backend, pre, hidden, _inNorm, _normBias);

            // Query: [1,t,hq,qkHead] laid out [q_nope | q_rope] per head. Direct projection (V2-Lite) or q-LoRA
            // (DeepSeek-V3 / Kimi-K2): q_a_proj → q_a_norm (RMSNorm) → q_b_proj.
            Tensor q = new(new TensorShape(1, t, hq, qkHead), DType.F32);
            if (mla.QLoraRank > 0)
            {
                Tensor qA = new(new TensorShape(1, t, mla.QLoraRank), DType.F32);
                Project(backend, qA, pre, _qAProj!, null, _cfg.LowVramQuant);
                Tensor qAN = new(new TensorShape(1, t, mla.QLoraRank), DType.F32);
                backend.RmsNorm(qAN, qA, _qANorm!, _cfg.RmsNormEps);
                qA.Dispose();
                Project(backend, q, qAN, _qBProj!, null, _cfg.LowVramQuant);
                qAN.Dispose();
            }
            else
            {
                Project(backend, q, pre, _qW!, null, _cfg.LowVramQuant);
            }

            // KV down-projection → compressed latent (kvLora) + shared rope key (qkRope).
            Tensor kvA = new(new TensorShape(1, t, kvLora + qkRope), DType.F32);
            Project(backend, kvA, pre, _kvAProj!, null, _cfg.LowVramQuant);
            pre.Dispose();
            Tensor kvLatent = new(new TensorShape(1, t, kvLora), DType.F32);
            backend.SliceLastDim(kvLatent, kvA, 0);
            Tensor kRope = new(new TensorShape(1, t, 1, qkRope), DType.F32);   // one shared rope "head"
            backend.SliceLastDim(kRope, kvA, kvLora);
            kvA.Dispose();
            Tensor kvLatentN = new(new TensorShape(1, t, kvLora), DType.F32);
            backend.RmsNorm(kvLatentN, kvLatent, _kvANorm!, _cfg.RmsNormEps);
            kvLatent.Dispose();

            // KV up-projection → per-head [k_nope | v].
            Tensor kvB = new(new TensorShape(1, t, hq, qkNope + vDim), DType.F32);
            Project(backend, kvB, kvLatentN, _kvBProj!, null, _cfg.LowVramQuant);
            kvLatentN.Dispose();

            // Split q and kv_b into their parts (per-head, via the head-dim-strided slice).
            Tensor qNope = new(new TensorShape(1, t, hq, qkNope), DType.F32); backend.SliceLastDim(qNope, q, 0);
            Tensor qRope = new(new TensorShape(1, t, hq, qkRope), DType.F32); backend.SliceLastDim(qRope, q, qkNope);
            q.Dispose();
            Tensor kNope = new(new TensorShape(1, t, hq, qkNope), DType.F32); backend.SliceLastDim(kNope, kvB, 0);
            Tensor v = new(new TensorShape(1, t, hq, vDim), DType.F32); backend.SliceLastDim(v, kvB, qkNope);
            kvB.Dispose();

            // Decoupled RoPE on the rope parts only (cos/sin are sized to qkRope). DeepSeek MLA pairs adjacent dims
            // (2i, 2i+1) with frequency i, not split-half: HF's apply_rotary_pos_emb de-interleaves before rotate_half,
            // and llama.cpp runs deepseek2 as LLAMA_ROPE_TYPE_NORM on un-permuted weights. The duplicated-half table
            // is read with stride qkRope, so its first half supplies the per-pair angles.
            backend.Rotary(RotaryCall.TokenMajor(qRope, cos, sin, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, qkRope));
            backend.Rotary(RotaryCall.TokenMajor(kRope, cos, sin, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, qkRope));

            // Move to head-major [1, heads, t, d] for the broadcast / concat / cache / attention.
            Tensor qNopeMh = new(new TensorShape(1, hq, t, qkNope), DType.F32); backend.Permute0213(qNopeMh, qNope, t, hq, qkNope);
            Tensor qRopeMh = new(new TensorShape(1, hq, t, qkRope), DType.F32); backend.Permute0213(qRopeMh, qRope, t, hq, qkRope);
            Tensor kNopeMh = new(new TensorShape(1, hq, t, qkNope), DType.F32); backend.Permute0213(kNopeMh, kNope, t, hq, qkNope);
            Tensor vMh = new(new TensorShape(1, hq, t, vDim), DType.F32); backend.Permute0213(vMh, v, t, hq, vDim);
            Tensor kRopeMh = new(new TensorShape(1, 1, t, qkRope), DType.F32); backend.Permute0213(kRopeMh, kRope, t, 1, qkRope);
            qNope.Dispose(); qRope.Dispose(); kNope.Dispose(); v.Dispose(); kRope.Dispose();

            // Broadcast the shared rope key across all heads.
            Tensor kRopeB = new(new TensorShape(1, hq, t, qkRope), DType.F32);
            StridedCopies.RepeatInterleave(backend, kRopeB, kRopeMh, 1, hq);
            kRopeMh.Dispose();

            // Assemble full per-head q/k [nope|rope] and v padded to qkHead.
            Tensor qFull = new(new TensorShape(1, hq, t, qkHead), DType.F32); backend.Concat(qFull, [qNopeMh, qRopeMh], dim: 3);
            Tensor kFull = new(new TensorShape(1, hq, t, qkHead), DType.F32); backend.Concat(kFull, [kNopeMh, kRopeB], dim: 3);
            Tensor vPad = ZeroTensor(new TensorShape(1, hq, t, qkHead - vDim));
            Tensor vFull = new(new TensorShape(1, hq, t, qkHead), DType.F32); backend.Concat(vFull, [vMh, vPad], dim: 3);
            qNopeMh.Dispose(); qRopeMh.Dispose(); kNopeMh.Dispose(); kRopeB.Dispose(); vMh.Dispose(); vPad.Dispose();

            Tensor attn = _attn!.AttendOverKvHeadMajor(backend, qFull, kFull, vFull, cache, layerIndex, layerIndex,
                new KvAttentionCall { KvLength = posStart + t, QueryOffset = posStart });

            // Keep only the real v_head_dim of each head's output (the zero-padded tail contributes 0).
            Tensor attnV = new(new TensorShape(1, hq, t, vDim), DType.F32); backend.SliceLastDim(attnV, attn, 0);
            attn.Dispose();
            Tensor attnFlat = new(new TensorShape(1, t, hq * vDim), DType.F32); backend.Permute0213(attnFlat, attnV, hq, t, vDim);
            attnV.Dispose();
            Tensor attnOut = new(flat, DType.F32); Project(backend, attnOut, attnFlat, _oW!, null, _cfg.LowVramQuant);
            attnFlat.Dispose();

            Tensor afterAttn = new(flat, DType.F32);
            backend.Add(afterAttn, hidden, attnOut);
            attnOut.Dispose();
            Tensor preMlp = new(flat, DType.F32);
            PreSublayer(backend, preMlp, afterAttn, _postNorm, _postNormBias);
            Tensor mlpOut = Mlp(backend, preMlp, t);
            Tensor result = new(flat, DType.F32);
            backend.Add(result, afterAttn, mlpOut);
            afterAttn.Dispose(); mlpOut.Dispose();
            return result;
        }

        /// <summary>Post-processes a sublayer output before it is added to the residual stream: Gemma's sandwich RMSNorm (when <paramref name="norm"/> is set) followed by Granite's residual multiplier (when not 1); both are no-ops for plain Qwen/Llama. Consumes/returns the (possibly replaced) tensor.</summary>
        /// <param name="scaleFirstOnes">Muse Spark's input-scaled norm: when set, <paramref name="x"/> is scaled by <paramref name="norm"/> and
        /// then RMS-normalized against these ones, instead of normalized and then scaled.</param>
        private Tensor PostSublayer(IBackend backend, Tensor x, Tensor? norm, TensorShape shape, Tensor? scaleFirstOnes = null)
        {
            if (norm is not null)
            {
                Tensor normed = new(shape, DType.F32);
                if (scaleFirstOnes is not null)
                {
                    using Tensor scaled = new(shape, DType.F32);
                    backend.AffineBroadcastLastDim(scaled, x, norm, null);
                    backend.RmsNorm(normed, scaled, scaleFirstOnes, _cfg.EffPostNormEps);
                }
                else
                {
                    backend.RmsNorm(normed, x, norm, _cfg.EffPostNormEps);
                }
                x.Dispose();
                x = normed;
            }
            if (_cfg.ResidualMultiplier != 1f) backend.Scale(x, x, _cfg.ResidualMultiplier);
            return x;
        }

        /// <summary>Joins a sublayer output to the residual stream: a plain add, or Muse Spark's norm-preserving
        /// <c>alpha ⊙ residual + beta ⊙ sublayer</c> when the layer carries residual gates. Consumes neither input.</summary>
        private static Tensor ResidualJoin(IBackend backend, Tensor residual, Tensor sublayer, Tensor? alpha, Tensor? beta, TensorShape shape)
        {
            Tensor result = new(shape, DType.F32);
            if (alpha is null)
            {
                backend.Add(result, residual, sublayer);
                return result;
            }
            using Tensor scaled = new(shape, DType.F32);
            backend.AffineBroadcastLastDim(scaled, residual, alpha, null);
            backend.GatedResidualLastDim(result, scaled, sublayer, beta!);
            return result;
        }

        /// <summary>Muse Spark's attention output gate, <c>sigmoid(gate_proj(pre))</c> <c>[1, N, Hq·D]</c>; null when the layer has none.</summary>
        private Tensor? ProjectAttnGate(IBackend backend, Tensor pre, int n)
        {
            if (_attnGateW is null) return null;
            using Tensor logits = new(new TensorShape(1, n, (int)_attnGateW.Shape[0]), DType.F32);
            Project(backend, logits, pre, _attnGateW, null, _cfg.LowVramQuant);
            Tensor gate = new(logits.Shape, DType.F32);
            backend.Sigmoid(gate, logits);
            return gate;
        }

        /// <summary>Multiplies the merged attention output by <paramref name="gate"/>; consumes both and returns the gated output, or
        /// returns <paramref name="attn"/> unchanged when there is no gate. The two only need the same element order, not the same rank.</summary>
        private static Tensor GateAttention(IBackend backend, Tensor attn, Tensor? gate)
        {
            if (gate is null) return attn;
            Tensor gated = new(attn.Shape, DType.F32);
            backend.Mul(gated, attn, gate);
            attn.Dispose();
            gate.Dispose();
            return gated;
        }

        /// <summary>Muse Spark's weightless per-head RMSNorm over the head dimension (the last dim of <paramref name="attn"/>); consumes
        /// <paramref name="attn"/> and returns the normalized copy, or returns it unchanged when the layer has no such norm.</summary>
        private Tensor NormHeads(IBackend backend, Tensor attn)
        {
            if (_headNormOnes is null) return attn;
            Tensor normed = new(attn.Shape, DType.F32);
            backend.RmsNorm(normed, attn, _headNormOnes, _cfg.RmsNormEps);
            attn.Dispose();
            return normed;
        }

        /// <summary>Batched decode (one token per sequence): projections/MLP run as a single GEMM over all B tokens; attention is looped per sequence (each token attends only its own KV prefix via the scalar FlashAttention). <paramref name="hidden"/> is <c>[1, B, hidden]</c>.</summary>
        public Tensor ForwardBatchDecode(IBackend backend, Tensor hidden, int b, ReadOnlySpan<int> positions,
            Tensor cos, Tensor sin, IKvCache[] caches, int layerIndex)
        {
            int h = _cfg.HiddenSize;
            int hq = _cfg.NumHeads;
            int hkv = _cfg.NumKvHeads;
            int d = _cfg.HeadDim;
            TensorShape flat = new(1, b, h);

            Tensor pre = new(flat, DType.F32);
            PreSublayer(backend, pre, hidden, _inNorm, _normBias);

            bool fullNorm = _cfg.QkNorm && _cfg.QkNormFullDim;
            Tensor q = new(fullNorm ? new TensorShape(1, b, _cfg.QDim) : new TensorShape(1, b, hq, d), DType.F32);
            Tensor k = new(fullNorm ? new TensorShape(1, b, _cfg.KvDim) : new TensorShape(1, b, hkv, d), DType.F32);
            Tensor v = new(new TensorShape(1, b, hkv, d), DType.F32);
            ProjectQkv(backend, q, k, v, pre, b, hasOwnKv: true, _cfg.LowVramQuant);
            Tensor? gate = ProjectAttnGate(backend, pre, b);
            if (!_cfg.ParallelResidual) pre.Dispose();

            if (_cfg.QkNorm)
            {
                Tensor qN = new(new TensorShape(1, b, hq, d), DType.F32);
                Tensor kN = new(new TensorShape(1, b, hkv, d), DType.F32);
                if (_cfg.UseLayerNorm)
                {
                    backend.LayerNorm(qN, q, _qNorm!, _qNormBias!, _cfg.RmsNormEps);
                    backend.LayerNorm(kN, k, _kNorm!, _kNormBias!, _cfg.RmsNormEps);
                }
                else
                {
                    backend.RmsNorm(qN, q, _qNorm!, _cfg.RmsNormEps);
                    backend.RmsNorm(kN, k, _kNorm!, _cfg.RmsNormEps);
                }
                q.Dispose(); k.Dispose();
                q = qN; k = kN;
            }

            // RoPE per row (each row b is one token at its own absolute position); skipped on ALiBi / abs-pos / Cohere2 NoPE layers.
            if (_cfg.AlibiMaxBias <= 0f && !_cfg.AbsolutePositionEmbeddings && !(_cfg.NoRopeOnGlobalLayers && _cfg.IsGlobalLayer(layerIndex)))
            {
                if (_cfg.Rope == RopeStyle.Interleaved)
                {
                    backend.Rotary(RotaryCall.TokenMajor(q, cos, sin, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, _cfg.RotaryDim));
                    backend.Rotary(RotaryCall.TokenMajor(k, cos, sin, RotaryPairing.Interleaved, RopeTableLayout.InterleavedPrefix, _cfg.RotaryDim));
                }
                else
                {
                    backend.Rotary(RotaryCall.TokenMajor(q, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, _cfg.RotaryDim));
                    backend.Rotary(RotaryCall.TokenMajor(k, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, _cfg.RotaryDim));
                }
            }

            int window = _cfg.SlidingWindow > 0 && !_cfg.IsGlobalLayer(layerIndex) ? _cfg.SlidingWindow : 0;
            Tensor[] segs = new Tensor[b];
            for (int s = 0; s < b; s++)
            {
                // Slice this sequence's single token out of the batched projections. q rows are head-major
                // [B, Hq, D], so the slice is already the [1,Hq,1,D] multi-head layout FlashAttention wants.
                Tensor qMh = new(new TensorShape(1, hq, 1, d), DType.F32);
                Tensor kMh = new(new TensorShape(1, hkv, 1, d), DType.F32);
                Tensor vMh = new(new TensorShape(1, hkv, 1, d), DType.F32);
                backend.SliceRows(qMh, q, s * hq);
                backend.SliceRows(kMh, k, s * hkv);
                backend.SliceRows(vMh, v, s * hkv);

                // Head-major like qMh: FlashAttention requires output.Shape to EQUAL Q's, and CudaBackend
                // enforces it (a token-major [1,1,hq,d] segment threw on every CUDA batched decode, invisible on
                // CpuBackend, which does not validate). At Tq=1 the two layouts are byte-identical, so the
                // segments still concatenate — along dim 0 now — into the token-major o_proj input.
                IKvCache cache = caches[s];
                // The append does not advance CurrentLength: +1 for the just-written token.
                segs[s] = _attn!.AttendOverKvHeadMajor(backend, qMh, kMh, vMh, cache, layerIndex, layerIndex,
                    new KvAttentionCall
                    {
                        KvLength = cache.CurrentLength + 1, QueryOffset = cache.CurrentLength, SlidingWindow = window,
                        Softcap = _cfg.AttnLogitSoftcap, Sinks = _sink, AlibiSlopes = _alibiSlopes,
                    });
            }

            // The per-row slices above are copies, not views, so the batched projections die here. Omitting this
            // leaked three tensors per layer per step, and the activation cache keys on the Tensor itself, so
            // nothing could ever reclaim them: 1.688 MB/frame, which is what capped song length.
            q.Dispose(); k.Dispose(); v.Dispose();

            Tensor attnConcat = new(new TensorShape(b, hq, 1, d), DType.F32);
            backend.Concat(attnConcat, segs, dim: 0);
            foreach (Tensor seg in segs) seg.Dispose();
            attnConcat = GateAttention(backend, NormHeads(backend, attnConcat), gate);

            Tensor attnOut = new(flat, DType.F32);   // o_proj reads attnConcat as [B, QDim]
            Project(backend, attnOut, attnConcat, _oW!, _oB, _cfg.LowVramQuant);
            attnConcat.Dispose();

            if (_cfg.ParallelResidual)
            {
                attnOut = PostSublayer(backend, attnOut, null, flat);
                Tensor? ffnNormed = null;
                if (_parFfnNorm is not null)   // GPT-NeoX: separate FFN norm of the raw residual
                {
                    ffnNormed = new(flat, DType.F32);
                    Normalize(backend, ffnNormed, hidden, _parFfnNorm, _parFfnNormBias, _cfg.UseLayerNorm, _cfg.RmsNormEps);
                }
                Tensor mlpPar = Mlp(backend, ffnNormed ?? pre, b);
                ffnNormed?.Dispose();
                mlpPar = PostSublayer(backend, mlpPar, null, flat);
                Tensor sum1 = new(flat, DType.F32);
                backend.Add(sum1, hidden, attnOut);
                Tensor parResult = new(flat, DType.F32);
                backend.Add(parResult, sum1, mlpPar);
                attnOut.Dispose(); mlpPar.Dispose(); sum1.Dispose();
                return parResult;
            }

            attnOut = PostSublayer(backend, attnOut, _postAttnNorm, flat);
            Tensor afterAttn = ResidualJoin(backend, hidden, attnOut, _attnAlpha, _attnBeta, flat);
            attnOut.Dispose();

            Tensor preMlp = new(flat, DType.F32);
            PreSublayer(backend, preMlp, afterAttn, _postNorm, _postNormBias);
            Tensor mlpOut = Mlp(backend, preMlp, b);

            mlpOut = PostSublayer(backend, mlpOut, _postFfnNorm, flat, _postFfnOnes);
            Tensor result = ResidualJoin(backend, afterAttn, mlpOut, _ffnAlpha, _ffnBeta, flat);
            afterAttn.Dispose(); mlpOut.Dispose();
            return result;
        }
    }
}
