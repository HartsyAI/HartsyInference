using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.TextEncoders;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>Llama-family decoder transformer used as a text encoder for diffusion conditioning. Supports GQA, RMSNorm, RoPE (theta-configurable), SwiGLU MLP, and optional per-head Q/K RMSNorm (Qwen3). Runs as an encoder: single forward pass returning <c>last_hidden_state</c> as <c>[B, seqLen, hiddenSize]</c>; causal attention mask matches how the model was trained.</summary>
public sealed unsafe class LlamaStyleEncoder : ILtx2TextTower
{
    private readonly LlamaStyleEncoderConfig _config;
    private LlamaBlock[] _blocks = [];
    private readonly HashSet<Tensor> _ownedWeights = new(ReferenceEqualityComparer.Instance);

    // Token embedding [vocab, hidden]
    private Tensor? _embedWeight;
    // Final RMSNorm scale [hidden]
    private Tensor? _finalNormWeight;

    // RoPE precomputed cos/sin for max_position_embeddings × headDim/2.
    // Lazy-built by EnsureRopeTable so we only allocate a table sized to the longest prompt actually used.
    private float[]? _ropeCos;
    private float[]? _ropeSin;
    // Gemma-3-style second rope table for LOCAL (sliding-window) layers, built from LocalRopeTheta.
    // Null unless the config sets LocalRopeTheta > 0.
    private float[]? _ropeCosLocal;
    private float[]? _ropeSinLocal;
    private int _ropeBuiltForMaxLen;

    /// <summary>One request's causal mask and full-width RoPE tables. These are ordinary activation tensors, not
    /// model weights: creating them through a backend copy gives CUDA one resident H2D upload without the synchronous
    /// teardown semantics of <see cref="IBackend.FreeWeights"/>.</summary>
    private sealed class ForwardConstants : IDisposable
    {
        private readonly Tensor[] _owned;
        private int _disposed;

        public ForwardConstants(Tensor causalMask, Tensor? localMask, Tensor globalCos, Tensor globalSin, Tensor? localCos, Tensor? localSin,
            int attendedKeys)
        {
            CausalMask = causalMask;
            LocalMask = localMask;
            GlobalCos = globalCos;
            GlobalSin = globalSin;
            LocalCos = localCos;
            LocalSin = localSin;
            AttendedKeys = attendedKeys;
            List<Tensor> owned = [causalMask, globalCos, globalSin];
            if (localMask is not null) owned.Add(localMask);
            if (localCos is not null) owned.AddRange([localCos, localSin!]);
            _owned = [.. owned];
        }

        public Tensor CausalMask { get; }

        /// <summary>The causal mask limited to the sliding window, for sliding layers; null when every key of the
        /// request already lies inside the window.</summary>
        public Tensor? LocalMask { get; }
        public Tensor GlobalCos { get; }
        public Tensor GlobalSin { get; }
        public Tensor? LocalCos { get; }
        public Tensor? LocalSin { get; }

        /// <summary>Key length every row of the request attends, the shared valid length of a padded batch; the
        /// soft-capped flash path takes it as one scalar.</summary>
        public int AttendedKeys { get; }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            foreach (Tensor tensor in _owned)
            {
                try { tensor.Dispose(); }
                catch (Exception error)
                {
                    // Request-constant cleanup must not replace a successful encoder result or mask the
                    // exception that caused an encode to unwind. Tensor.Dispose already attempts all of its
                    // bindings; record the backend failure and continue releasing the remaining constants.
                    Logs.Error("Failed to release a Llama encoder request constant.", error);
                }
            }
        }
    }

    private int _disposed;

    public LlamaStyleEncoder(LlamaStyleEncoderConfig config)
    {
        if (!(config.AttentionLogitSoftcap >= 0f))
            throw new ArgumentOutOfRangeException(nameof(config), config.AttentionLogitSoftcap, "Attention soft-cap must be zero or positive.");
        _config = config;
    }

    /// <summary>Number of transformer blocks. Useful for callers that want to request a specific HF-indexed hidden state via <see cref="EncodeMultiLayer"/> (e.g., Z-Image needs <c>NumLayers - 1</c> for diffusers' <c>hidden_states[-2]</c>).</summary>
    public int NumLayers => _config.NumLayers;

    // Diagnostic (diagnostics.teProbe=true): per-layer absmax of the hidden stream — forces a host sync per
    // layer, so leave off outside debugging sessions.
    private static bool TeProbe => EngineKnobs.TeProbe.Value;

    private static unsafe void ProbeAbsmax(string label, Tensor t)
    {
        float* p = (float*)t.DataPointer;
        float mx = 0f;
        long n = t.ElementCount;
        for (long e = 0; e < n; e++) { float a = MathF.Abs(p[e]); if (a > mx) mx = a; }
        Logs.Debug($"[TE probe] {label}: absmax={mx:F3}");
    }

    /// <summary>Loads all weights from a HuggingFace-style key dict (keys like
    /// <c>model.layers.{i}.self_attn.q_proj.weight</c>). Embeddings and norm scales are materialized as F32 to
    /// match the backend gather/RMSNorm contracts; projection matrices retain their checkpoint dtype.</summary>
    /// <remarks>The caller keeps its tensors alive until replacement or disposal. Loading a replacement
    /// releases the old copies first. A failed load leaves the encoder empty and ready for another load.</remarks>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
    {
        ThrowIfDisposed();
        // Release the old widened table before allocating its replacement. An encoder-owned
        // tensor explicitly passed back by the caller still belongs to this encoder.
        HashSet<Tensor> inputs = new(weights.Values, ReferenceEqualityComparer.Instance);
        ReleaseWeights(inputs);
        try
        {
            LoadCore(weights, inputs);
        }
        catch
        {
            ReleaseWeights();
            throw;
        }
    }

    private void LoadCore(IReadOnlyDictionary<string, Tensor> weights, HashSet<Tensor> inputs)
    {
        // Register copies without growing the owner set after a large allocation. At most
        // one unpack per input, six scales per block, the final scale and the embedding.
        _ownedWeights.EnsureCapacity(checked(_ownedWeights.Count + weights.Count + 6 * _config.NumLayers + 2));
        // Normalize any ComfyUI quantization companions (fold fp8 weight_scale into Fp8ScaleFactor, drop
        // comfy_quant blobs, fail clearly on still-unsupported U8 quants). No-op for plain BF16/F16/F32
        // checkpoints. Without this, fp8_scaled encoders silently dropped their per-tensor scale and
        // U8-packed quants died deep in a GEMM with an opaque "GPU cast from U8 to F32" error.
        weights = TextEncoderQuantNormalizer.Normalize(weights);
        // The normalizer may unpack a projection or embedding. Compare by identity across
        // all input keys, since a normalized dictionary can also reuse borrowed tensors.
        foreach (Tensor weight in weights.Values)
            if (!inputs.Contains(weight)) _ownedWeights.Add(weight);

        // Some checkpoints ship the decoder under a `model.` wrapper (full Causal-LM exports), others ship it
        // bare (e.g. Qwen3-Embedding-0.6B: `embed_tokens.weight`, `layers.N.*`, `norm.weight`). Auto-detect.
        string prefix = weights.ContainsKey("model.embed_tokens.weight") ? "model." : "";

        Tensor embedding = weights[$"{prefix}embed_tokens.weight"];
        _embedWeight = MaterializeEmbedding(embedding);
        if (!ReferenceEquals(embedding, _embedWeight)) _ownedWeights.Add(_embedWeight);

        Dictionary<Tensor, Tensor> norms = new(ReferenceEqualityComparer.Instance);
        Tensor Norm(Tensor source)
        {
            if (norms.TryGetValue(source, out Tensor? existing)) return existing;
            // Gemma folds +1 once, on a private copy even for a read-only F32 mapping.
            Tensor scale = _config.RmsNormScalePlusOne ? source.CastTo(DType.F32) : TensorCasts.EnsureF32(source);
            if (!ReferenceEquals(scale, source)) _ownedWeights.Add(scale);
            if (_config.RmsNormScalePlusOne) AddOneInPlace(scale);
            norms.Add(source, scale);
            return scale;
        }

        if (_config.HasFinalNorm) _finalNormWeight = Norm(weights[$"{prefix}norm.weight"]);
        _blocks = new LlamaBlock[_config.NumLayers];
        for (int i = 0; i < _config.NumLayers; i++)
        {
            _blocks[i] = new LlamaBlock(_config, IsSlidingLayer(i) ? _config.SlidingWindow : 0);
            _blocks[i].LoadWeights(weights, $"{prefix}layers.{i}", Norm);
        }
        HashSet<Tensor> retained = new(EnumerateWeights(), ReferenceEqualityComparer.Instance);
        TextEncoderTensorHelpers.KeepOffNativeFp8Gemm(retained);
        // A normalized embedding used only to widen to F32 need not stay resident.
        ReleaseCopiesExcept(retained);

        Logs.Verbose($"LlamaStyleEncoder loaded: {_config.NumLayers} layers, hidden={_config.HiddenSize}, " +
                  $"q_heads={_config.NumQueryHeads}, kv_heads={_config.NumKvHeads}, head_dim={_config.HeadDim}");
    }

    /// <summary>Enumerates all weight tensors for GPU preload. References and views are borrowed until
    /// the next load or disposal.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_embedWeight is not null) yield return _embedWeight;
        if (_finalNormWeight is not null) yield return _finalNormWeight;
        for (int i = 0; i < _blocks.Length; i++)
            foreach (Tensor w in _blocks[i].EnumerateWeights())
                yield return w;
    }

    /// <summary>Encodes a batch of token id arrays (all rows must have the same length). Returns last_hidden_state shaped <c>[B, seqLen, hiddenSize]</c> as F32. Causal mask applied.</summary>
    public Tensor Encode(IBackend backend, int[][] tokenIds)
    {
        ThrowIfDisposed();

        (int batch, int seqLen) = ValidateTokenBatch(tokenIds);
        if (seqLen > _config.MaxPositionEmbeddings)
            throw new InvalidOperationException(
                $"Prompt length {seqLen} exceeds MaxPositionEmbeddings ({_config.MaxPositionEmbeddings}).");

        EnsureRopeTable(seqLen);

        Tensor? hidden = null;
        using ForwardConstants constants = PrepareForwardConstants(
            backend, batch, seqLen, _ropeCos!, _ropeSin!, _ropeCosLocal, _ropeSinLocal);
        try
        {
            // 1. Gather token embeddings on the selected backend. This used to be a scalar host loop whose
            // result had to be uploaded before the first RMSNorm, despite the embedding table already being
            // resident on CUDA.
            hidden = TextEncoderTensorHelpers.EmbeddingLookup(backend, tokenIds, batch, seqLen,
                _embedWeight!, _config.HiddenSize, _config.VocabSize, _config.EmbeddingScale);

            // 2. Layer loop — each block reads `hidden`, allocates a new tensor, returns it. Old hidden disposed.
            for (int i = 0; i < _config.NumLayers; i++)
            {
                (Tensor rcos, Tensor rsin) = RopeForLayer(i, constants);
                Tensor next = _blocks[i].Forward(backend, hidden, MaskForLayer(i, constants), rcos, rsin, seqLen, constants.AttendedKeys);
                Tensor previous = hidden;
                hidden = next;
                TextEncoderTensorHelpers.DisposeBestEffort(previous, "previous layer activation");
            }

            // 3. Final RMSNorm (skipped for checkpoints that don't ship one — e.g. Mistral-Small-3
            // distilled for Flux.2 Dev. In that case return the last block's raw output.
            if (_config.HasFinalNorm)
            {
                Tensor output = ApplyFinalNorm(backend, hidden, batch, seqLen);
                Tensor previous = hidden;
                hidden = null;
                TextEncoderTensorHelpers.DisposeBestEffort(previous, "pre-final-norm activation");
                return output;
            }

            Tensor result = hidden!;
            hidden = null;
            return result;
        }
        finally
        {
            TextEncoderTensorHelpers.DisposeBestEffort(hidden, "hidden activation");
        }
    }

    /// <summary>Looks up token embeddings <c>[1, seqLen, hidden]</c> (F32). Exposed so multimodal callers (Qwen3-VL)
    /// can splice merged vision tokens into the sequence before running <see cref="EncodeEmbedsMrope"/>.</summary>
    public Tensor LookupEmbeddings(int[] tokenIds)
    {
        ThrowIfDisposed();
        ValidateTokenBatch([tokenIds]);
        if (tokenIds.Length > _config.MaxPositionEmbeddings)
            throw new ArgumentOutOfRangeException(
                nameof(tokenIds), tokenIds.Length, $"Prompt exceeds maximum position {_config.MaxPositionEmbeddings}.");
        return TextEncoderTensorHelpers.EmbeddingLookupHost([tokenIds], 1, tokenIds.Length,
            _embedWeight!, _config.HiddenSize, _config.VocabSize, _config.EmbeddingScale);
    }

    /// <summary>Runs the decoder over caller-supplied <c>inputsEmbeds [1, seqLen, hidden]</c> with a precomputed
    /// per-token RoPE <c>(cos, sin)</c> table (sized <c>seqLen · headDim/2</c>) — this is how Qwen3-VL's
    /// <b>interleaved M-RoPE</b> is driven (the 3D position ids collapse into one split-half table identical in shape to
    /// the 1D table, so every <see cref="LlamaBlock"/> applies it unchanged). Optional Qwen3-VL <b>deepstack</b>
    /// injection adds <paramref name="deepstackFeatures"/>[i] to the visual-token positions after decoder layer i (for
    /// the first <c>deepstackFeatures.Count</c> layers). Returns the final hidden state (post <c>model.norm</c>) as
    /// <c>[1, seqLen, hidden]</c>.</summary>
    /// <param name="visualMask">Length-<c>seqLen</c> mask, true at image-token positions (the order matches the rows of each deepstack feature tensor).</param>
    /// <param name="padding">Optional right-padding layout: no token attends a padding key and the padding rows take the layout's rotary position, read from <paramref name="ropeCos"/>/<paramref name="ropeSin"/> (the caller's table, so an M-RoPE table gives the padding rows that token's position on all three axes). LongCat-Image's edit prompt pads between the instruction and the assistant suffix.</param>
    public Tensor EncodeEmbedsMrope(IBackend backend, Tensor inputsEmbeds, float[] ropeCos, float[] ropeSin,
        IReadOnlyList<Tensor>? deepstackFeatures = null, bool[]? visualMask = null, TextEncoderPadding? padding = null)
    {
        ThrowIfDisposed();
        if (inputsEmbeds.DType != DType.F32 || inputsEmbeds.Shape.Rank != 3 || inputsEmbeds.Shape[0] != 1
            || inputsEmbeds.Shape[2] != _config.HiddenSize)
        {
            throw new ArgumentException(
                $"inputsEmbeds must be F32 [1, seqLen, {_config.HiddenSize}], got {inputsEmbeds.DType} {inputsEmbeds.Shape}.",
                nameof(inputsEmbeds));
        }
        int seqLen = (int)inputsEmbeds.Shape[1];
        int H = _config.HiddenSize;
        if (seqLen <= 0 || seqLen > _config.MaxPositionEmbeddings)
            throw new ArgumentOutOfRangeException(
                nameof(inputsEmbeds), seqLen, $"Sequence length must be in [1,{_config.MaxPositionEmbeddings}].");
        ValidateAttentionGeometry();
        if (deepstackFeatures is not null && deepstackFeatures.Count > _config.NumLayers)
            throw new ArgumentException(
                $"Deepstack feature count {deepstackFeatures.Count} exceeds decoder depth {_config.NumLayers}.",
                nameof(deepstackFeatures));

        (int[] visualRows, float[] visualScales) = ValidateDeepstack(deepstackFeatures, visualMask, seqLen, H);
        Tensor? hidden = null;
        ValidatePadding(padding, 1, seqLen);
        using ForwardConstants constants = padding is { } layout
            ? PrepareForwardConstants(backend, 1, seqLen, ropeCos, ropeSin, validLengths: [layout.ValidLength], paddedPosition: layout.PaddedPosition)
            : PrepareForwardConstants(backend, 1, seqLen, ropeCos, ropeSin);
        try
        {
            hidden = new Tensor(new TensorShape(1, seqLen, H), DType.F32);
            backend.SliceRowsGeneric(hidden, inputsEmbeds, rowOffset: 0);

            for (int i = 0; i < _config.NumLayers; i++)
            {
                Tensor next = _blocks[i].Forward(
                    backend, hidden, MaskForLayer(i, constants), constants.GlobalCos, constants.GlobalSin, seqLen, constants.AttendedKeys);
                Tensor previous = hidden;
                hidden = next;
                TextEncoderTensorHelpers.DisposeBestEffort(previous, "previous M-RoPE layer activation");
                if (deepstackFeatures is not null && i < deepstackFeatures.Count)
                    backend.ScatterAddRows(hidden, deepstackFeatures[i], visualRows, visualScales);
            }

            if (_config.HasFinalNorm)
            {
                Tensor output = ApplyFinalNorm(backend, hidden, 1, seqLen);
                Tensor previous = hidden;
                hidden = null;
                TextEncoderTensorHelpers.DisposeBestEffort(previous, "M-RoPE pre-final-norm activation");
                return output;
            }

            Tensor result = hidden!;
            hidden = null;
            return result;
        }
        finally
        {
            TextEncoderTensorHelpers.DisposeBestEffort(hidden, "M-RoPE hidden activation");
        }
    }

    /// <summary><see cref="EncodeEmbedsMrope"/> that returns hidden states instead of the final one: the decoder inputs at the
    /// HF-indexed <paramref name="layerIndices"/> (0 = the embeddings, k = after block k - 1 including that block's deepstack
    /// addition), concatenated tap-major into F32 <c>[1, seqLen, layerIndices.Length · hidden]</c>. No final norm is applied.</summary>
    /// <param name="layerIndices">Strictly ascending, within [0, NumLayers].</param>
    public Tensor EncodeMultiLayerEmbedsMrope(IBackend backend, Tensor inputsEmbeds, float[] ropeCos, float[] ropeSin,
        int[] layerIndices, IReadOnlyList<Tensor>? deepstackFeatures = null, bool[]? visualMask = null)
    {
        ThrowIfDisposed();
        if (layerIndices is null || layerIndices.Length == 0)
            throw new ArgumentException("Must request at least one layer.", nameof(layerIndices));
        for (int i = 0; i < layerIndices.Length; i++)
        {
            if (layerIndices[i] < 0 || layerIndices[i] > _config.NumLayers)
                throw new ArgumentOutOfRangeException(nameof(layerIndices), $"Layer index {layerIndices[i]} out of range [0, {_config.NumLayers}].");
            if (i > 0 && layerIndices[i] <= layerIndices[i - 1])
                throw new ArgumentException("Layer indices must be strictly ascending.", nameof(layerIndices));
        }
        if (inputsEmbeds.DType != DType.F32 || inputsEmbeds.Shape.Rank != 3 || inputsEmbeds.Shape[0] != 1
            || inputsEmbeds.Shape[2] != _config.HiddenSize)
        {
            throw new ArgumentException(
                $"inputsEmbeds must be F32 [1, seqLen, {_config.HiddenSize}], got {inputsEmbeds.DType} {inputsEmbeds.Shape}.", nameof(inputsEmbeds));
        }
        int seqLen = (int)inputsEmbeds.Shape[1];
        int hiddenSize = _config.HiddenSize;
        int taps = layerIndices.Length;
        if (seqLen <= 0 || seqLen > _config.MaxPositionEmbeddings)
            throw new ArgumentOutOfRangeException(nameof(inputsEmbeds), seqLen, $"Sequence length must be in [1,{_config.MaxPositionEmbeddings}].");
        ValidateAttentionGeometry();
        if (deepstackFeatures is not null && deepstackFeatures.Count > _config.NumLayers)
            throw new ArgumentException($"Deepstack feature count {deepstackFeatures.Count} exceeds decoder depth {_config.NumLayers}.", nameof(deepstackFeatures));

        (int[] visualRows, float[] visualScales) = ValidateDeepstack(deepstackFeatures, visualMask, seqLen, hiddenSize);
        Tensor? hidden = null;
        bool hiddenIsCaptured = false;
        List<Tensor> captures = new(taps);
        using ForwardConstants constants = PrepareForwardConstants(backend, 1, seqLen, ropeCos, ropeSin);
        try
        {
            hidden = new Tensor(new TensorShape(1, seqLen, hiddenSize), DType.F32);
            backend.SliceRowsGeneric(hidden, inputsEmbeds, rowOffset: 0);
            int request = 0;
            if (layerIndices[request] == 0)
            {
                captures.Add(hidden);
                hiddenIsCaptured = true;
                request++;
            }
            for (int i = 0; i < _config.NumLayers && request < taps; i++)
            {
                Tensor next = _blocks[i].Forward(
                    backend, hidden, MaskForLayer(i, constants), constants.GlobalCos, constants.GlobalSin, seqLen, constants.AttendedKeys);
                Tensor previous = hidden;
                hidden = next;
                if (!hiddenIsCaptured) TextEncoderTensorHelpers.DisposeBestEffort(previous, "previous multi-layer M-RoPE activation");
                hiddenIsCaptured = false;
                if (deepstackFeatures is not null && i < deepstackFeatures.Count)
                    backend.ScatterAddRows(hidden, deepstackFeatures[i], visualRows, visualScales);
                if (layerIndices[request] == i + 1)
                {
                    captures.Add(hidden);
                    hiddenIsCaptured = true;
                    request++;
                }
            }
            if (captures.Count != taps)
                throw new InvalidOperationException($"Captured {captures.Count} of {taps} requested hidden states.");
            if (taps == 1)
            {
                Tensor only = captures[0];
                captures.Clear();
                hidden = null;
                hiddenIsCaptured = false;
                return only;
            }
            Tensor packed = new(new TensorShape(1, seqLen, checked(taps * hiddenSize)), DType.F32);
            try
            {
                backend.Concat(packed, captures.ToArray(), dim: 2);
            }
            catch
            {
                TextEncoderTensorHelpers.DisposeBestEffort(packed, "tap-major output after pack failure");
                throw;
            }
            return packed;
        }
        finally
        {
            if (!hiddenIsCaptured) TextEncoderTensorHelpers.DisposeBestEffort(hidden, "multi-layer M-RoPE hidden activation");
            foreach (Tensor capture in captures)
                TextEncoderTensorHelpers.DisposeBestEffort(capture, "captured M-RoPE hidden activation");
        }
    }

    private static (int[] Rows, float[] Scales) ValidateDeepstack(
        IReadOnlyList<Tensor>? features, bool[]? visualMask, int seqLen, int hiddenSize)
    {
        if (features is null || features.Count == 0)
        {
            if (visualMask is not null && visualMask.Length != seqLen)
                throw new ArgumentException($"visualMask length {visualMask.Length} does not match sequence {seqLen}.", nameof(visualMask));
            return ([], []);
        }

        if (visualMask is null || visualMask.Length != seqLen)
            throw new ArgumentException(
                $"Deepstack features require a visualMask of length {seqLen}; got {visualMask?.Length ?? 0}.",
                nameof(visualMask));

        int[] rows = Enumerable.Range(0, seqLen).Where(i => visualMask[i]).ToArray();
        if (rows.Length == 0)
            throw new ArgumentException("Deepstack features were supplied, but visualMask selects no rows.", nameof(visualMask));
        foreach (Tensor feature in features)
        {
            if (feature.DType != DType.F32 || feature.Shape.Rank < 2
                || feature.Shape[feature.Shape.Rank - 1] != hiddenSize
                || feature.ElementCount != (long)rows.Length * hiddenSize)
            {
                throw new ArgumentException(
                    $"Each deepstack feature must be F32 [{rows.Length},{hiddenSize}], got {feature.DType} {feature.Shape}.",
                    nameof(features));
            }
        }

        return (rows, Enumerable.Repeat(1f, rows.Length).ToArray());
    }

    /// <summary>Encodes a prompt and concatenates hidden states from selected intermediate layers along the feature axis. Used by Flux.2 Klein (layers 9, 18, 27 → 7680 dim for Qwen3-4B). HuggingFace indexing: <c>k=0</c> is the embedding output (pre-layer-0); <c>k=1..N</c> is post-layer-(k−1). Final RMSNorm is NOT applied to intermediate outputs (matches HF — only the last hidden state passes through <c>model.norm</c>).</summary>
    /// <param name="layerIndices">Layer indices in HuggingFace convention: 0 = embeddings, k = post-layer-(k-1). Must be sorted ascending and within [0, NumLayers].</param>
    /// <param name="interleavedLayout">Channel ordering of the concatenated taps. <c>false</c> (default) = <b>tap-major</b>
    /// <c>[layer0(H) | layer1(H) | …]</c> (diffusers' <c>permute(0,2,1,3).reshape(B,S,N*H)</c>, used by Flux.2 Klein).
    /// <c>true</c> = <b>hidden-major</b> <c>c = h*K + layerSlot</c> (upstream Ideogram 4's <c>permute(stack,(1,2,3,0)).reshape</c>
    /// and ComfyUI's <c>permute(0,2,3,1).reshape(B,S,H*N)</c>) — the 13 tap values of hidden-dim 0, then of hidden-dim 1, …
    /// Ideogram 4's <c>llm_cond_norm</c>/<c>llm_cond_proj</c> were trained on this order, so feeding tap-major scrambles
    /// every input channel of the projection. For a single tap (<c>K=1</c>) the two layouts are identical.</param>
    /// <returns>F32 tensor of shape <c>[batch, seqLen, layerIndices.Length × hiddenSize]</c>.</returns>
    public Tensor EncodeMultiLayer(IBackend backend, int[][] tokenIds, int[] layerIndices, bool interleavedLayout = false) =>
        EncodeMultiLayer(backend, tokenIds, layerIndices, interleavedLayout, padding: null);

    /// <summary><see cref="EncodeMultiLayer(IBackend, int[][], int[], bool)"/> for one right-padded prompt whose padding is
    /// masked as keys and placed at the rotary positions <paramref name="padding"/> names (see <see cref="TextEncoderPadding"/>).</summary>
    public Tensor EncodeMultiLayer(IBackend backend, int[][] tokenIds, int[] layerIndices, bool interleavedLayout,
        TextEncoderPadding? padding) =>
        EncodeMultiLayer(backend, tokenIds, layerIndices, interleavedLayout, padding, normalizeFinalOutput: false);

    /// <summary><see cref="EncodeMultiLayer(IBackend, int[][], int[], bool, TextEncoderPadding?)"/>, optionally returning the
    /// post-final-RMSNorm hidden state (HuggingFace <c>last_hidden_state</c>) as the last tap. Requires the final layer,
    /// <see cref="NumLayers"/>, to be the last entry of <paramref name="layerIndices"/>.</summary>
    public Tensor EncodeMultiLayer(IBackend backend, int[][] tokenIds, int[] layerIndices, bool interleavedLayout,
        TextEncoderPadding? padding, bool normalizeFinalOutput)
    {
        ThrowIfDisposed();
        if (padding is not { } layout)
            return EncodeMultiLayerCore(backend, tokenIds, layerIndices, interleavedLayout, null, 1, normalizeFinalOutput);

        (int batch, int seqLen) = ValidateTokenBatch(tokenIds);
        ValidatePadding(layout, batch, seqLen);
        return EncodeMultiLayerCore(backend, tokenIds, layerIndices, interleavedLayout, [layout.ValidLength],
            layout.PaddedPosition, normalizeFinalOutput);
    }

    /// <summary>Encodes a right-padded batch with one valid length per row. Row <c>b</c> is causal over its first
    /// <c>validLengths[b]</c> tokens and no token attends a padding key; padding rows take rotary position 1
    /// (<see cref="TextEncoderPadding.MaskDerivedPositions"/>). A batch whose rows share one valid length attends
    /// through the same mask as a single padded prompt. Output is <c>[B, seqLen, K · hidden]</c> as
    /// <see cref="EncodeMultiLayer(IBackend, int[][], int[], bool)"/>.</summary>
    /// <param name="normalizeFinalOutput">Replaces the final tap with the post-final-RMSNorm state; see the overload above.</param>
    public Tensor EncodeMultiLayerRightPadded(IBackend backend, int[][] tokenIds, int[] layerIndices, int[] validLengths,
        bool normalizeFinalOutput = false)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(validLengths);
        return EncodeMultiLayerCore(backend, tokenIds, layerIndices, interleavedLayout: false, validLengths, 1, normalizeFinalOutput);
    }

    private Tensor EncodeMultiLayerCore(IBackend backend, int[][] tokenIds, int[] layerIndices, bool interleavedLayout,
        int[]? validLengths, int paddedPosition, bool normalizeFinalOutput)
    {
        ThrowIfDisposed();
        if (layerIndices is null || layerIndices.Length == 0)
            throw new ArgumentException("Must request at least one layer.", nameof(layerIndices));
        for (int i = 0; i < layerIndices.Length; i++)
        {
            if (layerIndices[i] < 0 || layerIndices[i] > _config.NumLayers)
                throw new ArgumentOutOfRangeException(nameof(layerIndices),
                    $"Layer index {layerIndices[i]} out of range [0, {_config.NumLayers}].");
            if (i > 0 && layerIndices[i] <= layerIndices[i - 1])
                throw new ArgumentException("Layer indices must be strictly ascending.", nameof(layerIndices));
        }

        (int batch, int seqLen) = ValidateTokenBatch(tokenIds);
        int H = _config.HiddenSize;
        int K = layerIndices.Length;
        if (seqLen > _config.MaxPositionEmbeddings)
            throw new InvalidOperationException(
                $"Prompt length {seqLen} exceeds MaxPositionEmbeddings ({_config.MaxPositionEmbeddings}).");
        if (validLengths is not null) ValidateRowLengths(validLengths, batch, seqLen, paddedPosition);
        if (normalizeFinalOutput) ValidateNormalizedRequest(layerIndices);

        EnsureRopeTable(validLengths is null ? seqLen : Math.Max(seqLen, paddedPosition + 1));

        Tensor? hidden = null;
        bool hiddenIsCaptured = false;
        List<Tensor> captures = new(K);
        using ForwardConstants constants = PrepareForwardConstants(
            backend, batch, seqLen, _ropeCos!, _ropeSin!, _ropeCosLocal, _ropeSinLocal, validLengths, paddedPosition);
        try
        {
            hidden = TextEncoderTensorHelpers.EmbeddingLookup(backend, tokenIds, batch, seqLen,
                _embedWeight!, _config.HiddenSize, _config.VocabSize, _config.EmbeddingScale);
            if (TeProbe) ProbeAbsmax("embed", hidden);
            int requestIdx = 0;

            // Retain the actual activation object instead of D2H-copying it into a host output. The next block
            // only reads this tensor, so a requested tap can remain alive until one device-side pack at the end.
            if (layerIndices[requestIdx] == 0)
            {
                captures.Add(hidden);
                hiddenIsCaptured = true;
                requestIdx++;
            }

            for (int i = 0; i < _config.NumLayers && requestIdx < K; i++)
            {
                (Tensor rcos, Tensor rsin) = RopeForLayer(i, constants);
                Tensor next = _blocks[i].Forward(backend, hidden, MaskForLayer(i, constants), rcos, rsin, seqLen, constants.AttendedKeys);
                Tensor previous = hidden;
                hidden = next;
                if (!hiddenIsCaptured) TextEncoderTensorHelpers.DisposeBestEffort(previous, "previous multi-layer activation");
                hiddenIsCaptured = false;
                if (TeProbe) ProbeAbsmax($"layer {i + 1}", hidden);

                // Block i produces hidden_states[i+1] in HF terms. Strictly ascending indices mean at most
                // one capture per state.
                if (layerIndices[requestIdx] == i + 1)
                {
                    captures.Add(hidden);
                    hiddenIsCaptured = true;
                    requestIdx++;
                }
            }

            if (captures.Count != K)
                throw new InvalidOperationException($"Captured {captures.Count} of {K} requested Llama hidden states.");

            if (normalizeFinalOutput)
            {
                // The final tap is the last block's output, which is still `hidden`; the capture list now owns the normed copy.
                Tensor raw = captures[K - 1];
                captures[K - 1] = ApplyFinalNorm(backend, raw, batch, seqLen);
                TextEncoderTensorHelpers.DisposeBestEffort(raw, "raw final hidden state");
                hidden = null;
                hiddenIsCaptured = false;
            }

            if (K == 1)
            {
                Tensor only = captures[0];
                captures.Clear();
                hidden = null;
                hiddenIsCaptured = false;
                return only;
            }

            TensorShape outputShape = new(batch, seqLen, checked(K * H));
            Tensor tapMajor = new(outputShape, DType.F32);
            try
            {
                backend.Concat(tapMajor, captures.ToArray(), dim: 2);
                if (!interleavedLayout)
                {
                    hidden = null;
                    hiddenIsCaptured = false;
                    return tapMajor;
                }

                Tensor output = new(outputShape, DType.F32);
                try
                {
                    // Physical per-token layout is [K,H]; transpose to [H,K] for Ideogram's hidden-major order.
                    backend.Transpose2D(output, tapMajor, K, H);
                }
                catch
                {
                    TextEncoderTensorHelpers.DisposeBestEffort(output, "interleaved tap output");
                    throw;
                }
                TextEncoderTensorHelpers.DisposeBestEffort(tapMajor, "tap-major staging output");
                hidden = null;
                hiddenIsCaptured = false;
                return output;
            }
            catch
            {
                TextEncoderTensorHelpers.DisposeBestEffort(tapMajor, "tap-major output after pack failure");
                throw;
            }
        }
        finally
        {
            if (!hiddenIsCaptured) TextEncoderTensorHelpers.DisposeBestEffort(hidden, "multi-layer hidden activation");
            foreach (Tensor capture in captures)
                TextEncoderTensorHelpers.DisposeBestEffort(capture, "captured hidden activation");
        }
    }

    private void ValidatePadding(TextEncoderPadding? padding, int batch, int seqLen)
    {
        if (padding is not TextEncoderPadding layout)
            return;
        if (batch != 1)
            throw new ArgumentException($"Padded encoding takes one prompt, got a batch of {batch}.", nameof(padding));
        if (layout.ValidLength < 1 || layout.ValidLength > seqLen)
            throw new ArgumentOutOfRangeException(nameof(padding), layout.ValidLength, $"Valid length must be in [1, {seqLen}].");
        if (layout.PaddedPosition != TextEncoderPadding.OwnIndex
            && (layout.PaddedPosition < 0 || layout.PaddedPosition >= _config.MaxPositionEmbeddings))
            throw new ArgumentOutOfRangeException(nameof(padding), layout.PaddedPosition, "Padded position is outside the rotary table.");
    }

    private void ValidateRowLengths(int[] validLengths, int batch, int seqLen, int paddedPosition)
    {
        if (validLengths.Length != batch)
            throw new ArgumentException($"Valid lengths hold {validLengths.Length} rows for a batch of {batch}.", nameof(validLengths));
        for (int b = 0; b < batch; b++)
        {
            if (validLengths[b] < 1 || validLengths[b] > seqLen)
                throw new ArgumentOutOfRangeException(nameof(validLengths), validLengths[b],
                    $"Valid length of row {b} must be in [1, {seqLen}].");
        }
        if (paddedPosition != TextEncoderPadding.OwnIndex && (paddedPosition < 0 || paddedPosition >= _config.MaxPositionEmbeddings))
            throw new ArgumentOutOfRangeException(nameof(paddedPosition), paddedPosition, "Padded position is outside the rotary table.");
    }

    private void ValidateNormalizedRequest(int[] layerIndices)
    {
        if (!_config.HasFinalNorm)
            throw new InvalidOperationException("Normalized output needs the checkpoint's final RMSNorm, which this config does not have.");
        if (layerIndices[^1] != _config.NumLayers)
            throw new ArgumentException(
                $"Normalized output takes the final layer ({_config.NumLayers}) as the last requested layer.", nameof(layerIndices));
    }

    /// <summary>Applies the checkpoint's final RMSNorm to a <c>[batch, seqLen, hidden]</c> activation and returns a new tensor.
    /// The caller keeps ownership of <paramref name="hidden"/>.</summary>
    private Tensor ApplyFinalNorm(IBackend backend, Tensor hidden, int batch, int seqLen)
    {
        Tensor output = new(new TensorShape(batch, seqLen, _config.HiddenSize), DType.F32);
        try
        {
            backend.RmsNorm(output, hidden, _finalNormWeight!, _config.RmsNormEps);
        }
        catch
        {
            TextEncoderTensorHelpers.DisposeBestEffort(output, "final norm output after failure");
            throw;
        }
        return output;
    }

    /// <summary>The valid length every row of a request shares: <paramref name="seqLen"/> when unpadded, -1 when rows differ.</summary>
    private static int SharedValidLength(int[]? validLengths, int seqLen)
    {
        if (validLengths is null) return seqLen;
        int shared = validLengths[0];
        for (int b = 1; b < validLengths.Length; b++)
        {
            if (validLengths[b] != shared) return -1;
        }
        return shared;
    }

    /// <summary>One request-wide mask when every row shares a valid length, otherwise one mask block per row.</summary>
    private static Tensor BuildRequestMask(int seqLen, int window, int shared, int[]? validLengths) =>
        shared >= 0
            ? TextEncoderTensorHelpers.BuildCausalMask(seqLen, window, shared)
            : TextEncoderTensorHelpers.BuildKeyPaddedCausalMask(validLengths!, seqLen, window);

    private (int Batch, int Sequence) ValidateTokenBatch(int[][] tokenIds)
    {
        (int batch, int seqLen) = TextEncoderTensorHelpers.ValidateTokenBatch(tokenIds, _config.VocabSize);
        ValidateAttentionGeometry();
        return (batch, seqLen);
    }

    private void ValidateAttentionGeometry()
    {
        if (_config.NumKvHeads <= 0 || _config.NumQueryHeads <= 0 || _config.NumQueryHeads % _config.NumKvHeads != 0)
        {
            throw new InvalidOperationException(
                $"Invalid grouped-query geometry Hq={_config.NumQueryHeads}, Hkv={_config.NumKvHeads}; Hq must be divisible by positive Hkv.");
        }
        if (_config.HeadDim <= 0 || (_config.HeadDim & 1) != 0)
            throw new InvalidOperationException($"Split-half RoPE requires a positive even head dimension; got {_config.HeadDim}.");
    }

    private ForwardConstants PrepareForwardConstants(
        IBackend backend,
        int batch,
        int seqLen,
        float[] globalCos,
        float[] globalSin,
        float[]? localCos = null,
        float[]? localSin = null,
        int[]? validLengths = null,
        int paddedPosition = 1)
    {
        int shared = SharedValidLength(validLengths, seqLen);
        // FlashAttention takes one key length per call, so soft-capped rows must share it: the key length is then exact
        // for every row, and a padding row's rotary position is gathered below like any other.
        if (shared < 0 && _config.AttentionLogitSoftcap > 0f)
            throw new NotSupportedException(
                "Soft-capped attention runs through FlashAttention, which takes one valid key length per call; "
                + "rows of a right-padded batch must share one valid length.");
        if (validLengths is not null)
        {
            int half = _config.HeadDim / 2;
            globalCos = TextEncoderTensorHelpers.GatherPaddedRopeRows(globalCos, half, seqLen, validLengths, paddedPosition);
            globalSin = TextEncoderTensorHelpers.GatherPaddedRopeRows(globalSin, half, seqLen, validLengths, paddedPosition);
            if (localCos is not null && localSin is not null)
            {
                localCos = TextEncoderTensorHelpers.GatherPaddedRopeRows(localCos, half, seqLen, validLengths, paddedPosition);
                localSin = TextEncoderTensorHelpers.GatherPaddedRopeRows(localSin, half, seqLen, validLengths, paddedPosition);
            }
        }
        bool rowsPerBatch = validLengths is not null;
        Tensor? mask = null;
        Tensor? localMask = null;
        Tensor? gCos = null;
        Tensor? gSin = null;
        Tensor? lCos = null;
        Tensor? lSin = null;
        try
        {
            mask = TextEncoderTensorHelpers.MakeResidentCopy(backend, BuildRequestMask(seqLen, int.MaxValue, shared, validLengths));
            if (seqLen > _config.SlidingWindow && Enumerable.Range(0, _config.NumLayers).Any(IsSlidingLayer))
                localMask = TextEncoderTensorHelpers.MakeResidentCopy(
                    backend, BuildRequestMask(seqLen, _config.SlidingWindow, shared, validLengths));
            gCos = TextEncoderTensorHelpers.MakeResidentCopy(backend,
                TextEncoderTensorHelpers.BuildFullWidthRopeTable(globalCos, batch, seqLen, _config.HeadDim, rowsPerBatch));
            gSin = TextEncoderTensorHelpers.MakeResidentCopy(backend,
                TextEncoderTensorHelpers.BuildFullWidthRopeTable(globalSin, batch, seqLen, _config.HeadDim, rowsPerBatch));
            if (localCos is not null || localSin is not null)
            {
                if (localCos is null || localSin is null)
                    throw new ArgumentException("Local RoPE cosine and sine tables must either both be supplied or both be absent.");
                lCos = TextEncoderTensorHelpers.MakeResidentCopy(backend,
                    TextEncoderTensorHelpers.BuildFullWidthRopeTable(localCos, batch, seqLen, _config.HeadDim, rowsPerBatch));
                lSin = TextEncoderTensorHelpers.MakeResidentCopy(backend,
                    TextEncoderTensorHelpers.BuildFullWidthRopeTable(localSin, batch, seqLen, _config.HeadDim, rowsPerBatch));
            }
            return new ForwardConstants(mask, localMask, gCos, gSin, lCos, lSin, shared >= 0 ? shared : seqLen);
        }
        catch
        {
            // Construction is transactional: a failed later upload must not strand the successfully-created prefix.
            Tensor?[] created = [mask, localMask, gCos, gSin, lCos, lSin];
            foreach (Tensor? tensor in created)
            {
                try { tensor?.Dispose(); }
                catch (Exception error) { Logs.Error("Failed to release a partially prepared Llama encoder constant.", error); }
            }
            throw;
        }
    }

    private (Tensor Cos, Tensor Sin) RopeForLayer(int layerIndex, ForwardConstants constants) =>
        constants.LocalCos is not null && IsSlidingLayer(layerIndex)
            ? (constants.LocalCos, constants.LocalSin!) : (constants.GlobalCos, constants.GlobalSin);

    /// <summary>The mask a layer attends with: the windowed one on a sliding layer, the plain causal one elsewhere.</summary>
    private Tensor MaskForLayer(int layerIndex, ForwardConstants constants) =>
        constants.LocalMask is { } local && IsSlidingLayer(layerIndex) ? local : constants.CausalMask;

    /// <summary>Whether <paramref name="layerIndex"/> is a local (sliding-window) layer in <see cref="LlamaStyleEncoderConfig.LayerAttentionTypes"/>.</summary>
    private bool IsSlidingLayer(int layerIndex) =>
        _config.LayerAttentionTypes is { } types && layerIndex < types.Length
        && !string.Equals(types[layerIndex], "full", StringComparison.Ordinal)
        && !string.Equals(types[layerIndex], "full_attention", StringComparison.Ordinal);

    /// <summary>Precomputes RoPE cos/sin tables once for any seq_len up to <c>maxLenSeen</c>. Cache grows on demand.</summary>
    private void EnsureRopeTable(int seqLen)
    {
        if (_ropeCos is not null && _ropeBuiltForMaxLen >= seqLen)
            return;

        int halfDim = _config.HeadDim / 2;
        int targetLen = TextEncoderTensorHelpers.GrowRopeTableLength(seqLen, _ropeBuiltForMaxLen, _config.MaxPositionEmbeddings);

        (_ropeCos, _ropeSin) = BuildRopeTable(targetLen, halfDim, _config.RopeTheta);
        // Gemma 3 interleaves LOCAL (sliding) layers that use a smaller rope base frequency than the
        // GLOBAL/full layers. Build the second table only when the config asks for it.
        if (_config.LocalRopeTheta > 0f)
            (_ropeCosLocal, _ropeSinLocal) = BuildRopeTable(targetLen, halfDim, _config.LocalRopeTheta);

        _ropeBuiltForMaxLen = targetLen;
    }

    /// <summary>Precomputes a RoPE cos/sin table for a given base frequency. freqs[k] = 1 / theta^(2k/headDim).</summary>
    private (float[] Cos, float[] Sin) BuildRopeTable(int targetLen, int halfDim, float theta)
    {
        double[] inverseFrequencies = new double[halfDim];
        for (int k = 0; k < halfDim; k++)
            inverseFrequencies[k] = 1.0 / Math.Pow(theta, (double)(2 * k) / _config.HeadDim);
        return TextEncoderTensorHelpers.BuildHalfRopeTable(inverseFrequencies, targetLen);
    }

    /// <summary>Materializes the token embedding table as the F32 <c>[vocab, hidden]</c> the gather contract wants.
    /// An <c>int8_tensorwise</c> table has to be dequantized rather than cast: <see cref="DType.I8"/> reports
    /// <c>IsQuantized == false</c>, so <see cref="Tensor.CastTo"/> would happily widen the raw bytes and drop both
    /// the per-row scale and the ConvRot rotation — embeddings ~100× too large, which reads as a broken prompt
    /// rather than as a load error. Comfy-Org's Qwen-Image 2.1 encoder quantizes this table; their LTX-2.5 one
    /// leaves it BF16, which is why the case went unseen until now.</summary>
    private static Tensor MaterializeEmbedding(Tensor rawEmbed)
    {
        if (rawEmbed.DType != DType.I8)
        {
            return TensorCasts.EnsureF32(rawEmbed);
        }
        QuantWeightInfo? quant = rawEmbed.QuantInfo;
        if (quant?.RowScale is null)
        {
            throw new InvalidOperationException(
                "Token embedding table is I8 but carries no dequant scale; the checkpoint's '.weight_scale' "
                + "companion was dropped before LoadWeights.");
        }
        using Tensor bf16 = Int8ConvRotCodec.DequantToBf16(rawEmbed, quant.RowScale, quant.ConvRotGroupSize);
        return TensorCasts.EnsureF32(bf16);
    }

    /// <summary>Pre-adds 1.0 to every element of an F32 RMSNorm scale tensor in place. Gemma 2 stores
    /// scales as offsets from 1.0; folding the +1 at load time keeps the runtime <c>RmsNorm</c> path
    /// unchanged.</summary>
    private static unsafe void AddOneInPlace(Tensor scale)
    {
        if (scale.DType != DType.F32)
            throw new InvalidOperationException("AddOneInPlace requires F32 scale.");
        float* p = (float*)scale.DataPointer;
        long count = scale.Shape.ElementCount;
        for (long i = 0; i < count; i++) p[i] += 1.0f;
    }

    private void ThrowIfDisposed() =>
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0) ReleaseWeights();
    }

    private void ReleaseWeights(HashSet<Tensor>? keep = null)
    {
        _embedWeight = null;
        _finalNormWeight = null;
        _blocks = [];
        ReleaseCopiesExcept(keep);
    }

    private void ReleaseCopiesExcept(HashSet<Tensor>? keep)
    {
        foreach (Tensor weight in _ownedWeights)
            if (keep?.Contains(weight) != true) TextEncoderTensorHelpers.DisposeBestEffort(weight, "weight copy");
        if (keep is null) _ownedWeights.Clear();
        else _ownedWeights.IntersectWith(keep);
    }

    // ──────────────────────────────────────────────────────────────────────
    // Per-layer block: RMSNorm → GQA self-attn (causal, with RoPE + optional
    // per-head Q/K RMSNorm) → residual → RMSNorm → SwiGLU MLP → residual.
    // ──────────────────────────────────────────────────────────────────────
    private sealed unsafe class LlamaBlock
    {
        // Diagnostic: first-block-only stage probes for diagnostics.teProbe.
        private static bool _probedDetail;

        private readonly LlamaStyleEncoderConfig _config;

        // Norms (pre-attn and pre-mlp), F32. For Gemma 2 (HasFfnSandwichNorms=true), `_postAttnNorm`
        // is the post-attention sandwich norm (applied to attention output before residual), and
        // `_preFfnNorm` / `_postFfnNorm` are loaded from `pre_feedforward_layernorm` and
        // `post_feedforward_layernorm`. For Llama / Qwen, `_postAttnNorm` is the pre-MLP norm and
        // the FFN-sandwich slots stay null.
        private Tensor? _inputNorm;
        private Tensor? _postAttnNorm;
        private Tensor? _preFfnNorm;
        private Tensor? _postFfnNorm;

        // Attention projections (kept native for cuBLAS; bias absent for Qwen3/Llama).
        private Tensor? _qProj;
        private Tensor? _kProj;
        private Tensor? _vProj;
        private Tensor? _oProj;

        // Q/K/V biases (Qwen2 / Qwen2.5-VL convention — o_proj has none). Loaded only when
        // config.AttentionBias is set AND the checkpoint ships them.
        private Tensor? _qBias;
        private Tensor? _kBias;
        private Tensor? _vBias;

        // Per-head q/k norms (Qwen3 only). F32 because broadcast-applied via RmsNorm CPU path.
        private Tensor? _qHeadNorm;
        private Tensor? _kHeadNorm;

        // SwiGLU MLP.
        private Tensor? _gateProj;
        private Tensor? _upProj;
        private Tensor? _downProj;

        // Sliding-window size of this layer, 0 for full attention. Only the soft-capped path reads it; the dense path
        // takes the windowed mask instead.
        private readonly int _slidingWindow;

        public LlamaBlock(LlamaStyleEncoderConfig config, int slidingWindow)
        {
            _config = config;
            _slidingWindow = slidingWindow;
        }

        public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix, Func<Tensor, Tensor> norm)
        {
            _inputNorm = norm(weights[$"{prefix}.input_layernorm.weight"]);
            _postAttnNorm = norm(weights[$"{prefix}.post_attention_layernorm.weight"]);
            if (_config.HasFfnSandwichNorms)
            {
                _preFfnNorm = norm(weights[$"{prefix}.pre_feedforward_layernorm.weight"]);
                _postFfnNorm = norm(weights[$"{prefix}.post_feedforward_layernorm.weight"]);
            }

            _qProj = weights[$"{prefix}.self_attn.q_proj.weight"];
            _kProj = weights[$"{prefix}.self_attn.k_proj.weight"];
            _vProj = weights[$"{prefix}.self_attn.v_proj.weight"];
            _oProj = weights[$"{prefix}.self_attn.o_proj.weight"];

            if (_config.AttentionBias)
            {
                // TryGetValue keeps repackaged checkpoints that stripped biases loadable.
                weights.TryGetValue($"{prefix}.self_attn.q_proj.bias", out _qBias);
                weights.TryGetValue($"{prefix}.self_attn.k_proj.bias", out _kBias);
                weights.TryGetValue($"{prefix}.self_attn.v_proj.bias", out _vBias);
            }

            if (_config.QkHeadNorm)
            {
                _qHeadNorm = norm(weights[$"{prefix}.self_attn.q_norm.weight"]);
                _kHeadNorm = norm(weights[$"{prefix}.self_attn.k_norm.weight"]);
            }

            _gateProj = weights[$"{prefix}.mlp.gate_proj.weight"];
            _upProj = weights[$"{prefix}.mlp.up_proj.weight"];
            _downProj = weights[$"{prefix}.mlp.down_proj.weight"];
        }

        public IEnumerable<Tensor> EnumerateWeights()
        {
            if (_inputNorm is not null) yield return _inputNorm;
            if (_postAttnNorm is not null) yield return _postAttnNorm;
            if (_preFfnNorm is not null) yield return _preFfnNorm;
            if (_postFfnNorm is not null) yield return _postFfnNorm;
            if (_qProj is not null) yield return _qProj;
            if (_kProj is not null) yield return _kProj;
            if (_vProj is not null) yield return _vProj;
            if (_oProj is not null) yield return _oProj;
            if (_qBias is not null) yield return _qBias;
            if (_kBias is not null) yield return _kBias;
            if (_vBias is not null) yield return _vBias;
            if (_qHeadNorm is not null) yield return _qHeadNorm;
            if (_kHeadNorm is not null) yield return _kHeadNorm;
            if (_gateProj is not null) yield return _gateProj;
            if (_upProj is not null) yield return _upProj;
            if (_downProj is not null) yield return _downProj;
        }

        /// <summary>Soft-capped attention through the fused kernel for rows whose first <paramref name="attendedKeys"/>
        /// tokens are real and the rest right padding. Real queries attend causally inside the real prefix. Padding queries
        /// sit past the prefix: under HF's causal-plus-key-padding mask each attends every real key, so they run as one
        /// non-causal call over the prefix (the fused kernel refuses causal rows that lie past its key length).</summary>
        private void SoftcappedAttention(IBackend backend, Tensor output, Tensor q, Tensor k, Tensor v,
            int batch, int heads, int seqLen, int headDim, int attendedKeys, float scale)
        {
            float softcap = _config.AttentionLogitSoftcap;
            if (attendedKeys >= seqLen)
            {
                backend.FlashAttention(output, q, k, v, attendedKeys, _config.KvGroupSize, causal: true, qOffset: 0,
                    scale, softcap: softcap, slidingWindow: _slidingWindow);
                return;
            }
            if (_slidingWindow > 0 && seqLen > _slidingWindow)
                throw new NotSupportedException(
                    $"Soft-capped right-padded attention past the {_slidingWindow}-token sliding window is not implemented.");
            int padRows = seqLen - attendedKeys;
            using Tensor qReal = new Tensor(new TensorShape(batch, heads, attendedKeys, headDim), DType.F32);
            using Tensor qPad = new Tensor(new TensorShape(batch, heads, padRows, headDim), DType.F32);
            using Tensor outReal = new Tensor(qReal.Shape, DType.F32);
            using Tensor outPad = new Tensor(qPad.Shape, DType.F32);
            StridedCopies.SliceAxis(backend, qReal, q, 2, 0, attendedKeys);
            StridedCopies.SliceAxis(backend, qPad, q, 2, attendedKeys, padRows);
            backend.FlashAttention(outReal, qReal, k, v, attendedKeys, _config.KvGroupSize, causal: true, qOffset: 0,
                scale, softcap: softcap, slidingWindow: _slidingWindow);
            backend.FlashAttention(outPad, qPad, k, v, attendedKeys, _config.KvGroupSize, causal: false, qOffset: 0,
                scale, softcap: softcap);
            StridedCopies.ScatterAxis(backend, output, outReal, 2, 0);
            StridedCopies.ScatterAxis(backend, output, outPad, 2, attendedKeys);
        }

        public Tensor Forward(IBackend backend, Tensor hidden, Tensor causalMask,
            Tensor ropeCos, Tensor ropeSin, int seqLen, int attendedKeys)
        {
            int batch = (int)hidden.Shape[0];
            int H = _config.HiddenSize;
            int Hq = _config.NumQueryHeads;
            int Hkv = _config.NumKvHeads;
            int D = _config.HeadDim;
            int Qd = _config.QDim;       // Hq * D

            // ── Attention sub-block ──────────────────────────────────────
            // 1. Pre-attention RMSNorm.
            TensorShape hShape = new TensorShape(batch, seqLen, H);
            Tensor preAttn = new Tensor(hShape, DType.F32);
            backend.RmsNorm(preAttn, hidden, _inputNorm!, _config.RmsNormEps);

            // 2. Q/K/V projections.
            TensorShape qShape = new(batch, seqLen, Qd);
            // Linear only requires the same contiguous element count; keeping the logical [B,S,H,D]
            // shape here makes the following device-side permutation explicit without creating a
            // Reshape view (a distinct Tensor identity would miss the activation cache and force D2H).
            TensorShape qTokenShape = new TensorShape(batch, seqLen, Hq, D);
            TensorShape kvTokenShape = new TensorShape(batch, seqLen, Hkv, D);
            Tensor qFlat = new Tensor(qTokenShape, DType.F32);
            Tensor kFlat = new Tensor(kvTokenShape, DType.F32);
            Tensor vFlat = new Tensor(kvTokenShape, DType.F32);
            backend.Linear(qFlat, preAttn, _qProj!, _qBias);
            backend.Linear(kFlat, preAttn, _kProj!, _kBias);
            backend.Linear(vFlat, preAttn, _vProj!, _vBias);
            if (TeProbe && !_probedDetail)
            {
                ProbeAbsmax("blk0 preAttn", preAttn);
                ProbeAbsmax("blk0 q", qFlat);
                ProbeAbsmax("blk0 k", kFlat);
                ProbeAbsmax("blk0 v", vFlat);
                Logs.Debug($"[TE probe] blk0 qProj dtype={_qProj!.DType} scale={_qProj.Fp8ScaleFactor}");
            }
            preAttn.Dispose();

            // 3. Reshape Q to [B, Hq, S, D]; K, V to [B, Hkv, S, D].
            TensorShape qMhShape = new TensorShape(batch, Hq, seqLen, D);
            TensorShape kvMhShape = new TensorShape(batch, Hkv, seqLen, D);
            Tensor qMh = new Tensor(qMhShape, DType.F32);
            Tensor kMh = new Tensor(kvMhShape, DType.F32);
            Tensor vMh = new Tensor(kvMhShape, DType.F32);
            backend.Permute0213(qMh, qFlat, seqLen, Hq, D);
            backend.Permute0213(kMh, kFlat, seqLen, Hkv, D);
            backend.Permute0213(vMh, vFlat, seqLen, Hkv, D);
            qFlat.Dispose();
            kFlat.Dispose();
            vFlat.Dispose();

            // 4. Per-head Q/K RMSNorm (Qwen3-only).
            if (_config.QkHeadNorm)
            {
                Tensor qNormed = new Tensor(qMhShape, DType.F32);
                Tensor kNormed = new Tensor(kvMhShape, DType.F32);
                backend.RmsNorm(qNormed, qMh, _qHeadNorm!, _config.RmsNormEps);
                backend.RmsNorm(kNormed, kMh, _kHeadNorm!, _config.RmsNormEps);
                qMh.Dispose();
                kMh.Dispose();
                qMh = qNormed;
                kMh = kNormed;
            }

            // 5. Apply RoPE in-place to Q and K (split-half rotation, Llama convention).
            backend.Rotary(RotaryCall.HeadMajor(qMh, ropeCos, ropeSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, D));
            backend.Rotary(RotaryCall.HeadMajor(kMh, ropeCos, ropeSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, D));

            // 6. Causal attention. Soft-capping needs the fused kernel, since the dense SDPA entry has no logit term.
            float scale = 1.0f / MathF.Sqrt(D);
            Tensor attnOut = new Tensor(qMhShape, DType.F32);
            if (_config.AttentionLogitSoftcap > 0f)
            {
                SoftcappedAttention(backend, attnOut, qMh, kMh, vMh, batch, Hq, seqLen, D, attendedKeys, scale);
                qMh.Dispose();
                kMh.Dispose();
                vMh.Dispose();
            }
            else
            {
                // GQA: repeat KV from Hkv heads to Hq heads (KvGroupSize copies of each head).
                Tensor kRepeated = kMh;
                Tensor vRepeated = vMh;
                if (Hkv != Hq)
                {
                    kRepeated = new Tensor(qMhShape, DType.F32);
                    vRepeated = new Tensor(qMhShape, DType.F32);
                    StridedCopies.RepeatInterleave(backend, kRepeated, kMh, 1, _config.KvGroupSize);
                    StridedCopies.RepeatInterleave(backend, vRepeated, vMh, 1, _config.KvGroupSize);
                    kMh.Dispose();
                    vMh.Dispose();
                }

                backend.ScaledDotProductAttention(attnOut, qMh, kRepeated, vRepeated, causalMask, scale);
                if (TeProbe && !_probedDetail)
                {
                    ProbeAbsmax("blk0 qRoped", qMh);
                    ProbeAbsmax("blk0 attnOut", attnOut);
                    ProbeAbsmax("blk0 mask", causalMask);
                }
                qMh.Dispose();
                kRepeated.Dispose();
                vRepeated.Dispose();
            }

            // 8. Reshape multi-head back to flat [B, S, Qd], then o_proj.
            Tensor attnFlat = new Tensor(qShape, DType.F32);
            // permute(0,2,1,3) is its own inverse when the S/H arguments are swapped.
            backend.Permute0213(attnFlat, attnOut, Hq, seqLen, D);
            attnOut.Dispose();

            Tensor attnProj = new Tensor(hShape, DType.F32);
            backend.Linear(attnProj, attnFlat, _oProj!, null);
            if (TeProbe && !_probedDetail) ProbeAbsmax("blk0 oProj", attnProj);
            attnFlat.Dispose();

            // 9. First residual.
            // Gemma 2 inserts a "sandwich" RMSNorm between attention output and the residual add
            // (post_attention_layernorm). Llama / Qwen skip this step.
            Tensor postAttnInput = attnProj;
            if (_config.HasFfnSandwichNorms)
            {
                Tensor sandwich = new Tensor(hShape, DType.F32);
                backend.RmsNorm(sandwich, attnProj, _postAttnNorm!, _config.RmsNormEps);
                attnProj.Dispose();
                postAttnInput = sandwich;
            }
            Tensor afterAttn = new Tensor(hShape, DType.F32);
            backend.Add(afterAttn, hidden, postAttnInput);
            postAttnInput.Dispose();

            // ── MLP sub-block (SwiGLU or GeGLU) ──────────────────────────
            // 10. Pre-mlp RMSNorm. For Gemma 2, this is `pre_feedforward_layernorm`; for Llama, it's
            // `post_attention_layernorm` (semantically the pre-MLP norm).
            Tensor preMlpScale = _config.HasFfnSandwichNorms ? _preFfnNorm! : _postAttnNorm!;
            Tensor preMlp = new Tensor(hShape, DType.F32);
            backend.RmsNorm(preMlp, afterAttn, preMlpScale, _config.RmsNormEps);

            // 11. Gate + Up projections, SiLU/GeluTanh(gate) * up, then Down projection.
            TensorShape mlpShape = new TensorShape(batch, seqLen, _config.IntermediateSize);
            Tensor gate = new Tensor(mlpShape, DType.F32);
            Tensor up = new Tensor(mlpShape, DType.F32);
            backend.Linear(gate, preMlp, _gateProj!, null);
            backend.Linear(up, preMlp, _upProj!, null);
            preMlp.Dispose();

            Tensor activated = new Tensor(mlpShape, DType.F32);
            if (_config.Activation == MlpActivation.GeluTanh)
                backend.Gelu(activated, gate);
            else
                backend.Silu(activated, gate);
            gate.Dispose();

            Tensor gated = new Tensor(mlpShape, DType.F32);
            backend.Mul(gated, activated, up);
            activated.Dispose();
            up.Dispose();

            Tensor mlpOut = new Tensor(hShape, DType.F32);
            backend.Linear(mlpOut, gated, _downProj!, null);
            if (TeProbe && !_probedDetail) { ProbeAbsmax("blk0 mlpOut", mlpOut); _probedDetail = true; }
            gated.Dispose();

            // 11b. Gemma 2: post-FFN sandwich norm before the residual add.
            Tensor postMlpInput = mlpOut;
            if (_config.HasFfnSandwichNorms)
            {
                Tensor sandwich = new Tensor(hShape, DType.F32);
                backend.RmsNorm(sandwich, mlpOut, _postFfnNorm!, _config.RmsNormEps);
                mlpOut.Dispose();
                postMlpInput = sandwich;
            }

            // 12. Second residual.
            Tensor result = new Tensor(hShape, DType.F32);
            backend.Add(result, afterAttn, postMlpInput);
            afterAttn.Dispose();
            postMlpInput.Dispose();

            return result;
        }

    }
}
