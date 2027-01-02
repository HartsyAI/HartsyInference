using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Ssm;

/// <summary>Qwen3.5 (<c>qwen35</c> GGUF arch) — a hybrid decoder, NOT a transformer or a pure recurrent model: most layers are Gated DeltaNet (a delta-rule linear attention), interleaved every <see cref="FullAttentionInterval"/>-th layer with a REGULAR causal self-attention layer (GQA + partial RoPE + KV cache, Qwen3-style QK-norm, plus a fused query+gate projection unique to this arch).</summary>
/// <remarks>Image input supplies its own multimodal RoPE rows (<see cref="ForwardEmbedsHidden(IBackend, Tensor, int, Tensor?, Tensor?)"/>,
/// built from <see cref="MropeSection"/>). Text-only: the GGUF's 4-section M-RoPE degenerates to a single partial-rotary RoPE (<see cref="RotaryDim"/> = sum of the 4 sections × 2) since every section gets the same position for non-multimodal input. Ported from llama.cpp's <c>src/models/{qwen35.cpp, delta-net-base.cpp}</c> (no local reference model existed at implementation time). Linear projections run through <see cref="IBackend"/>; the conv/delta-rule/gated-norm run host-side, matching every other recurrent model in this namespace (<see cref="Mamba2Model"/> et al.).</remarks>
public sealed unsafe partial class Qwen35Model : IDisposable, ISsmModel, ISsmGraphDecodable, IExpertOffloadTarget
{
    private readonly GgufModelLoader.LoadedGgufModel? _handle;
    private readonly List<Tensor> _ownedTensors = [];

    /// <summary>Private GGUF conversions released by <see cref="Dispose"/>. The loader retains the
    /// original allocations even when a projection is split into views. This excludes the borrowed
    /// checkpoint, separate projector, recurrent state and KV storage. Read under the model slot lock.</summary>
    internal IReadOnlyList<Tensor> OwnedGgufWeights =>
        _handle is not null && Volatile.Read(ref _disposed) == 0 ? _ownedTensors : [];

    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private bool _headless;   // an untied HuggingFace build whose caller projects the hidden states itself

    public IEnumerable<Tensor> EnumerateWeights()
    {
        // Skip the host-only F32 embed copy and the stacked `_exps` tensors (their per-expert views, yielded via the
        // MoE blocks below, are what the Linear path actually uses — preloading the stacked form too would double the
        // upload). Dense models have no `_exps` keys and no MoE blocks, so this reduces to the original set. With a
        // separate output head the embedding table is only gathered on the host, so it stays off the device too.
        bool untiedHead = _headless || Has("output.weight");
        // A Loop checkpoint's repeated slots alias one physical tensor under several keys; the device must see it once.
        HashSet<Tensor> yielded = new(ReferenceEqualityComparer.Instance);
        foreach (KeyValuePair<string, Tensor> kv in _w)
        {
            if (kv.Key == "__embed_f32" || kv.Key.Contains("_exps", StringComparison.Ordinal)) continue;
            if (untiedHead && kv.Key == "token_embd.weight") continue;
            if (yielded.Add(kv.Value)) yield return kv.Value;
        }
        foreach (Tensor t in _mhcDeviceTensors) yield return t;   // the mHC routers and their constants
        if (_moe is not null)
            foreach (MoeFeedForward? ff in _moe)
                if (ff is not null)
                    foreach (Tensor t in ff.EnumerateWeights()) yield return t;
    }

    /// <summary><see cref="EnumerateWeights"/> arranged for <see cref="IBackend.PreloadWeightGroups"/>: each MoE layer's routed
    /// experts as one group per projection, so the device-routed expert kernels find them resident, and every other weight
    /// as a group of one.</summary>
    /// <param name="includeExperts">Include the routed experts; false when an expert offload owns their residency.</param>
    public IEnumerable<IReadOnlyList<Tensor>> EnumerateWeightGroups(bool includeExperts = true)
    {
        HashSet<Tensor> grouped = new(ReferenceEqualityComparer.Instance);
        foreach (MoeFeedForward? ff in _moe)
        {
            if (ff is null) continue;
            foreach (IReadOnlyList<Tensor> group in ff.EnumerateExpertGroups())
            {
                foreach (Tensor t in group) grouped.Add(t);
                if (includeExperts) yield return group;
            }
        }
        foreach (Tensor t in EnumerateWeights())
        {
            if (!grouped.Contains(t)) yield return [t];
        }
    }

    /// <inheritdoc/>
    public int ExpertHiddenSize => DModel;

    /// <inheritdoc/>
    public int ExpertIntermediateSize => Array.Find(_moe, static ff => ff is not null)?.IntermediateSize ?? 0;

    /// <summary>Every routed expert projection of every MoE layer.</summary>
    public IEnumerable<Tensor> EnumerateExpertWeights()
    {
        foreach (MoeFeedForward? ff in _moe)
        {
            if (ff is null) continue;
            foreach (IReadOnlyList<Tensor> group in ff.EnumerateExpertGroups())
                foreach (Tensor t in group) yield return t;
        }
    }

    /// <summary>Routes every MoE layer's experts through <paramref name="offload"/> (see <see cref="MoeFeedForward.AttachOffload"/>);
    /// returns each MoE layer with its expert count, for seeding the cache.</summary>
    public IReadOnlyList<(int Layer, int ExpertCount)> AttachExpertOffload(MoeExpertOffload offload)
    {
        ArgumentNullException.ThrowIfNull(offload);
        List<(int, int)> layers = [];
        for (int i = 0; i < _moe.Length; i++)
        {
            if (_moe[i] is not MoeFeedForward ff) continue;
            ff.AttachOffload(offload, i);
            layers.Add((i, ff.NumExperts));
        }
        return layers;
    }

    private readonly bool[] _isLinear;   // per-layer: true = Gated DeltaNet, false = regular attention
    // qwen35moe: per-(trunk-)layer MoE FFN (null on a dense-tier model). _isMoe keeps MoE models off graph decode: the
    // host-routed experts' top-k read cannot live inside a captured CUDA graph.
    private readonly MoeFeedForward?[] _moe;
    private readonly bool _isMoe;
    /// <inheritdoc/>
    public bool GraphDecodeReady => !_isMoe && _injection is null;   // the boundary's initial state is read on the host, one row per position

    // Gated DeltaNet per-layer recurrent state (null for regular-attention layers). Carried across calls so
    // ForwardLastLogits can be fed only the NEW tokens each call, same contract as every other ISsmModel.
    // _convHistory[i]: last (ConvKernel-1) pre-conv rows of the fused QKV projection (causal conv left context).
    // _deltaState[i]: the [S_v, S_v] per-head state matrix, flattened [NumVHeads * S_v * S_v].
    private readonly float[]?[] _convHistory;
    private readonly float[]?[] _deltaState;
    // The state tensors every prefill and decode pass reads and advances in place (lazily created, then resident on
    // the backend); the host arrays above hold the reset state they are seeded from — see EnsureStateOnDevice.
    private readonly Tensor?[] _convHistT;
    private readonly Tensor?[] _deltaStateT;
    private readonly bool[] _stateOnDevice;
    // Regular-attention layers' KV cache (unused slots for linear-attn layers are simply never touched).
    // ISsmModel has no "expected max length" input, so this is a practical fixed cap, not a general solution.
    internal const int MaxAttnSeqLen = 8192;
    private FixedKvCache _kvCache;
    private readonly int _baseContext;   // the capacity the model was built with: a reservation never goes below it, so a request that fits it runs on the cache it always had
    private readonly AttentionLayer? _attn;   // the attention operator and KV stage of every full-attention layer; null when there are none
    private int _pos;
    private int _disposed;

    public GgufMetadata Metadata => _handle?.Metadata ?? throw new NotSupportedException("A model built from HuggingFace weights has no GGUF metadata.");
    public int DModel { get; }
    public int NumLayers { get; }
    public int VocabSize { get; }
    public float Eps { get; }
    public int FullAttentionInterval { get; }

    // Regular-attention layer dims.
    public int NumHeads { get; }
    public int NumKvHeads { get; }
    public int AttnHeadDim { get; }      // n_embd_head_k / n_embd_head_v
    public int RotaryDim { get; }        // sum(rope.dimension_sections) * 2 — text-only M-RoPE degenerate case
    public float RopeTheta { get; }

    /// <summary>The family's multimodal RoPE split when a checkpoint does not carry one: 32 frequency pairs over the temporal,
    /// height and width axes, interleaved.</summary>
    public static IReadOnlyList<int> DefaultMropeSection { get; } = [11, 11, 10];

    /// <summary>Frequency pairs per M-RoPE axis (temporal, height, width), from <c>rope.dimension_sections</c> or the config;
    /// what image input needs to place vision tokens (text-only input never reads it).</summary>
    public IReadOnlyList<int> MropeSection { get; private set; } = DefaultMropeSection;

    /// <summary>Whether the M-RoPE axes interleave across frequency pairs (always so for Qwen3.5 GGUFs).</summary>
    public bool MropeInterleaved { get; private set; } = true;

    // Gated DeltaNet layer dims.
    public int ConvKernel { get; }
    public int HeadKDim { get; }         // ssm.state_size (S_k == S_v for every known qwen35 checkpoint)
    public int HeadVDim { get; }
    public int NumKHeads { get; }        // ssm.group_count
    public int NumVHeads { get; }        // ssm.time_step_rank
    private int KeyDim => HeadKDim * NumKHeads;
    private int ValueDim => HeadVDim * NumVHeads;
    private int ConvDim => KeyDim * 2 + ValueDim;
    private int KHeadsPerVHead => NumVHeads / NumKHeads;   // repeat factor when NumKHeads < NumVHeads

    private Qwen35Model(GgufModelLoader.LoadedGgufModel? handle, IReadOnlyDictionary<string, Tensor> w,
        int dModel, int layers, int vocab, float eps, int fullAttnInterval, bool[]? recrOverride,
        int numHeads, int numKvHeads, int attnHeadDim, int rotaryDim, float ropeTheta,
        int convK, int headKDim, int headVDim, int numKHeads, int numVHeads, MoeFeedForward?[] moe, int maxAttnSeqLen = MaxAttnSeqLen)
    {
        _handle = handle; _w = w;
        _moe = moe; _isMoe = Array.Exists(moe, m => m is not null);
        DModel = dModel; NumLayers = layers; VocabSize = vocab; Eps = eps <= 0f ? 1e-6f : eps;
        FullAttentionInterval = fullAttnInterval;
        NumHeads = numHeads; NumKvHeads = numKvHeads; AttnHeadDim = attnHeadDim;
        RotaryDim = rotaryDim; RopeTheta = ropeTheta;
        ConvKernel = convK; HeadKDim = headKDim; HeadVDim = headVDim; NumKHeads = numKHeads; NumVHeads = numVHeads;

        _isLinear = new bool[layers];
        for (int i = 0; i < layers; i++)
            _isLinear[i] = recrOverride is { Length: > 0 } ? recrOverride[i] : (i + 1) % fullAttnInterval != 0;

        _convHistory = new float[layers][];
        _deltaState = new float[layers][];
        _convHistT = new Tensor?[layers];
        _deltaStateT = new Tensor?[layers];
        _stateOnDevice = new bool[layers];
        for (int i = 0; i < layers; i++)
        {
            if (!_isLinear[i]) continue;
            _convHistory[i] = new float[(convK - 1) * ConvDim];
            _deltaState[i] = new float[NumVHeads * HeadVDim * HeadVDim];
        }
        _kvCache = new FixedKvCache(layers, 1, numKvHeads, attnHeadDim, maxAttnSeqLen);
        _baseContext = maxAttnSeqLen;
        if (Array.Exists(_isLinear, linear => !linear))
        {
            _attn = new AttentionLayer(new AttentionLayerConfig
            {
                Heads = numHeads, KvHeads = numKvHeads, HeadDim = attnHeadDim, ComputeDType = DType.F32, Scale = 1f / MathF.Sqrt(attnHeadDim),
            });
        }
    }

    /// <summary>Zeroes every layer's carried state (Gated DeltaNet matrices + conv history) and the KV cache — call before the first <see cref="ForwardLastLogits"/> of a new generation.</summary>
    public void ResetState()
    {
        foreach (float[]? h in _convHistory) if (h is not null) Array.Clear(h);
        foreach (float[]? s in _deltaState) if (s is not null) Array.Clear(s);
        // The zeroed host arrays are now the state; a device mirror from the last generation must not be read back over them.
        Array.Clear(_stateOnDevice);
        _kvCache.Reset();
        _pos = 0;
        RopePositionOffset = 0;
    }

    /// <summary>Tokens the full-attention KV cache holds now: the capacity the model was built with (8 192 for a GGUF load) until <see cref="ReserveContext"/> raised it for a longer request.</summary>
    public int ContextCapacity => _kvCache.MaxSequenceLength;

    /// <summary>The element type of the KV cache now (F32, or F16 after a long prompt on a backend that attends over F16).</summary>
    public DType KvStorageDType => _kvCache.StorageDType;

    /// <summary>Borrowed for memory accounting while the model is idle. A new reservation may replace it.</summary>
    internal FixedKvCache ContextCache => _kvCache;

    /// <summary>The managed state arrays exist at load. Their tensor mirrors appear on first use and survive a reset.</summary>
    internal IEnumerable<Tensor> RecurrentMirrors()
    {
        for (int i = 0; i < _convHistT.Length; i++)
        {
            if (_convHistT[i] is { } history) yield return history;
            if (_deltaStateT[i] is { } state) yield return state;
        }
    }

    /// <summary>The context length the GGUF declares (<c>context_length</c>); a reservation never goes past it. <see cref="int.MaxValue"/> when the model has none (a checkpoint loaded from tensors).</summary>
    public int ContextLimit { get; internal set; } = int.MaxValue;

    /// <summary>The capacity the model was built with (8 192 for a GGUF load): the context graph decode runs in, because it captures fixed buffers and cannot grow them.</summary>
    public int BuiltContext => _baseContext;

    private int EffectiveLimit => Math.Max(ContextLimit, _baseContext);

    private InvalidOperationException PastTheContext(long tokens) =>
        new($"The conversation is {tokens:N0} tokens, past this model's context of {EffectiveLimit:N0}. Shorten the prompt or the reply limit (max tokens).");

    /// <summary>Choose KV precision from the padded prompt. Reply growth preserves the chosen type.</summary>
    internal static bool UseF16KvCache(bool supportsF16KvCache, int promptTokens, int builtContext, bool? preference) =>
        supportsF16KvCache && (preference ?? ((long)promptTokens + 8 > builtContext));

    /// <summary>Sizes the KV cache for a generation from a prompt of <paramref name="promptTokens"/> tokens that may go on for <paramref name="replyTokens"/> more (0 when the caller leaves it
    /// to <see cref="EnsureRoom"/> to grow the cache as the reply needs it; a reply budget is counted up to 8 192 tokens, so a request asking for a million does not size the cache for it).
    /// <list type="bullet"><item>A prompt that fits the built capacity keeps the F32 cache it always had, so the output of a request that stays within it is unchanged whatever its reply budget.</item>
    /// <item>A longer prompt gets a cache of its own size (to a multiple of 1 024) in F16 where the backend can attend over F16 (a 12 GB card holds about 4x the context of the F32
    /// cache). <c>vram.textKvF16=true</c> asks for F16 at every length and <c>false</c> keeps F32 at every length.</item>
    /// <item>The cache returns to the built size on the next short request (the freed device buffers go back to the allocator pool, not to the driver); the rope tables of graph decode only grow.</item></list>
    /// Call after <see cref="ResetState"/>: the cache must be empty. The size is checked against the free device memory before anything is allocated, and a context the card cannot hold is
    /// refused in plain words instead of paging into shared memory.</summary>
    public void ReserveContext(int promptTokens, int replyTokens, IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (_pos != 0 || _kvCache.CurrentLength != 0) throw new InvalidOperationException("The context is reserved on an empty cache: call ResetState first.");
        if ((long)promptTokens + 8 > EffectiveLimit) throw PastTheContext(promptTokens);
        long wanted = (long)promptTokens + Math.Clamp(replyTokens, 0, 8192) + 8;
        long rounded = wanted <= _baseContext ? _baseContext : (wanted + 1023) / 1024 * 1024;
        int capacity = (int)Math.Min(rounded, EffectiveLimit);
        bool f16 = UseF16KvCache(backend.SupportsF16KvCache, promptTokens, _baseContext, EngineKnobs.TextKvF16.Value);
        DType dtype = f16 ? DType.F16 : DType.F32;
        if (capacity == _kvCache.MaxSequenceLength && _kvCache.StorageDType == dtype) return;
        ReplaceCache(backend, capacity, dtype, copy: false);
    }

    /// <summary>Makes room for <paramref name="tokens"/> more tokens in the KV cache, growing it (to 1.5 times, at least what is needed, in the dtype it has) when the reply outgrows what
    /// <see cref="ReserveContext"/> sized. The committed rows move on the backend; a context past the model's limit is refused in plain words.</summary>
    private void EnsureRoom(IBackend backend, int tokens)
    {
        int needed = _kvCache.CurrentLength + tokens;
        if (needed <= _kvCache.MaxSequenceLength) return;
        if (needed > EffectiveLimit) throw PastTheContext(needed);
        long grown = Math.Max(needed, (long)_kvCache.MaxSequenceLength * 3 / 2);
        int capacity = (int)Math.Min(Math.Min((grown + 1023) / 1024 * 1024, EffectiveLimit), int.MaxValue / 2);
        ReplaceCache(backend, Math.Max(capacity, needed), _kvCache.StorageDType, copy: true);
    }

    /// <summary>Refuses a KV cache that does not fit the <paramref name="freeBytes"/> of device memory (0 or less means the backend does not report any, so nothing is refused).</summary>
    internal static void RequireKvFits(int capacity, DType dtype, long bytes, long freeBytes)
    {
        if (freeBytes > 0 && bytes > freeBytes)
            throw new InvalidOperationException(
                $"A context of {capacity:N0} tokens needs {bytes / 1073741824.0:F1} GiB of KV cache ({(dtype == DType.F16 ? "F16" : "F32")}) and the device has {freeBytes / 1073741824.0:F1} GiB free. " +
                "Shorten the prompt or the reply limit (max tokens), or free GPU memory.");
    }

    private void ReplaceCache(IBackend backend, int capacity, DType dtype, bool copy)
    {
        int attentionLayers = 0;
        for (int i = 0; i < _isLinear.Length; i++) if (!_isLinear[i]) attentionLayers++;
        long bytes = (long)attentionLayers * 2 * NumKvHeads * AttnHeadDim * capacity * (dtype == DType.F16 ? 2 : 4);
        if (!copy)
        {
            // ReserveContext requires an empty cache. Install a usable fallback before releasing the
            // old buffers: even trimming, probing or constructing the requested cache can fail. These
            // are lazy descriptors only, so this does not allocate a second host or device cache.
            FixedKvCache previous = _kvCache;
            _kvCache = new FixedKvCache(NumLayers, 1, NumKvHeads, AttnHeadDim, _baseContext);
            previous.Dispose();
            backend.TrimMemoryPool();
            RequireKvFits(capacity, dtype, bytes, backend.FreeMemoryBytes());
            if (capacity == _baseContext && dtype == DType.F32) return;
            FixedKvCache fallback = _kvCache;
            _kvCache = new FixedKvCache(NumLayers, 1, NumKvHeads, AttnHeadDim, capacity, dtype);
            fallback.Dispose();
            return;
        }
        // A growth keeps the old cache until the rows are copied, so the new one must fit beside it; a refusal leaves the old cache as it was.
        RequireKvFits(capacity, dtype, bytes, backend.FreeMemoryBytes());
        FixedKvCache grown = _kvCache.CopyWithCapacity(capacity);
        _kvCache.Dispose();
        _kvCache = grown;
    }

    /// <summary>Gathers token embeddings for <paramref name="ids"/> into <paramref name="dst"/> (<c>[1, ids.Count, DModel]</c>, host F32) from the F32 embedding copy — the text-token half of a VLM's spliced <c>[pre][image][post]</c> embedding sequence (image rows are memcpy'd in by the caller).</summary>
    public void EmbedLookup(Tensor dst, IReadOnlyList<int> ids)
    {
        int d = DModel;
        float* dp = (float*)dst.DataPointer;
        // A GGUF load keeps an F32 copy for the gather; a HuggingFace load reads the stored table's rows directly.
        Tensor table = _w.TryGetValue("__embed_f32", out Tensor? f32) ? f32 : W("token_embd.weight");
        // A table kept in its GGUF quantization (SenseNova-Loop) is decoded one row at a time: rows are whole blocks of the codec.
        IGgufCodec? codec = table.DType.IsQuantized ? GgufCodecRegistry.Get(table.DType) : null;
        long rowBytes = codec is null ? 0 : (long)d / table.DType.BlockElementCount * table.DType.BlockByteSize;
        if (codec is not null && d % table.DType.BlockElementCount != 0)
            throw new NotSupportedException($"The {table.DType} embedding rows of {d} values are not whole blocks.");
        for (int s = 0; s < ids.Count; s++)
        {
            if ((uint)ids[s] >= (uint)VocabSize) throw new ArgumentOutOfRangeException(nameof(ids), $"Token id {ids[s]} is outside the {VocabSize}-token vocabulary.");
            if (codec is not null) codec.DequantizeToF32((byte*)table.DataPointer + ids[s] * rowBytes, dp + (long)s * d, d);
            else CopyEmbeddingRow(table, ids[s], d, dp + (long)s * d);
        }
    }

    /// <summary>Runs <paramref name="embeds"/> (<c>[1, seq, DModel]</c> host F32, not consumed) through every layer, continuing the
    /// carried state, and returns every position's final-norm hidden state <c>[1, seq, DModel]</c> (caller owns).</summary>
    public Tensor ForwardEmbedsHidden(IBackend backend, Tensor embeds, int seq) => ForwardEmbedsHidden(backend, embeds, seq, null, null);

    /// <summary><see cref="ForwardEmbedsHidden(IBackend, Tensor, int)"/> with the full-attention layers rotated by caller-built
    /// rows <paramref name="ropeCos"/>/<paramref name="ropeSin"/> (host F32 <c>[1, seq, AttnHeadDim]</c>, split-half over the
    /// first <see cref="RotaryDim"/> channels) instead of the sequence positions: multimodal RoPE, where text after an image
    /// resumes at a position past its grid. Causality and the cache still follow the sequence index.</summary>
    /// <remarks>The model does not rescale caller rows: they must already carry this model's RoPE scaling, which
    /// <see cref="BuildMultimodalRope"/> applies. A YaRN model (SenseNova-Loop) given unscaled rows rotates without YaRN and gives wrong output
    /// with no error, so build rows through <see cref="BuildMultimodalRope"/> rather than by hand.</remarks>
    public Tensor ForwardEmbedsHidden(IBackend backend, Tensor embeds, int seq, Tensor? ropeCos, Tensor? ropeSin)
    {
        ArgumentNullException.ThrowIfNull(embeds);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seq);
        if (embeds.ElementCount < (long)seq * DModel) throw new ArgumentException($"Embeddings hold fewer than {seq} rows of {DModel}.", nameof(embeds));
        if ((ropeCos is null) != (ropeSin is null))
            throw new ArgumentException("RoPE cosines and sines come together.", nameof(ropeSin));
        if (ropeCos is not null && (ropeCos.ElementCount != (long)seq * AttnHeadDim || ropeSin!.ElementCount != ropeCos.ElementCount))
            throw new ArgumentException($"RoPE rows must be [1, {seq}, {AttnHeadDim}], got {ropeCos.Shape} and {ropeSin!.Shape}.", nameof(ropeCos));
        int d = DModel;
        Tensor h = new(new TensorShape(1, seq, d), DType.F32);
        Buffer.MemoryCopy((void*)embeds.DataPointer, (void*)h.DataPointer, (long)seq * d * 4, (long)seq * d * 4);
        return RunTrunk(backend, h, seq, ropeCos, ropeSin);
    }

    /// <summary>Projects <paramref name="rows"/> hidden rows (<c>[1, rows, DModel]</c>) to vocabulary logits <c>[1, rows, VocabSize]</c> (caller owns).</summary>
    public Tensor ProjectLogits(IBackend backend, Tensor hidden, int rows)
    {
        Tensor logits = new(new TensorShape(1, rows, VocabSize), DType.F32);
        backend.Linear(logits, hidden, HeadWeight, null);
        return logits;
    }

    /// <summary>Maps one qwen35moe layer's raw GGUF MoE tensors to the HF-style names <see cref="MoeFeedForward.LoadWeights"/> expects, splitting the stacked experts into per-expert quant views (reuses the same [E·out, in] flatten + byte-range slice as the transformer path).</summary>
    private static Dictionary<string, Tensor> BuildMoeLayerWeights(IReadOnlyDictionary<string, Tensor> w, int li, int e, int inter, int hidden,
        GgufOutputScales outputScales)
    {
        string b = $"blk.{li}";
        Dictionary<string, Tensor> lw = new(StringComparer.Ordinal) { [$"{b}.mlp.gate.weight"] = w[$"{b}.ffn_gate_inp.weight"] };
        // A trained per-expert bias (a llama.cpp router patch writes it as exp_probs_b) steers which experts are picked, never their weights.
        if (w.TryGetValue($"{b}.exp_probs_b.bias", out Tensor? selectionBias))
            lw[$"{b}.mlp.gate.e_score_correction_bias"] = selectionBias;
        SplitExpertsInto(lw, w, $"{b}.ffn_gate_exps.weight", $"{b}.mlp.experts.{{0}}.gate_proj.weight", e, inter, hidden, outputScales);
        SplitExpertsInto(lw, w, $"{b}.ffn_up_exps.weight", $"{b}.mlp.experts.{{0}}.up_proj.weight", e, inter, hidden, outputScales);
        SplitExpertsInto(lw, w, $"{b}.ffn_down_exps.weight", $"{b}.mlp.experts.{{0}}.down_proj.weight", e, hidden, inter, outputScales);
        if (w.ContainsKey($"{b}.ffn_up_shexp.weight"))
        {
            lw[$"{b}.mlp.shared_expert.gate_proj.weight"] = w[$"{b}.ffn_gate_shexp.weight"];
            lw[$"{b}.mlp.shared_expert.up_proj.weight"] = w[$"{b}.ffn_up_shexp.weight"];
            lw[$"{b}.mlp.shared_expert.down_proj.weight"] = w[$"{b}.ffn_down_shexp.weight"];
            // Shared-expert sigmoid gate: a 1-logit-per-token projection stored as a rank-1 [hidden] (dequantized to
            // F32 above); MoeFeedForward's router Project wants a [1, hidden] weight, so relabel the vector.
            if (w.TryGetValue($"{b}.ffn_gate_inp_shexp.weight", out Tensor? sg))
                lw[$"{b}.mlp.shared_expert_gate.weight"] = sg.Shape.Rank == 1 ? sg.Reshape(new TensorShape(1, (int)sg.Shape[0])) : sg;
        }
        return lw;
    }

    /// <summary>The output head matrix <c>[vocab, DModel]</c>: <c>output.weight</c> when the file has an untied head, else the token embedding.</summary>
    public Tensor HeadTable => HeadWeight;

    /// <summary>True when the output head is its own matrix (<c>output.weight</c>) rather than the token embedding.</summary>
    public bool HasUntiedHead => !_headless && Has("output.weight");

    /// <summary>True when every routed layer picks its experts on a trained selection bias (and not on the router scores alone).</summary>
    public bool RoutesWithSelectionBias => _moe.Length > 0 && _moe.All(static ff => ff is not null && ff.HasSelectionBias);

    /// <summary>Splits one stacked GGUF expert tensor into per-expert views (<see cref="StackedExperts.Split"/>); the stacked source stays in <paramref name="w"/>.</summary>
    private static void SplitExpertsInto(Dictionary<string, Tensor> dst, IReadOnlyDictionary<string, Tensor> w,
        string stackedKey, string targetFormat, int e, int outDim, int inDim, GgufOutputScales outputScales)
    {
        if (!w.TryGetValue(stackedKey, out Tensor? stacked)) return;
        StackedExperts.Split(dst, stacked, targetFormat, e, outDim, inDim);
        if (outputScales.TakeStack(stackedKey, e) is { } perExpert) StackedExperts.ScaleViews(dst, targetFormat, perExpert);
    }

    /// <param name="maxSequenceLength">Tokens the full-attention KV caches hold; the default is the fixed 8192 every earlier caller got.</param>
    /// <param name="dequantizeToF32">Expands every quantized weight to F32 at load, for a backend that cannot multiply by quantized weights (the CPU).
    /// The expansion is the whole model in F32, so it is for a backend that can hold that; the engine checks the host RAM first.</param>
    public static Qwen35Model Load(string ggufPath, int maxSequenceLength = MaxAttnSeqLen, bool dequantizeToF32 = false) =>
        Load(ggufPath, maxSequenceLength, dequantizeToF32, null);

    /// <summary>Whether the backend needs this stored projection widened at load.</summary>
    public static bool ExpandProjection(DType type, bool expandAll, IReadOnlySet<DType>? supported) =>
        type.IsQuantized && (expandAll || (supported is not null && !supported.Contains(type)));

    /// <summary>Host math reads vectors, convolution kernels and MoE routing projections as single precision.</summary>
    public static bool NeedsHostFloat(string name, int rank) =>
        name.Contains("ssm_conv1d", StringComparison.Ordinal)
        || MoeFeedForward.IsGgufRouter(name)
        || (rank != 2 && !name.Contains("_exps", StringComparison.Ordinal));

    /// <summary>Whether the embedding gather needs a second, host-side table.</summary>
    public static bool NeedsEmbeddingCopy(DType type, bool loop) =>
        type != DType.F32 && type != DType.F16 && type != DType.BF16 && !(type.IsQuantized && loop);

    /// <summary>Loads with the device's exact packed format set.</summary>
    internal static Qwen35Model Load(string ggufPath, int maxSequenceLength, bool dequantizeToF32, IReadOnlySet<DType>? supported,
        bool packedGather = false)
    {
        // QUANT-RESIDENT load (2026-07-24): weights stay in their GGUF quantization so every
        // backend.Linear dispatches the fused quant GEMV / dp4a decode paths — the previous
        // LoadDequantized(F32) build ran all Linears on F32 weights (6× the bytes; no dp4a).
        // RelabelRank2ToPyTorchOrder is a pure metadata swap (GGUF rank-2 bytes are already
        // [out, in]), so it is quant-safe — unlike the old memcpy Relabel, which was F32-only.
        GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(ggufPath);
        // The F32 copies made by the expansion are owned by the model (disposed with it), and freed here if the load fails.
        List<Tensor> expanded = [];
        List<Tensor> converted = [];
        Qwen35Model? model = null;
        try
        {
            Dictionary<string, Tensor> w = GgufModelLoader.RelabelRank2ToPyTorchOrder(handle.Weights);
            if (dequantizeToF32 || supported is not null)
            {
                foreach (string key in w.Keys.ToList())
                {
                    if (!ExpandProjection(w[key].DType, dequantizeToF32, supported)) continue;
                    Tensor f32 = GgufDequantizer.Dequantize(w[key], DType.F32);
                    expanded.Add(f32);
                    w[key] = f32;
                }
            }
            // Per-tensor output scales of an NVFP4 file (llama.cpp 66a3b01b writes one beside every weight it repacks, and multiplies that
            // weight's product by it) fold into the F32 expansion; a weight that stays packed carries its scale (a per-expert one on each expert's view).
            GgufOutputScales outputScales = GgufOutputScales.Fold(w, expanded);
            // Host-consumed / non-Linear tensors must be F32:
            //  - every rank-1 tensor (norm weights, ssm_a, ssm_dt.bias — RmsNorm and the host SSM
            //    math read them as float*),
            //  - ssm_conv1d.weight (host conv loop; ALSO restored to its original GGUF labeling,
            //    which the conv indexing comments assume — taken from the pre-relabel dict).
            foreach (string key in w.Keys.ToList())
            {
                if (key.Contains("ssm_conv1d", StringComparison.Ordinal))
                {
                    Tensor conv = handle.Weights[key];
                    w[key] = conv.DType == DType.F32 ? conv
                        : conv.DType.IsQuantized ? GgufDequantizer.Dequantize(conv, DType.F32)
                        : conv.CastTo(DType.F32);
                    if (!ReferenceEquals(w[key], conv)) converted.Add(w[key]);
                }
                else if (NeedsHostFloat(key, w[key].Shape.Rank) && w[key].DType != DType.F32)
                {
                    // Stacked MoE expert tensors (`ffn_*_exps`, rank-3) are the ONE exception: they stay quantized so
                    // the per-expert Linears keep the dp4a path — dequantizing 256 experts to F32 would be ruinous
                    // (35B → ~140GB). They are split into per-expert quant views below (quant-safe byte-range slices).
                    Tensor t = w[key];
                    w[key] = t.DType.IsQuantized ? GgufDequantizer.Dequantize(t, DType.F32) : t.CastTo(DType.F32);
                    converted.Add(w[key]);
                }
            }
            // Embedding gather runs host-side over F32 rows: keep a dedicated F32 copy; the dict
            // entry stays QUANT so the (tied) lm-head Linear uses the fused quant GEMV.
            // A SenseNova-Loop model never graph-decodes (its mHC runs on the host), so nothing else needs the whole table in F32 and a gather
            // dequantizes just the rows it reads: 4 GB of host memory the 9B file does not take.
            Tensor embQ = w["token_embd.weight"];
            bool loopGather = string.Equals(handle.Metadata.GetString("general.architecture"), SenseNovaLoopArchitecture,
                StringComparison.OrdinalIgnoreCase);
            if (embQ.DType == DType.F32) w["__embed_f32"] = embQ;
            else if (NeedsEmbeddingCopy(embQ.DType, loopGather || packedGather))
            {
                Tensor embF32 = embQ.DType.IsQuantized ? GgufDequantizer.Dequantize(embQ, DType.F32) : embQ.CastTo(DType.F32);
                converted.Add(embF32);
                w["__embed_f32"] = embF32;
            }
            GgufMetadata m = handle.Metadata;
            // "qwen35" (dense) or "qwen35moe" — the same hybrid GDN/full-attention trunk; qwen35moe adds a routed MoE
            // FFN + gated shared expert on every trunk layer (built below) and appends an MTP/NextN draft block.
            string arch = (m.GetString("general.architecture") ?? "qwen35").ToLowerInvariant();
            int dModel = (int)m.GetUInt32($"{arch}.embedding_length");
            // block_count includes the appended MTP/NextN block(s); exclude them from the executed trunk.
            int nextn = (int)m.GetUInt32($"{arch}.nextn_predict_layers", m.GetUInt32($"{arch}.nextn.predict_layers", 0u));
            int layers = (int)m.GetUInt32($"{arch}.block_count") - nextn;
            int vocab = (int)w["token_embd.weight"].Shape[0];   // relabeled to [vocab, dModel]
            float eps = m.GetFloat32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
            int fullAttnInterval = (int)m.GetUInt32($"{arch}.full_attention_interval", 4u);
            bool[]? recrOverride = m.GetBoolArray($"{arch}.attention.recurrent_layers");

            int numHeads = (int)m.GetUInt32($"{arch}.attention.head_count");
            int numKvHeads = (int)m.GetUInt32($"{arch}.attention.head_count_kv", (uint)numHeads);
            int attnHeadDim = (int)m.GetUInt32($"{arch}.attention.key_length", 0u);
            if (attnHeadDim == 0) attnHeadDim = dModel / numHeads;
            // Text-only M-RoPE degenerate case: every section gets the same position, so the 4-section split
            // collapses into one ordinary partial-rotary table spanning rope.dimension_count dims.
            int rotaryDim = (int)m.GetUInt32($"{arch}.rope.dimension_count", 0u);
            float ropeTheta = m.GetFloat32($"{arch}.rope.freq_base", 10_000_000f);

            int convK = (int)m.GetUInt32($"{arch}.ssm.conv_kernel");
            int headKvDim = (int)m.GetUInt32($"{arch}.ssm.state_size");   // S_k == S_v for every known checkpoint
            int numKHeads = (int)m.GetUInt32($"{arch}.ssm.group_count");
            int numVHeads = (int)m.GetUInt32($"{arch}.ssm.time_step_rank");
            int dInner = (int)m.GetUInt32($"{arch}.ssm.inner_size");
            int headVDim = dInner / numVHeads;

            // qwen35moe: every trunk layer carries a routed MoE FFN (256 experts, top-8, SOFTMAX + top-k renorm —
            // hardcoded in llama.cpp, not emitted as metadata) plus an always-on sigmoid-gated shared expert. The
            // hybrid attention path is identical to the dense tier, so only the FFN differs.
            MoeFeedForward?[] moe = new MoeFeedForward?[layers];
            int expertCount = (int)m.GetUInt32($"{arch}.expert_count", 0u);
            if (expertCount > 0 && arch == SenseNovaLoopArchitecture)
                throw new NotSupportedException("A SenseNova-Loop GGUF with routed experts is not supported (the dense Loop trunk only).");

            // SenseNova-Loop: execution slots with shared weights, hyper-connection routers, tiled value heads and fused projections.
            // Plain qwen35 / qwen35moe files get the same value-head untile and fused-projection split below (llama.cpp's converter writes both for them
            // too); no RoPE scaling is applied to them.
            SenseNovaLoopConfig? loop = null;
            Dictionary<int, MhcRouterWeights>? routers = null;
            RopeScaling ropeScaling = RopeScaling.None;
            bool[]? slotRecr = recrOverride;
            if (arch == SenseNovaLoopArchitecture)
            {
                loop = ReadSenseNovaLoop(m, arch, layers);
                bool[] linear = SenseNovaLinearLayers(loop, recrOverride, fullAttnInterval);
                slotRecr = linear;
                routers = PrepareSenseNovaWeights(w, handle.Weights, loop, linear, numKHeads, numVHeads, headKvDim, headVDim, convK, converted);
                ropeScaling = ReadGgufRopeScaling(m, arch);
            }
            else
            {
                PreparePlainLinearAttention(w, handle.Weights, layers, numKHeads, numVHeads, headKvDim, headVDim, convK, converted);
            }

            // After the untile, which replaces the tensors it moves: a scale set earlier would stay on the superseded view.
            outputScales.ApplyToTensors(w, converted);
            if (expertCount > 0)
            {
                int expertFfn = (int)m.GetUInt32($"{arch}.expert_feed_forward_length", 0u);
                if (expertFfn == 0 && w.TryGetValue("blk.0.ffn_up_exps.weight", out Tensor? ux0) && ux0.Shape.Rank == 3)
                    expertFfn = (int)ux0.Shape[1];
                // The router bias is per file, not per arch: a plain Qwen3.5-MoE has none and routes on the softmax probabilities.
                int biasedLayers = 0;
                for (int li = 0; li < layers; li++) if (w.ContainsKey($"blk.{li}.exp_probs_b.bias")) biasedLayers++;
                if (biasedLayers != 0 && biasedLayers != layers)
                    throw new InvalidDataException($"{biasedLayers} of {layers} layers carry a router selection bias (exp_probs_b); it must be all of them or none.");
                bool selectionBias = biasedLayers == layers;
                MoeConfig moeCfg = new MoeConfig
                {
                    NumExperts = expertCount,
                    NumExpertsPerTok = (int)m.GetUInt32($"{arch}.expert_used_count", 8u),
                    MoeIntermediateSize = expertFfn,
                    SharedExpertIntermediateSize = (int)m.GetUInt32($"{arch}.expert_shared_feed_forward_length", 0u),
                    Scoring = selectionBias ? MoeScoring.SoftmaxLogitAdd : MoeScoring.Softmax,
                    NormTopKProb = true,
                    FirstDenseLayers = 0,
                    ExpertGroupCount = 0,
                    ExpertGroupUsedCount = 0,
                    RoutedScalingFactor = 1f,
                    Activation = ActivationKind.Silu,
                };
                for (int li = 0; li < layers; li++)
                {
                    MoeFeedForward ff = new MoeFeedForward(moeCfg, dModel, lowVram: false);
                    ff.LoadWeights(BuildMoeLayerWeights(w, li, expertCount, expertFfn, dModel, outputScales), $"blk.{li}");
                    moe[li] = ff;
                }
            }
            outputScales.EnsureAllApplied();

            model = new Qwen35Model(handle, w, dModel, layers, vocab, eps, fullAttnInterval, slotRecr,
                numHeads, numKvHeads, attnHeadDim, rotaryDim, ropeTheta,
                convK, headKvDim, headVDim, numKHeads, numVHeads, moe, maxSequenceLength);
            model._ownedTensors.AddRange(converted);
            model._ownedTensors.AddRange(expanded);
            if (loop is not null) model.ConfigureLoop(loop, routers!, ropeScaling);
            else model.ConfigureRope(ropeScaling);
            int[]? sections = m.GetIntArray($"{arch}.rope.dimension_sections");
            if (sections is { Length: > 0 })
                model.MropeSection = Array.FindAll(sections, static s => s > 0);
            model.ContextLimit = (int)Math.Min(int.MaxValue / 2, m.GetUInt32($"{arch}.context_length", uint.MaxValue));
            return model;
        }
        catch
        {
            // ConfigureLoop may have allocated some routers before failing. Once constructed
            // the model owns the handle, the conversions and all partially configured routers.
            if (model is not null) model.Dispose();
            else
            {
                foreach (Tensor t in expanded) t.Dispose();
                foreach (Tensor t in converted) t.Dispose();
                handle.Dispose();
            }
            throw;
        }
    }

    private Tensor W(string key) => _w[key];
    private bool Has(string key) => _w.ContainsKey(key);
    private Tensor HeadWeight => _headless ? throw new InvalidOperationException("This Qwen3.5 model was built without an output head.")
        : Has("output.weight") ? W("output.weight") : W("token_embd.weight");   // tied by default

    /// <inheritdoc/>
    public float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids)
    {
        int seq = ids.Count, d = DModel;
        Tensor h = new(new TensorShape(1, seq, d), DType.F32);
        EmbedLookup(h, ids);
        return ForwardFromHidden(backend, h, seq);
    }

    /// <summary>VLM prefill entry point: runs the decoder over a precomputed embedding sequence <paramref name="embeds"/> (text-token embeddings with image embeddings already spliced in) and returns last-position logits, carrying Gated-DeltaNet state/KV/<c>_pos</c> forward identically to the ids-in path. Call <see cref="ResetState"/> first.</summary>
    public float[] ForwardEmbedsLastLogits(IBackend backend, Tensor embeds, int seq)
    {
        int d = DModel;
        Tensor h = new(new TensorShape(1, seq, d), DType.F32);
        Buffer.MemoryCopy((void*)embeds.DataPointer, (void*)h.DataPointer, (long)seq * d * 4, (long)seq * d * 4);
        return ForwardFromHidden(backend, h, seq);
    }

    /// <summary>Runs <paramref name="ids"/> on top of the carried state and returns the last position's final-norm hidden state <c>[1, 1, DModel]</c> (caller owns), for a
    /// caller that projects to part of the vocabulary. It stays on the backend.</summary>
    public Tensor ForwardLastHidden(IBackend backend, IReadOnlyList<int> ids)
    {
        int seq = ids.Count;
        if (seq == 0) throw new ArgumentException("At least one token is required.", nameof(ids));
        Tensor h = new(new TensorShape(1, seq, DModel), DType.F32);
        EmbedLookup(h, ids);
        Tensor normed = RunTrunk(backend, h, seq);
        if (seq == 1) return normed;
        using (normed)
        {
            Tensor last = new(new TensorShape(1, 1, DModel), DType.F32);
            backend.GatherRows(last, normed, [seq - 1]);
            return last;
        }
    }

    /// <summary>Shared decode core: consumes an initial hidden state <paramref name="h"/> (owned — disposed here), runs every layer (Gated-DeltaNet or full-attention), final RMSNorm, and projects the last position to vocab logits; the ids-in and embeds-in entry points differ only in how <paramref name="h"/> is seeded.</summary>
    private float[] ForwardFromHidden(IBackend backend, Tensor h, int seq) => ProjectLast(backend, RunTrunk(backend, h, seq), seq);

    /// <summary><see cref="ForwardEmbedsLastLogits(IBackend, Tensor, int)"/> with the full-attention layers rotated by caller-built multimodal rows
    /// (host F32 <c>[1, seq, AttnHeadDim]</c>, see <see cref="ForwardEmbedsHidden(IBackend, Tensor, int, Tensor?, Tensor?)"/>).</summary>
    public float[] ForwardEmbedsLastLogits(IBackend backend, Tensor embeds, int seq, Tensor ropeCos, Tensor ropeSin)
    {
        int d = DModel;
        Tensor h = new(new TensorShape(1, seq, d), DType.F32);
        Buffer.MemoryCopy((void*)embeds.DataPointer, (void*)h.DataPointer, (long)seq * d * 4, (long)seq * d * 4);
        return ProjectLast(backend, RunTrunk(backend, h, seq, ropeCos, ropeSin), seq);
    }

    /// <summary>How far the RoPE position of the next token lies behind the sequence index: after an image the text resumes at
    /// <c>start + max(T, H, W)</c> of the image grid, which is below the number of rows consumed. Set by the multimodal generator after its
    /// prefill, so single-token decode rotates by the right position; <see cref="ResetState"/> zeroes it. Ignored by graph decode, which a
    /// multimodal generator does not use.</summary>
    public int RopePositionOffset { get; internal set; }

    /// <summary>Cos/sin rows of tokens <c>[first, first + count)</c> of multimodal positions (axis-major <c>[3 · tokens]</c>, see
    /// <see cref="MRopePositions"/>), with this model's M-RoPE sections, interleaving and RoPE scaling. Every caller of multimodal rows goes
    /// through here, so an image prompt and a text encode rotate the same way.</summary>
    public (Tensor Cos, Tensor Sin) BuildMultimodalRope(ReadOnlySpan<int> positions, int tokens, int first, int count)
    {
        int rotaryDim = RotaryDim;
        byte[] pairAxes = MRopePairAxes.Build([.. MropeSection], rotaryDim / 2, MropeInterleaved ? MRopeLayout.Interleaved : MRopeLayout.Sectioned);
        int maxPosition = 0;
        foreach (int p in positions) maxPosition = Math.Max(maxPosition, p);
        (double[] invFreq, double scaling) = RopeFrequencyBuilder.Build(rotaryDim, RopeTheta, _ropeScaling, maxPosition + 1);
        return MRopeTable.BuildTensors(positions, tokens, first, count, invFreq, scaling, pairAxes, AttnHeadDim, rotaryDim);
    }

    /// <summary><see cref="ForwardEmbedsLastLogits(IBackend, Tensor, int, Tensor, Tensor)"/> and then sets <see cref="RopePositionOffset"/> so that
    /// single-token decode continues at <paramref name="nextRopePosition"/> (the position a following token takes, from
    /// <see cref="MRopePositions.Build"/>) rather than at the sequence index.</summary>
    public float[] ForwardEmbedsLastLogits(IBackend backend, Tensor embeds, int seq, Tensor ropeCos, Tensor ropeSin, int nextRopePosition)
    {
        float[] logits = ForwardEmbedsLastLogits(backend, embeds, seq, ropeCos, ropeSin);
        RopePositionOffset = nextRopePosition - seq;
        return logits;
    }

    /// <summary>Receives each slot's output after a trunk pass: the hidden state <c>[seq, DModel]</c>, or inside the hyper-connection range the residual
    /// streams <c>[seq, streams, DModel]</c>. A diagnostic for comparing a model with a reference layer by layer; null in normal use.</summary>
    internal delegate void SlotTapHandler(int slot, ReadOnlySpan<float> state);

    /// <summary>The slot-output observer of <see cref="SlotTapHandler"/>; set only by tests that bisect a numerical difference.</summary>
    internal SlotTapHandler? SlotTap { get; set; }

    /// <summary>Extract a zero-based decoder layer's pre-final-norm features for an independent token sequence.
    /// Resets recurrent and KV state before and after encoding. The caller owns the F32 [1, tokens, width] result.</summary>
    public Tensor EncodeThroughLayer(IBackend backend, IReadOnlyList<int> ids, int layer)
    {
        if ((uint)layer >= NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layer));
        if (ids.Count < 1 || _loop is not null || _injection is not null)
            throw new ArgumentException("Layer features require a nonempty plain decoder sequence.");
        ResetState();
        try
        {
            using Tensor rows = new(new TensorShape(1, ids.Count, DModel), DType.F32);
            EmbedLookup(rows, ids);
            return RunTrunk(backend, rows.Reshape(rows.Shape), ids.Count, stopAfter: layer);
        }
        finally
        {
            ResetState();
        }
    }

    private Tensor RunTrunk(IBackend backend, Tensor h, int seq, Tensor? ropeCos = null, Tensor? ropeSin = null, int stopAfter = -1)
    {
        int d = DModel;
        EnsureRoom(backend, seq);
        // seq==1 decode: one rope table for the token position, shared by every attention layer
        // (previously rebuilt host-side per layer per token).
        Tensor? stepCos = null, stepSin = null;
        bool ownsStep = false;
        if (seq == 1 && ropeCos is not null)
        {
            stepCos = ropeCos;
            stepSin = ropeSin;
        }
        else if (seq == 1)
        {
            stepCos = new Tensor(new TensorShape(1, 1, AttnHeadDim), DType.F32);
            stepSin = new Tensor(new TensorShape(1, 1, AttnHeadDim), DType.F32);
            BuildRope(stepCos, stepSin, 1, _pos, AttnHeadDim, RotaryDim, RopeTheta);
            ownsStep = true;
        }
        Tensor? streams = null;   // the mHC residual streams while inside the hyper-connection range of a Loop checkpoint
        using InjectionPass? boundary = _injection is null ? null : new InjectionPass();
        for (int i = 0; i < NumLayers; i++)
        {
            if (boundary is not null && _injection!.Plan.StartsVisit(i))
            {
                Tensor input = Inject(backend, h, seq, boundary);
                h.Dispose(); h = input;
            }
            if (_loop is { } loop && loop.IsMhcSlot(i))
            {
                Tensor? left = MhcBlock(backend, h, ref streams, i, seq, ropeCos, ropeSin);
                if (left is not null)
                {
                    h.Dispose(); h = left;
                }
                if (SlotTap is { } mhcTap)
                {
                    backend.Sync();
                    ReadOnlySpan<float> state = streams is null ? new ReadOnlySpan<float>((void*)h.DataPointer, seq * d) : streams.AsReadOnlySpan<float>();
                    mhcTap(i, state);
                }
                continue;
            }
            Tensor next = _isLinear[i] ? BlockLinear(backend, h, i, seq) : BlockAttn(backend, h, i, seq, stepCos, stepSin, ropeCos, ropeSin);
            h.Dispose(); h = next;
            if (i == stopAfter)
                break;
            if (SlotTap is { } tap)
            {
                backend.Sync();
                tap(i, new ReadOnlySpan<float>((void*)h.DataPointer, seq * d));
            }
        }
        if (ownsStep)
        {
            stepCos?.Dispose(); stepSin?.Dispose();
        }
        if (stopAfter >= 0)
        {
            backend.OffloadActivation(h);
            return h;
        }
        _pos += seq;
        _kvCache.AdvanceLength(seq);

        Tensor normed = new(new TensorShape(1, seq, d), DType.F32);
        backend.RmsNorm(normed, h, W("output_norm.weight"), Eps);
        h.Dispose();
        backend.Sync();
        return normed;
    }

    private float[] ProjectLast(IBackend backend, Tensor normed, int seq)
    {
        int d = DModel;
        using Tensor last = new(new TensorShape(1, 1, d), DType.F32);
        Buffer.MemoryCopy((byte*)normed.DataPointer + (long)(seq - 1) * d * 4, (void*)last.DataPointer, (long)d * 4, (long)d * 4);
        normed.Dispose();
        using Tensor logits = new(new TensorShape(1, 1, VocabSize), DType.F32);
        backend.Linear(logits, last, HeadWeight, null);
        backend.Sync();
        float[] outv = new float[VocabSize];
        fixed (float* o = outv) Buffer.MemoryCopy((void*)logits.DataPointer, o, (long)VocabSize * 4, (long)VocabSize * 4);
        return outv;
    }

    /// <summary>Device-side seq=1 attention step: replaces the host q|gate de-interleave (a per-layer D2H/H2D round-trip) with a strided time-axis slice over the [1,hq,2,hd]-shaped fused projection, and the per-layer host rope-table rebuild with the shared per-token table. Rope runs on [1,1,H,hd]-labeled copies (the rotate-half rotary (RotaryCall.TokenMajor)'s contract); the tiny relabel copies stay on-device.</summary>
    private Tensor BlockAttnDeviceStep(IBackend backend, Tensor hIn, int i, Tensor stepCos, Tensor stepSin)
    {
        int d = DModel, hq = NumHeads, hkv = NumKvHeads, hd = AttnHeadDim;
        string p = $"blk.{i}";
        TensorShape flat = new(1, 1, d);

        Tensor xn = new(flat, DType.F32);
        backend.RmsNormEmitQ8(xn, hIn, W($"{p}.attn_norm.weight"), Eps);

        // Fused [query | gate] projection, shaped [1, hq, 2, hd] so the per-head de-interleave is a
        // device time-axis slice (each head's row is [q(hd) | g(hd)] = two time-steps of width hd).
        Tensor qgFull = new(new TensorShape(1, hq, 2, hd), DType.F32);
        backend.Linear(qgFull, xn, W($"{p}.attn_q.weight"), null);
        Tensor qHm = new(new TensorShape(1, hq, 1, hd), DType.F32);
        Tensor gateHm = new(new TensorShape(1, hq, 1, hd), DType.F32);
        StridedCopies.SliceAxis(backend, qHm, qgFull, 2, 0, 1);
        StridedCopies.SliceAxis(backend, gateHm, qgFull, 2, 1, 1);
        qgFull.Dispose();

        Tensor k = new(new TensorShape(1, hkv, 1, hd), DType.F32);
        backend.Linear(k, xn, W($"{p}.attn_k.weight"), null);
        Tensor vMh = new(new TensorShape(1, hkv, 1, hd), DType.F32);
        backend.Linear(vMh, xn, W($"{p}.attn_v.weight"), null);
        xn.Dispose();

        // Per-head QK-norm (reduces over the last dim — shape-agnostic), then rope on [1,1,H,hd] labels.
        Tensor qN = new(new TensorShape(1, hq, 1, hd), DType.F32);
        backend.RmsNorm(qN, qHm, W($"{p}.attn_q_norm.weight"), Eps);
        qHm.Dispose();
        Tensor kN = new(new TensorShape(1, hkv, 1, hd), DType.F32);
        backend.RmsNorm(kN, k, W($"{p}.attn_k_norm.weight"), Eps);
        k.Dispose();

        Tensor qRope = new(new TensorShape(1, 1, hq, hd), DType.F32);
        backend.CopyTo(qRope, qN);
        backend.Rotary(RotaryCall.TokenMajor(qRope, stepCos, stepSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, RotaryDim));
        Tensor qMh = qN;                      // reuse the head-major tensor as the rope destination
        backend.CopyTo(qMh, qRope);
        qRope.Dispose();
        Tensor kRope = new(new TensorShape(1, 1, hkv, hd), DType.F32);
        backend.CopyTo(kRope, kN);
        backend.Rotary(RotaryCall.TokenMajor(kRope, stepCos, stepSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, RotaryDim));
        Tensor kMh = kN;
        backend.CopyTo(kMh, kRope);
        kRope.Dispose();

        Tensor attn = _attn!.AttendOverKvHeadMajor(backend, qMh, kMh, vMh, _kvCache, i, i, new KvAttentionCall { KvLength = _pos + 1, QueryOffset = _pos });

        // [1,hq,1,hd] ≡ [1,1,hq*hd] bytes at seq=1 — gate, then the output projection, no permutes.
        Tensor gateSig = new(new TensorShape(1, hq, 1, hd), DType.F32);
        backend.Sigmoid(gateSig, gateHm);
        gateHm.Dispose();
        Tensor gated = new(new TensorShape(1, 1, hq * hd), DType.F32);
        backend.Mul(gated, attn, gateSig);
        attn.Dispose(); gateSig.Dispose();

        Tensor attnOut = new(flat, DType.F32);
        backend.Linear(attnOut, gated, W($"{p}.attn_output.weight"), null);
        gated.Dispose();
        Tensor afterAttn = new(flat, DType.F32);
        Tensor preFfn = new(flat, DType.F32);
        backend.AddRmsNormEmitQ8(afterAttn, preFfn, hIn, attnOut, W($"{p}.post_attention_norm.weight"), Eps);
        attnOut.Dispose();
        Tensor ffnOut = Ffn(backend, preFfn, p, i, 1);
        preFfn.Dispose();
        Tensor result = new(flat, DType.F32);
        backend.Add(result, afterAttn, ffnOut);
        afterAttn.Dispose(); ffnOut.Dispose();
        return result;
    }

    /// <summary>Regular causal self-attention layer: GQA + partial RoPE + KV cache, Qwen3-style per-head QK-norm, and a fused query+gate projection (wq outputs <c>[query | gate]</c>, double width — the gate sigmoid-gates the attention output before <c>wo</c>, unique to this arch's full-attention layers).</summary>
    private Tensor BlockAttn(IBackend backend, Tensor hIn, int i, int seq, Tensor? stepCos = null, Tensor? stepSin = null,
        Tensor? ropeCos = null, Tensor? ropeSin = null)
    {
        if (seq == 1 && stepCos is not null && backend.GraphDecodeSupported && EngineKnobs.SsmDeviceStep.Value)
            return BlockAttnDeviceStep(backend, hIn, i, stepCos, stepSin!);
        int d = DModel;
        string p = $"blk.{i}";
        TensorShape flat = new(1, seq, d);
        // A decode step passes the one table RunTrunk built for the token; without it each layer rebuilt the rope on the host.
        Tensor attnOut = FullAttnCore(backend, hIn, i, seq, ropeCos ?? stepCos, ropeSin ?? stepSin);
        Tensor afterAttn = new(flat, DType.F32);
        backend.Add(afterAttn, hIn, attnOut);
        attnOut.Dispose();

        Tensor preFfn = new(flat, DType.F32);
        backend.RmsNorm(preFfn, afterAttn, W($"{p}.post_attention_norm.weight"), Eps);
        Tensor ffnOut = Ffn(backend, preFfn, p, i, seq);
        preFfn.Dispose();
        Tensor result = new(flat, DType.F32);
        backend.Add(result, afterAttn, ffnOut);
        afterAttn.Dispose(); ffnOut.Dispose();
        return result;
    }

    /// <summary>The full-attention sublayer on <paramref name="x"/> (<c>[1, seq, DModel]</c>): attention norm, fused query+gate projection, QK-norm, partial RoPE, GQA over slot <paramref name="i"/>'s KV cache, sigmoid gate and output projection. Returns the sublayer output (caller owns); the residual add belongs to the caller. <paramref name="ropeCos"/>/<paramref name="ropeSin"/> are multimodal rows, or null to rotate by sequence position. With <paramref name="whole"/> every row attends every other and no cache is read or written.</summary>
    private Tensor FullAttnCore(IBackend backend, Tensor x, int i, int seq, Tensor? ropeCos, Tensor? ropeSin, WholeSequenceTap? whole = null)
    {
        int d = DModel, hq = NumHeads, hkv = NumKvHeads, hd = AttnHeadDim;
        string p = $"blk.{i}";
        TensorShape flat = new(1, seq, d);

        Tensor xn = new(flat, DType.F32);
        backend.RmsNorm(xn, x, W($"{p}.attn_norm.weight"), Eps);

        // wq outputs [query | gate] fused per head: each head's hd*2 row is [query_0..query_{hd-1}, gate_0..gate_{hd-1}]. Viewed as
        // [seq*hq, 2*hd] that is one row per (token, head), so each half is a device last-dim slice (no host read).
        Tensor qgFull = new(new TensorShape(1, seq, hq * hd * 2), DType.F32);
        backend.Linear(qgFull, xn, W($"{p}.attn_q.weight"), null);
        // IntoShape moves the device buffer; Reshape would read it back to the host first.
        Tensor qgRows = qgFull.IntoShape(new TensorShape(seq * hq, hd * 2));
        Tensor q = new(new TensorShape(1, seq, hq, hd), DType.F32);
        Tensor gate = new(new TensorShape(1, seq, hq, hd), DType.F32);
        backend.SliceLastDim(q, qgRows, 0);
        backend.SliceLastDim(gate, qgRows, hd);
        qgRows.Dispose();

        Tensor qN = new(q.Shape, DType.F32);
        backend.RmsNorm(qN, q, W($"{p}.attn_q_norm.weight"), Eps);
        q.Dispose();

        Tensor k = new(new TensorShape(1, seq, hkv, hd), DType.F32);
        backend.Linear(k, xn, W($"{p}.attn_k.weight"), null);
        Tensor kN = new(k.Shape, DType.F32);
        backend.RmsNorm(kN, k, W($"{p}.attn_k_norm.weight"), Eps);
        k.Dispose();

        Tensor v = new(new TensorShape(1, seq, hkv, hd), DType.F32);
        backend.Linear(v, xn, W($"{p}.attn_v.weight"), null);
        xn.Dispose();

        if (ropeCos is not null)
        {
            backend.Rotary(RotaryCall.TokenMajor(qN, ropeCos, ropeSin!, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, RotaryDim));
            backend.Rotary(RotaryCall.TokenMajor(kN, ropeCos, ropeSin!, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, RotaryDim));
        }
        else
        {
            Tensor cos = new(new TensorShape(1, seq, hd), DType.F32);
            Tensor sin = new(new TensorShape(1, seq, hd), DType.F32);
            BuildRope(cos, sin, seq, _pos, hd, RotaryDim, RopeTheta);
            backend.Rotary(RotaryCall.TokenMajor(qN, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, RotaryDim));
            backend.Rotary(RotaryCall.TokenMajor(kN, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, RotaryDim));
            cos.Dispose(); sin.Dispose();
        }

        Tensor attnFlat;
        if (whole is not null)
        {
            whole.TakeQuery(backend, qN, seq, hq, hd);
            attnFlat = _attn!.Attend(backend, qN, kN, v, new TensorShape(1, seq, hq * hd), default);
        }
        else
        {
            Tensor qMh = new(new TensorShape(1, hq, seq, hd), DType.F32);
            Tensor kMh = new(new TensorShape(1, hkv, seq, hd), DType.F32);
            Tensor vMh = new(new TensorShape(1, hkv, seq, hd), DType.F32);
            backend.Permute0213(qMh, qN, seq, hq, hd);
            backend.Permute0213(kMh, kN, seq, hkv, hd);
            backend.Permute0213(vMh, v, seq, hkv, hd);
            qN.Dispose(); kN.Dispose(); v.Dispose();

            Tensor attn = _attn!.AttendOverKvHeadMajor(backend, qMh, kMh, vMh, _kvCache, i, i, new KvAttentionCall { KvLength = _pos + seq, QueryOffset = _pos });

            attnFlat = new Tensor(new TensorShape(1, seq, hq * hd), DType.F32);
            backend.Permute0213(attnFlat, attn, hq, seq, hd);
            attn.Dispose();
        }

        Tensor gateFlat = gate.IntoShape(new TensorShape(1, seq, hq * hd));   // same layout; the device buffer moves, no readback
        Tensor gateSig = new(gateFlat.Shape, DType.F32);
        backend.Sigmoid(gateSig, gateFlat);
        gateFlat.Dispose();
        Tensor gated = new(attnFlat.Shape, DType.F32);
        backend.Mul(gated, attnFlat, gateSig);
        attnFlat.Dispose(); gateSig.Dispose();

        Tensor attnOut = new(flat, DType.F32);
        backend.Linear(attnOut, gated, W($"{p}.attn_output.weight"), null);
        gated.Dispose();
        return attnOut;
    }

    private void BuildRope(Tensor cos, Tensor sin, int t, int posStart, int headDim, int rotaryDim, float theta)
    {
        int rdim = rotaryDim > 0 && rotaryDim < headDim ? rotaryDim : headDim;
        int half = rdim / 2;
        posStart += RopePositionOffset;
        (double[] invFreq, double mscale) = RopeFrequencyBuilder.Build(rdim, theta, _ropeScaling, posStart + t);
        float* pc = (float*)cos.DataPointer;
        float* ps = (float*)sin.DataPointer;
        for (int s = 0; s < t; s++)
        {
            int pos = posStart + s;
            long baseOff = (long)s * headDim;
            for (int i = 0; i < half; i++)
            {
                double angle = pos * invFreq[i];
                float c = (float)(Math.Cos(angle) * mscale);
                float si = (float)(Math.Sin(angle) * mscale);
                pc[baseOff + i] = c; pc[baseOff + i + half] = c;
                ps[baseOff + i] = si; ps[baseOff + i + half] = si;
            }
        }
    }

    // Graph-decode session state (transformer playbook): full-position rope tables + the F32 embed
    // table device-resident, built once per model lifetime.
    private Tensor? _graphCos, _graphSin;
    private int _graphRopeCapacity;

    private Tensor? _graphEmbedF16;

    private Tensor BuildGraphEmbedF16()
    {
        Tensor table = W("token_embd.weight");
        // The device gather reads F32, F16 and BF16 tables as they are (a Hugging Face load keeps its BF16 table: no copy, and no overflow from narrowing it); only a quantized table is widened.
        if (table.DType == DType.F32 || table.DType == DType.F16 || table.DType == DType.BF16) return table;
        Tensor f16 = table.DType.IsQuantized ? GgufDequantizer.Dequantize(table, DType.F16) : table.CastTo(DType.F16);
        _ownedTensors.Add(f16);
        return f16;
    }

    /// <inheritdoc/>
    public void ReleaseGraphDecodeTables()
    {
        Tensor? copy = _graphEmbedF16;
        _graphEmbedF16 = null;
        if (copy is null || !_ownedTensors.Remove(copy)) return;
        copy.Dispose();
    }

    /// <summary>Uploads the F32 embed table and builds device rope tables for graph decode.</summary>
    public (Tensor cos, Tensor sin, Tensor embed) EnsureGraphDecodeResident(IBackend backend, int minCapacity)
    {
        // A Loop GGUF keeps its embedding quantized (no F32 copy): graph decode gathers from an F16 copy of it (2 GB for the 248 K-token vocabulary, half of the F32 table), built once.
        Tensor embed = _w.TryGetValue("__embed_f32", out Tensor? f32Table) ? f32Table : _graphEmbedF16 ??= BuildGraphEmbedF16();
        backend.PreloadWeights([embed]);
        if (_graphCos is null || _graphRopeCapacity < minCapacity)
        {
            _graphCos?.Dispose(); _graphSin?.Dispose();
            (_graphCos, _graphSin) = backend.BuildRopeTableDevice(minCapacity, AttnHeadDim, RotaryDim, RopeTheta, _ropeScaling, splitHalfPartial: true);
            _graphRopeCapacity = minCapacity;
        }
        return (_graphCos!, _graphSin!, embed);
    }

    /// <summary>One full graph-capturable decode step: device embed gather → every layer → final norm → head → greedy argmax written back into <paramref name="deviceTokenId"/>. The recurrent conv/delta states and the KV cache mutate in place on their captured device buffers, so replaying the captured graph chains decode entirely on-device.</summary>
    public void ForwardGraphDecodeStep(IBackend backend, Tensor embedTable, Tensor cosTable, Tensor sinTable,
        ulong devicePos, ulong deviceTokenId)
    {
        if (_injection is not null) throw new NotSupportedException("A model with a learned loop boundary decodes eagerly; see GraphDecodeReady.");
        int d = DModel;
        Tensor h = new(new TensorShape(1, 1, d), DType.F32);
        backend.EmbedGatherDecodeStep(h, embedTable, deviceTokenId);

        Tensor? streams = null;   // the mHC residual streams of a Loop checkpoint, on the device for the whole step
        for (int i = 0; i < NumLayers; i++)
        {
            if (_loop is { } loop && loop.IsMhcSlot(i))
            {
                Tensor? left = MhcBlock(backend, h, ref streams, i, 1, null, null, new GraphStepContext(cosTable, sinTable, devicePos));
                if (left is not null) { h.Dispose(); h = left; }
                continue;
            }
            Tensor next = _isLinear[i] ? BlockLinearDeviceStep(backend, h, i)
                : BlockAttnGraphStep(backend, h, i, cosTable, sinTable, devicePos);
            h.Dispose(); h = next;
        }

        Tensor normed = new(new TensorShape(1, 1, d), DType.F32);
        backend.RmsNormEmitQ8(normed, h, W("output_norm.weight"), Eps);
        h.Dispose();
        Tensor logits = new(new TensorShape(1, 1, VocabSize), DType.F32);
        backend.Linear(logits, normed, HeadWeight, null);
        normed.Dispose();
        backend.ArgMaxInto(deviceTokenId, logits);
        logits.Dispose();
    }

    /// <summary>Attention layer for the captured step: identical to <see cref="BlockAttnDeviceStep"/> except rope/append/attention read the position from the device buffer (the decode rope kernel is head-major, so the relabel copies disappear too).</summary>
    private Tensor BlockAttnGraphStep(IBackend backend, Tensor hIn, int i, Tensor cosTable, Tensor sinTable, ulong devicePos)
    {
        string p = $"blk.{i}";
        TensorShape flat = new(1, 1, DModel);
        Tensor attnOut = AttnGraphCore(backend, hIn, i, cosTable, sinTable, devicePos);
        Tensor afterAttn = new(flat, DType.F32);
        Tensor preFfn = new(flat, DType.F32);
        backend.AddRmsNormEmitQ8(afterAttn, preFfn, hIn, attnOut, W($"{p}.post_attention_norm.weight"), Eps);
        attnOut.Dispose();
        Tensor ffnOut = DenseSwiGlu(backend, preFfn, p, 1);
        preFfn.Dispose();
        Tensor result = new(flat, DType.F32);
        backend.Add(result, afterAttn, ffnOut);
        afterAttn.Dispose(); ffnOut.Dispose();
        return result;
    }

    /// <summary>The full-attention sublayer of one captured token: input norm, q/k/v, rope and the KV append at the device position, attention, gate and output projection.</summary>
    private Tensor AttnGraphCore(IBackend backend, Tensor hIn, int i, Tensor cosTable, Tensor sinTable, ulong devicePos)
    {
        int d = DModel, hq = NumHeads, hkv = NumKvHeads, hd = AttnHeadDim;
        string p = $"blk.{i}";
        TensorShape flat = new(1, 1, d);

        // EmitQ8/fused-add-norm mirror BlockLinearDeviceStep (self-gated, plain semantics when off).
        Tensor xn = new(flat, DType.F32);
        backend.RmsNormEmitQ8(xn, hIn, W($"{p}.attn_norm.weight"), Eps);

        Tensor qgFull = new(new TensorShape(1, hq, 2, hd), DType.F32);
        backend.Linear(qgFull, xn, W($"{p}.attn_q.weight"), null);
        Tensor qHm = new(new TensorShape(1, hq, 1, hd), DType.F32);
        Tensor gateHm = new(new TensorShape(1, hq, 1, hd), DType.F32);
        StridedCopies.SliceAxis(backend, qHm, qgFull, 2, 0, 1);
        StridedCopies.SliceAxis(backend, gateHm, qgFull, 2, 1, 1);
        qgFull.Dispose();

        Tensor k = new(new TensorShape(1, hkv, 1, hd), DType.F32);
        backend.Linear(k, xn, W($"{p}.attn_k.weight"), null);
        Tensor vMh = new(new TensorShape(1, hkv, 1, hd), DType.F32);
        backend.Linear(vMh, xn, W($"{p}.attn_v.weight"), null);
        xn.Dispose();

        Tensor qMh = new(new TensorShape(1, hq, 1, hd), DType.F32);
        backend.RmsNorm(qMh, qHm, W($"{p}.attn_q_norm.weight"), Eps);
        qHm.Dispose();
        Tensor kMh = new(new TensorShape(1, hkv, 1, hd), DType.F32);
        backend.RmsNorm(kMh, k, W($"{p}.attn_k_norm.weight"), Eps);
        k.Dispose();

        backend.Rotary(RotaryCall.DecodeStep(qMh, cosTable, sinTable, RotaryDim, false, devicePos));
        backend.Rotary(RotaryCall.DecodeStep(kMh, cosTable, sinTable, RotaryDim, false, devicePos));

        Tensor kFull = _kvCache.KeyPrefix(i);
        Tensor vFull = _kvCache.ValuePrefix(i);
        backend.KvCacheAppendDev(kFull, kMh, 0, devicePos);
        backend.KvCacheAppendDev(vFull, vMh, 0, devicePos);
        kMh.Dispose(); vMh.Dispose();

        Tensor attn = _attn!.AttendDevice(backend, qMh, kFull, vFull, devicePos, default);

        Tensor gateSig = new(new TensorShape(1, hq, 1, hd), DType.F32);
        backend.Sigmoid(gateSig, gateHm);
        gateHm.Dispose();
        Tensor gated = new(new TensorShape(1, 1, hq * hd), DType.F32);
        backend.Mul(gated, attn, gateSig);
        attn.Dispose(); gateSig.Dispose();

        Tensor attnOut = new(flat, DType.F32);
        backend.Linear(attnOut, gated, W($"{p}.attn_output.weight"), null);
        gated.Dispose();
        return attnOut;
    }

    /// <summary>Advances the host position counter after a graph-decode session (the replay loop moved the device position; host bookkeeping must follow for any subsequent prefill).</summary>
    public void AdvancePosition(int tokens)
    {
        _pos += tokens;
        _kvCache.AdvanceLength(tokens);
    }

    public int CurrentPosition => _pos;

    private unsafe void EnsureStateOnDevice(int i)
    {
        if (_stateOnDevice[i]) return;
        int histLen = (ConvKernel - 1) * ConvDim, stLen = NumVHeads * HeadVDim * HeadVDim;
        _convHistT[i] ??= new Tensor(new TensorShape(histLen), DType.F32);
        _deltaStateT[i] ??= new Tensor(new TensorShape(stLen), DType.F32);
        fixed (float* src = _convHistory[i])
            Buffer.MemoryCopy(src, (void*)_convHistT[i]!.DataPointer, (long)histLen * 4, (long)histLen * 4);
        fixed (float* src = _deltaState[i])
            Buffer.MemoryCopy(src, (void*)_deltaStateT[i]!.DataPointer, (long)stLen * 4, (long)stLen * 4);
        _stateOnDevice[i] = true;
    }

    /// <summary>Device-side seq=1 decode step for a gated-DeltaNet layer — replaces the per-layer host conv/recurrence/gated-norm round-trip (a per-layer Sync + PCIe ping-pong that capped decode at ~26 tok/s). Reductions reorder float sums vs the host loops, so outputs are tolerance-equivalent (dp4a numerics class), not byte-identical.</summary>
    private Tensor BlockLinearDeviceStep(IBackend backend, Tensor hIn, int i)
    {
        int d = DModel;
        string p = $"blk.{i}";
        TensorShape flat = new(1, 1, d);
        Tensor attnOut = LinearDeviceCore(backend, hIn, i);
        // Fused residual add + pre-FFN norm, sidecar shared by the gate/up projections.
        Tensor afterAttn = new(flat, DType.F32);
        Tensor preFfn = new(flat, DType.F32);
        backend.AddRmsNormEmitQ8(afterAttn, preFfn, hIn, attnOut, W($"{p}.post_attention_norm.weight"), Eps);
        attnOut.Dispose();
        Tensor mlpOut = Ffn(backend, preFfn, p, i, 1);
        preFfn.Dispose();
        Tensor result = new(flat, DType.F32);
        backend.Add(result, afterAttn, mlpOut);
        afterAttn.Dispose(); mlpOut.Dispose();
        return result;
    }

    /// <summary>The gated-DeltaNet sublayer of one decoded token, on the device: input norm, projections, conv, recurrence and output projection (the part of <see cref="BlockLinearDeviceStep"/> before the residual add).</summary>
    private Tensor LinearDeviceCore(IBackend backend, Tensor hIn, int i)
    {
        int d = DModel;
        string p = $"blk.{i}";
        TensorShape flat = new(1, 1, d);
        EnsureStateOnDevice(i);

        // EmitQ8: one Q8_1 sidecar from the norm feeds all four projections' dp4a GEMVs
        // (self-gated — plain RmsNorm semantics when quantize-at-producer is off).
        Tensor xn = new(flat, DType.F32);
        backend.RmsNormEmitQ8(xn, hIn, W($"{p}.attn_norm.weight"), Eps);
        Tensor qkvMixed = new(new TensorShape(1, 1, ConvDim), DType.F32);
        backend.Linear(qkvMixed, xn, W($"{p}.attn_qkv.weight"), null);
        Tensor z = new(new TensorShape(1, 1, ValueDim), DType.F32);
        backend.Linear(z, xn, W($"{p}.attn_gate.weight"), null);
        Tensor betaRaw = new(new TensorShape(1, 1, NumVHeads), DType.F32);
        backend.Linear(betaRaw, xn, W($"{p}.ssm_beta.weight"), null);
        Tensor alphaRaw = new(new TensorShape(1, 1, NumVHeads), DType.F32);
        backend.Linear(alphaRaw, xn, W($"{p}.ssm_alpha.weight"), null);
        xn.Dispose();

        Tensor q = new(new TensorShape(KeyDim), DType.F32);
        Tensor k = new(new TensorShape(KeyDim), DType.F32);
        Tensor v = new(new TensorShape(ValueDim), DType.F32);
        backend.SsmConvSplitStep(q, k, v, qkvMixed, _convHistT[i]!, W($"{p}.ssm_conv1d.weight"),
            ConvKernel, NumKHeads, HeadKDim, NumVHeads, HeadVDim, Eps, 1f / MathF.Sqrt(HeadKDim));
        qkvMixed.Dispose();

        Tensor oT = new(new TensorShape(1, 1, ValueDim), DType.F32);
        backend.SsmDeltaStep(oT, _deltaStateT[i]!, q, k, v, z,
            alphaRaw, betaRaw, W($"{p}.ssm_dt.bias"), W($"{p}.ssm_a"), W($"{p}.ssm_norm.weight"),
            NumVHeads, HeadVDim, HeadKDim, KHeadsPerVHead, Eps);
        q.Dispose(); k.Dispose(); v.Dispose(); z.Dispose(); alphaRaw.Dispose(); betaRaw.Dispose();

        Tensor attnOut = new(flat, DType.F32);
        backend.Linear(attnOut, oT, W($"{p}.ssm_out.weight"), null);
        oT.Dispose();
        return attnOut;
    }

    /// <summary>Gated DeltaNet layer over a token sequence: fused QKV projection → causal depthwise Conv1d+SiLU → per-head L2-norm on Q/K → delta-rule recurrence per token → gated RMSNorm(o, silu(z)) → output projection + residual. The conv and recurrence run as the backend's <see cref="IBackend.SsmConvSplitPrefill"/>/<see cref="IBackend.SsmDeltaPrefill"/> (device kernels on CUDA and Vulkan, the parallel host reference elsewhere) against the layer's carried state, so a prefill never leaves the device; <c>numerics.ssmDevicePrefill=0</c> forces the host reference.</summary>
    private Tensor BlockLinear(IBackend backend, Tensor hIn, int i, int seq)
    {
        if (seq == 1 && backend.GraphDecodeSupported && EngineKnobs.SsmDeviceStep.Value)   // kill-switch
            return BlockLinearDeviceStep(backend, hIn, i);
        int d = DModel;
        string p = $"blk.{i}";
        TensorShape flat = new(1, seq, d);

        using Tensor afterAttn = new(flat, DType.F32);
        using (Tensor attnOut = LinearAttnCore(backend, hIn, i, seq))
            backend.Add(afterAttn, hIn, attnOut);

        Tensor ffnOut;
        using (Tensor preFfn = new(flat, DType.F32))
        {
            backend.RmsNorm(preFfn, afterAttn, W($"{p}.post_attention_norm.weight"), Eps);
            ffnOut = Ffn(backend, preFfn, p, i, seq);
        }
        using (ffnOut)
        {
            Tensor result = new(flat, DType.F32);
            try
            {
                backend.Add(result, afterAttn, ffnOut);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }
    }

    /// <summary>The Gated DeltaNet sublayer on <paramref name="x"/> (<c>[1, seq, DModel]</c>): attention norm, projections, causal conv, delta-rule recurrence against slot <paramref name="i"/>'s carried state, gated norm and output projection. Returns the sublayer output (caller owns); the residual add belongs to the caller.</summary>
    private Tensor LinearAttnCore(IBackend backend, Tensor x, int i, int seq)
    {
        EnsureStateOnDevice(i);
        return LinearAttnCore(backend, x, i, seq, _convHistT[i]!, _deltaStateT[i]!, null);
    }

    /// <summary><see cref="LinearAttnCore(IBackend, Tensor, int, int)"/> against a given conv history and recurrent state, both advanced in place.</summary>
    private Tensor LinearAttnCore(IBackend backend, Tensor x, int i, int seq, Tensor history, Tensor state, WholeSequenceTap? whole)
    {
        int d = DModel;
        string p = $"blk.{i}";
        TensorShape flat = new(1, seq, d);
        using Tensor oT = new(new TensorShape(1, seq, ValueDim), DType.F32);
        using (Tensor qkvMixed = new(new TensorShape(1, seq, ConvDim), DType.F32), z = new(new TensorShape(1, seq, ValueDim), DType.F32),
            betaRaw = new(new TensorShape(1, seq, NumVHeads), DType.F32), alphaRaw = new(new TensorShape(1, seq, NumVHeads), DType.F32))
        {
            using (Tensor xn = new(flat, DType.F32))
            {
                backend.RmsNorm(xn, x, W($"{p}.attn_norm.weight"), Eps);
                backend.Linear(qkvMixed, xn, W($"{p}.attn_qkv.weight"), null);
                backend.Linear(z, xn, W($"{p}.attn_gate.weight"), null);
                backend.Linear(betaRaw, xn, W($"{p}.ssm_beta.weight"), null);
                backend.Linear(alphaRaw, xn, W($"{p}.ssm_alpha.weight"), null);
            }

            whole?.TakeLinearQuery(backend, qkvMixed, W($"{p}.ssm_conv1d.weight"), seq, NumKHeads, HeadKDim, ConvKernel);

            // q *= 1/sqrt(S_k) after the L2 norm — llama.cpp's build_delta_net_autoregressive applies it right before the
            // recurrence. Missing it scales the readout ~sqrt(HeadKDim)x too large, compounding across every linear layer.
            using Tensor q = new(new TensorShape(seq, KeyDim), DType.F32);
            using Tensor k = new(new TensorShape(seq, KeyDim), DType.F32);
            using Tensor v = new(new TensorShape(seq, ValueDim), DType.F32);
            float qScale = 1f / MathF.Sqrt(HeadKDim);
            if (EngineKnobs.SsmDevicePrefill.Value)
            {
                backend.SsmConvSplitPrefill(q, k, v, qkvMixed, history, W($"{p}.ssm_conv1d.weight"),
                    ConvKernel, NumKHeads, HeadKDim, NumVHeads, HeadVDim, Eps, qScale);
                backend.SsmDeltaPrefill(oT, state, q, k, v, z, alphaRaw, betaRaw, W($"{p}.ssm_dt.bias"), W($"{p}.ssm_a"),
                    W($"{p}.ssm_norm.weight"), NumVHeads, HeadVDim, HeadKDim, KHeadsPerVHead, Eps);
            }
            else
            {
                GatedDeltaNetReference.ConvSplit(q, k, v, qkvMixed, history, W($"{p}.ssm_conv1d.weight"),
                    ConvKernel, NumKHeads, HeadKDim, NumVHeads, HeadVDim, Eps, qScale);
                GatedDeltaNetReference.DeltaScan(oT, state, q, k, v, z, alphaRaw, betaRaw, W($"{p}.ssm_dt.bias"), W($"{p}.ssm_a"),
                    W($"{p}.ssm_norm.weight"), NumVHeads, HeadVDim, HeadKDim, KHeadsPerVHead, Eps);
            }
        }
        Tensor attnOut = new(flat, DType.F32);
        try
        {
            backend.Linear(attnOut, oT, W($"{p}.ssm_out.weight"), null);
            return attnOut;
        }
        catch
        {
            attnOut.Dispose();
            throw;
        }
    }

    /// <summary>Per-layer FFN dispatch: the routed MoE block on a qwen35moe layer, else the dense SwiGLU.</summary>
    private Tensor Ffn(IBackend backend, Tensor preFfn, string p, int layer, int seq)
        => _moe[layer] is { } ff ? ff.Forward(backend, preFfn, seq) : DenseSwiGlu(backend, preFfn, p, seq);

    /// <summary>Dense SwiGLU FFN: <c>down(silu(gate(x)) · up(x))</c>; the dense tier (0.8B-9B) uses it on every layer, the MoE tier (<c>qwen35moe</c>) only if a layer is not MoE (none are, currently).</summary>
    private Tensor DenseSwiGlu(IBackend backend, Tensor preFfn, string p, int seq)
    {
        int ffWidth = (int)W($"{p}.ffn_up.weight").Shape[0];   // Shape[0] = outDim (post-relabel [out,in])
        TensorShape ff = new(1, seq, ffWidth);
        Tensor up = new(ff, DType.F32);
        backend.Linear(up, preFfn, W($"{p}.ffn_up.weight"), null);
        Tensor gate = new(ff, DType.F32);
        backend.Linear(gate, preFfn, W($"{p}.ffn_gate.weight"), null);
        Tensor gateAct = new(ff, DType.F32);
        backend.Silu(gateAct, gate);
        gate.Dispose();
        Tensor comb = new(ff, DType.F32);
        backend.Mul(comb, gateAct, up);
        gateAct.Dispose(); up.Dispose();
        Tensor outp = new(new TensorShape(1, seq, DModel), DType.F32);
        backend.Linear(outp, comb, W($"{p}.ffn_down.weight"), null);
        comb.Dispose();
        return outp;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _kvCache.Dispose();
        foreach (Tensor t in _mhcDeviceTensors) t.Dispose();
        foreach (Tensor? tensor in _convHistT) tensor?.Dispose();
        foreach (Tensor? tensor in _deltaStateT) tensor?.Dispose();
        _graphCos?.Dispose();
        _graphSin?.Dispose();
        _handle?.Dispose();
        foreach (Tensor t in _ownedTensors) t.Dispose();
    }
}
