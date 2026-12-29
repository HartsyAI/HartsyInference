using System.Diagnostics;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using HartsyInference.ModelAssets.Gguf.Codecs;
using HartsyInference.ModelAssets.Tokenizers;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// Qwen4-35B-A3B text trunk on the engine's <see cref="IBackend"/>. Every projection and expert multiply runs through
/// <see cref="IBackend.Linear"/> on the weight as the checkpoint holds it: F32, a plain-float safetensors view in its stored dtype
/// (BF16, F16 or F32, on the mapped route), or a quantized GGUF block format kept packed (CUDA only).
/// The residual stream and every hand-off between pieces are tensors on the layer's backend; the gated residual read and write,
/// attention, the Gated DeltaNet conv and delta scan, and the norms and activations go through the backend. The router's softmax and
/// top-k are host code. Each layer's MoE is a
/// <see cref="MoeFeedForward"/>, so a stage's routed experts can be governed by a <see cref="MoeExpertOffload"/> that keeps what fits
/// on the device and runs the rest on the host.
/// </summary>
public sealed partial class Qwen4Model : IDisposable, IExpertOffloadTarget
{
    private const string Prefix = "model.language_model.";
    private const string HcFoldedNormKey = "hc_norm.folded";
    // The CUDA backend promotes a tensor to resident after two uploads only from 1 MiB up.
    private const long SmallParameterBytes = 1L << 20;

    /// <summary>The backend each decoder layer runs on: its stage's backend, one entry per layer.</summary>
    private readonly IBackend[] _layerBackends;

    /// <summary>The backend lm_head runs on: the last stage's, which also runs the final gated read.</summary>
    private readonly IBackend _outBackend;

    /// <summary>Device copies of resident stage weights, with the backend that holds each, so <see cref="Dispose"/> frees them by name.</summary>
    private readonly List<(IBackend Backend, List<Tensor> Weights)> _deviceWeights = [];

    private readonly Qwen4Config _cfg;

    /// <summary>The parsed checkpoint config.</summary>
    public Qwen4Config Config => _cfg;

    /// <summary>Host F32 values: norms, gated-residual parameters, the indexer, the PLE projections and the small GDN parameters.</summary>
    private readonly Dictionary<string, float[]> _w;

    /// <summary>The backend matrices, by trunk key (F32, or packed quantized on CUDA).</summary>
    private readonly Dictionary<string, Tensor> _m;

    private readonly Dictionary<int, Qwen4PleLayer> _ple;

    /// <summary>Each PLE layer's many-row weights (<see cref="Qwen4PleLayer.ForwardRows"/>), held in <see cref="_tensors"/>.</summary>
    private readonly Dictionary<int, Qwen4PleTensors> _pleRows = [];
    private readonly List<IDisposable> _owned;
    private readonly Dictionary<string, Tensor> _tensors = new(StringComparer.Ordinal);
    private readonly int _d, _n, _D, _r, _V;

    /// <summary>Each decoder layer's MoE block, built from the checkpoint's <c>mlp.*</c> matrices at load; filled by <see cref="BuildMoeLayers"/>.</summary>
    private readonly MoeFeedForward?[] _moe;

    /// <summary>Device-byte estimate of every non-expert matrix, computed once; -1 until first needed.</summary>
    private long _nonExpertDeviceBytes = -1;

    private bool _disposed;

    /// <summary>The rotary tables of the running step, one pair per backend (<see cref="RopeTables"/>). Per model, so one forward runs at a
    /// time; the text service runs one sequence per loaded model under its slot lock.</summary>
    private readonly List<(IBackend Backend, Tensor Cos, Tensor Sin)> _stepRope = [];

    /// <summary>A pipelined pass's n-gram table rows read ahead (<see cref="AdvancePipelined"/>): layer <c>Layer</c>'s embeddings of the rows
    /// from <c>Start</c>, which <see cref="RunLayers"/> takes instead of reading them.</summary>
    private sealed record PleGiven(int Layer, int Start, float[] Rows);

    private volatile PleGiven? _pleGiven;
    private long _pleReadAheadsStarted, _pleReadAheadsSettled;

    /// <summary>Pipelined n-gram table reads started a pass ahead and finished, and whether rows read ahead are still held; tests check that a
    /// call, however it ends, leaves none running or held.</summary>
    internal (long Started, long Settled, bool Held) PleReadAheads =>
        (Interlocked.Read(ref _pleReadAheadsStarted), Interlocked.Read(ref _pleReadAheadsSettled), _pleGiven is not null);

    private Qwen4Model(LlmPlacement placement, Qwen4Weights loaded, Qwen4LoadOptions options)
    {
        _cfg = loaded.Config;
        _layerBackends = placement.BackendPerLayer();
        _outBackend = placement.LastBackend;
        RetryOutOfMemoryPasses = _layerBackends.Any(static be => !be.Device.IsCpu);
        _w = loaded.Weights;
        _m = loaded.Matrices;
        _ple = loaded.Ple;
        _owned = loaded.Owned;
        _d = _cfg.HiddenSize;
        _n = _cfg.HcCount;
        _D = _n * _d;
        _r = _cfg.HcLowRank;
        _V = _cfg.VocabSize;
        _moe = new MoeFeedForward?[loaded.Config.NumLayers];
        ReservedContextTokens = options.ReservedContextTokens;
        ContextSetByUser = options.ContextSetByUser;
    }

    /// <summary>The reserve is the user's (<see cref="Qwen4LoadOptions.ContextSetByUser"/>).</summary>
    public bool ContextSetByUser { get; }

    /// <summary>Loads a Qwen4 checkpoint directory onto <paramref name="backend"/>.</summary>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (only the CPU and CUDA backends do; Vulkan is not built).</exception>
    /// <param name="adjust">Optional change to the parsed config, for negative controls that flip one formula; production callers pass null.</param>
    public static Qwen4Model Load(string dir, IBackend backend, Func<Qwen4Config, Qwen4Config>? adjust = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return LoadOn(dir, layers => LlmPlacement.Single(backend, layers), new Qwen4LoadOptions(), adjust, Qwen4ReferenceModel.LoadWeights);
    }

    /// <summary>As <see cref="Load(string, IBackend, Func{Qwen4Config, Qwen4Config}?)"/>, but the projection matrices stay mapped
    /// safetensors views in their stored dtype — see <see cref="LoadMapped(string, LlmPlacement, Qwen4LoadOptions, Func{Qwen4Config, Qwen4Config}?)"/>.
    /// On CUDA, attach a <see cref="MoeExpertOffload"/> (<see cref="Transformer.IExpertOffloadTarget.AttachExpertOffload"/>) before the
    /// first forward unless the whole checkpoint fits the device.</summary>
    public static Qwen4Model LoadMapped(string dir, IBackend backend, Func<Qwen4Config, Qwen4Config>? adjust = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return LoadOn(dir, layers => LlmPlacement.Single(backend, layers), new Qwen4LoadOptions(), adjust, Qwen4MappedWeights.Load);
    }

    /// <summary>Tokens each new state's attention caches are allocated for up front (the context placement reserved, see
    /// <see cref="Qwen4Config.AttentionLayerReserveBytes"/>), from <see cref="Qwen4LoadOptions.ReservedContextTokens"/>; 0 starts them
    /// small and grows by doubling.</summary>
    public int ReservedContextTokens { get; }

    /// <summary>The device bytes a <see cref="MoeExpertOffload"/> attached to this model's first stage may hold, resolved from the
    /// device's live free memory: free VRAM less a reserve for activations, state and fragmentation, less the packed device bytes the
    /// non-expert weights still have to upload, less the attention caches the stage's layers preallocate for
    /// <see cref="ReservedContextTokens"/> (allocated at a sequence's first step, so not yet out of the free figure). The engine sizes
    /// the cache with it; zero on the CPU, where the experts are already host tensors and nothing uploads. Single-device loads only:
    /// it reads the first stage's backend and sums every layer's non-expert bytes, so a layer split must size each stage's cache from
    /// that stage's own accounting instead.</summary>
    public long ExpertOffloadBudgetBytes()
    {
        IBackend be = _layerBackends[0];
        if (!be.Device.IsCuda) return 0;
        DeviceMemoryUsage usage = be.GetDeviceMemoryUsage();
        if (usage.FreeBytes <= 0 || usage.TotalBytes <= 0) return 0;
        long nonExpert = NonExpertDeviceBytes();
        // WeightBytes is the backend's own count of resident weights with their casts; when it cannot report, assume nothing has
        // uploaded yet, which only shrinks the budget.
        long weightBytes = usage.WeightBytes >= 0 ? usage.WeightBytes : nonExpert;
        long remainingDense = Math.Max(0, nonExpert - Math.Max(0, weightBytes));
        long reserve = Math.Max(4L << 30, usage.TotalBytes / 10);
        int stageEnd = 0;
        while (stageEnd < _layerBackends.Length && ReferenceEquals(_layerBackends[stageEnd], be)) stageEnd++;
        return Math.Max(0, usage.FreeBytes - reserve - remainingDense - AttentionReserveBytes(0, stageEnd) - RecurrentReserveBytes(0, stageEnd));
    }

    /// <summary>Reply tokens a sequence's attention caches are sized for beyond its prompt when the caller names no reply budget.</summary>
    internal const int ReplyAllowance = 2048;

    /// <summary>Device memory left free beside a longer sequence's attention caches.</summary>
    private const long ContextHeadroomBytes = 512L << 20;

    /// <summary>The context a new sequence's attention caches are allocated for (<see cref="NewState(int)"/>): the load's reserve when the
    /// prompt and the reply fit it, otherwise the prompt, the reply (at least <see cref="ReplyAllowance"/>) and a margin, to a multiple of
    /// 1,024. A longer context is checked against each device stage's free memory (the driver's free bytes and the stream-ordered pool's
    /// idle bytes, where the released sequence's caches went) and refused by name with the numbers when it does not fit; nothing else on
    /// the device shrinks to pay for it. 0 (no reserve) keeps the caches growing by doubling. The reply is the request's
    /// <paramref name="replyTokens"/> (its <c>max_tokens</c>), or <see cref="ReplyAllowance"/> when the caller names none (0), so a request
    /// whose prompt and reply limit fit the reserve runs in it and its caches never grow.</summary>
    /// <exception cref="HartsyInferenceException">A device stage cannot hold the attention caches of the longer context (the caller's to fix:
    /// a shorter prompt or reply limit, or a larger reserve).</exception>
    internal int PlanSequenceContext(int promptTokens, int replyTokens)
    {
        int tokens = ContextFor(promptTokens, replyTokens);
        if (tokens == ReservedContextTokens) return tokens;
        int start = 0;
        while (start < _layerBackends.Length)
        {
            IBackend be = _layerBackends[start];
            int end = start;
            while (end < _layerBackends.Length && ReferenceEquals(_layerBackends[end], be)) end++;
            long extra = AttentionReserveBytes(start, end, tokens) - AttentionReserveBytes(start, end, ReservedContextTokens);
            DeviceMemoryUsage usage = be.Device.IsCpu ? default : be.GetDeviceMemoryUsage();
            long room = usage.FreeBytes + usage.PoolIdleBytes - ContextHeadroomBytes;
            if (!be.Device.IsCpu && usage.FreeBytes > 0 && extra > room)
            {
                throw new HartsyInferenceException($"A {tokens:N0}-token context needs {extra >> 20:N0} MB more on {be.Device} for the attention "
                    + $"caches of layers [{start},{end}), and {Math.Max(0, room) >> 20:N0} MB is free there beyond a {ContextHeadroomBytes >> 20} MB "
                    + $"headroom. The model was placed for {ReservedContextTokens:N0} tokens: shorten the prompt or the reply limit, or set "
                    + "vram.textContextTokens to the longer context and reload the model.");
            }
            start = end;
        }
        return tokens;
    }

    /// <summary>Sequence rows for a prompt, reply and attention padding, before the model window and the
    /// optional growth headroom. The placement planner uses the same minimum before allocating the trunk.</summary>
    public static long RequiredContextRows(int promptTokens, int replyTokens) =>
        (long)promptTokens + (replyTokens > 0 ? replyTokens : ReplyAllowance) + 8;

    /// <summary>The context <see cref="PlanSequenceContext"/> plans for a prompt and reply limit, without its memory check: the reserve when
    /// they fit it, else their own size to a multiple of 1,024; 0 without a reserve.</summary>
    internal int ContextFor(int promptTokens, int replyTokens)
    {
        if (ReservedContextTokens == 0) return 0;
        long wanted = RequiredContextRows(promptTokens, replyTokens);
        if (wanted <= ReservedContextTokens) return ReservedContextTokens;
        return (int)Math.Min(MaxSequenceTokens, (wanted + 1023) / 1024 * 1024);
    }

    /// <summary>One line for the load log: the context the attention caches are reserved for, what each device stage holds for it, and what
    /// a longer request does.</summary>
    public string DescribeContextReserve()
    {
        if (ReservedContextTokens == 0)
            return "Qwen4 attention caches: no context reserved; each sequence's caches start small and grow by doubling.";
        List<string> stages = [];
        int start = 0;
        while (start < _layerBackends.Length)
        {
            IBackend be = _layerBackends[start];
            int end = start;
            while (end < _layerBackends.Length && ReferenceEquals(_layerBackends[end], be)) end++;
            stages.Add($"{be.Device} layers [{start},{end}) {AttentionReserveBytes(start, end) / (1024.0 * 1024.0):N0} MB, "
                + $"{RecurrentReserveBytes(start, end) / (1024.0 * 1024.0):N0} MB of recurrent state and marks");
            start = end;
        }
        string source = ContextSetByUser ? "set by vram.textContextTokens" : "planned from the loading request; vram.textContextTokens sets it";
        return $"Qwen4 attention caches reserved for {ReservedContextTokens:N0} tokens ({source}): {string.Join("; ", stages)} "
            + $"({Qwen4Config.AttentionCacheBytesPerToken(_cfg.NumKvHeads, _cfg.HeadDim) / 1024.0:N0} KiB of F32 K/V per token per attention layer). "
            + "A request whose prompt and max_tokens fit it runs in them; a longer one gets caches of its own size when every stage has the room, "
            + "or is refused by name.";
    }

    /// <summary>Device bytes the full-attention layers of [<paramref name="start"/>, <paramref name="end"/>) preallocate for
    /// <see cref="ReservedContextTokens"/>: one <see cref="Qwen4Config.AttentionLayerReserveBytes"/> each, as <see cref="NewState"/>
    /// builds them.</summary>
    internal long AttentionReserveBytes(int start, int end) => AttentionReserveBytes(start, end, ReservedContextTokens);

    /// <summary><see cref="AttentionReserveBytes(int, int)"/> for a context of <paramref name="tokens"/>.</summary>
    private long AttentionReserveBytes(int start, int end, int tokens)
    {
        if (tokens == 0) return 0;
        int layers = 0;
        for (int i = start; i < end; i++)
            if (!_cfg.IsLinear(i)) layers++;
        return layers * Qwen4Config.AttentionLayerReserveBytes(tokens, _cfg.NumKvHeads, _cfg.HeadDim, _cfg.HiddenSize,
            _cfg.IndexerBudget, _cfg.IndexerCompressRatio, _cfg.IndexerHeadDim);
    }

    /// <summary>Packed device bytes of every matrix outside the routed experts (embeddings, lm_head, dense projections, the
    /// shared expert, routers): the floor of what the device still has to find room for while the expert cache grows. Casts are
    /// not counted — they are created inside the ops that need them, and a decode-only run never builds them, so counting them
    /// would shrink the budget forever.</summary>
    private long NonExpertDeviceBytes()
    {
        if (_nonExpertDeviceBytes < 0)
        {
            long bytes = 0;
            foreach (KeyValuePair<string, Tensor> kv in _m)
            {
                // The token embedding takes device bytes only when the first stage gathers from it; the per-layer table never enters _m.
                if (kv.Key == Prefix + "embed_tokens.weight" && _embedBackend is null) continue;
                if (kv.Key.IndexOf(".experts.", StringComparison.Ordinal) < 0)
                    bytes += Tensor.ComputeByteSize(kv.Value.Shape, kv.Value.DType);
            }
            // The gated-residual projections are F32 tensors that upload on first use.
            foreach (KeyValuePair<string, Tensor> kv in _tensors)
            {
                if (kv.Key.Contains("hyper_connection", StringComparison.Ordinal))
                    bytes += Tensor.ComputeByteSize(kv.Value.Shape, kv.Value.DType);
            }
            _nonExpertDeviceBytes = bytes;
        }
        return _nonExpertDeviceBytes;
    }

    /// <summary>Loads a Qwen4 checkpoint directory across the stages of <paramref name="placement"/>: each stage's decoder layers run on its
    /// backend, and lm_head runs on the last stage's. Every stage must be a CPU or CUDA backend; a split needs
    /// <see cref="Qwen4LoadOptions.ResidentWeights"/>.</summary>
    /// <exception cref="ArgumentException">The placement does not cover exactly the checkpoint's layers.</exception>
    /// <exception cref="NotSupportedException">A stage has no Qwen4 path, a split is not resident, or a stage's weights exceed its device budget.</exception>
    public static Qwen4Model Load(string dir, LlmPlacement placement, Qwen4LoadOptions options, Func<Qwen4Config, Qwen4Config>? adjust = null) =>
        LoadOn(dir, _ => placement, options, adjust, Qwen4ReferenceModel.LoadWeights);

    /// <summary>As <see cref="Load(string, LlmPlacement, Qwen4LoadOptions, Func{Qwen4Config, Qwen4Config}?)"/>, but the projection matrices
    /// stay mapped safetensors views in their stored dtype (a BF16 checkpoint keeps BF16) instead of the F32 decode
    /// <see cref="Qwen4ReferenceModel.LoadWeights"/> performs — the device path for a checkpoint too large to widen.</summary>
    public static Qwen4Model LoadMapped(string dir, LlmPlacement placement, Qwen4LoadOptions options, Func<Qwen4Config, Qwen4Config>? adjust = null) =>
        LoadOn(dir, _ => placement, options, adjust, Qwen4MappedWeights.Load);

    /// <summary>Reads the config and refuses an unrunnable placement before any weight file is read.</summary>
    private static Qwen4Model LoadOn(string dir, Func<int, LlmPlacement> placementFor, Qwen4LoadOptions options,
        Func<Qwen4Config, Qwen4Config>? adjust, Func<string, Func<Qwen4Config, Qwen4Config>?, Qwen4Weights> readWeights)
    {
        ArgumentNullException.ThrowIfNull(options);
        Qwen4Config cfg = ReadConfig(dir, adjust);
        LlmPlacement placement = placementFor(cfg.NumLayers);
        RequirePlacement(placement, options, cfg.NumLayers);
        Qwen4Weights loaded = readWeights(dir, adjust);
        try
        {
            return FromWeights(placement, loaded, options);
        }
        catch
        {
            // LIFO: borrowed tensor views must die before the checkpoint mapping they view.
            for (int i = loaded.Owned.Count - 1; i >= 0; i--) loaded.Owned[i].Dispose();
            throw;
        }
    }

    private static Qwen4Config ReadConfig(string dir, Func<Qwen4Config, Qwen4Config>? adjust)
    {
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
        return adjust is null ? cfg : adjust(cfg);
    }

    /// <summary>The one check a load runs before it reads weights: the placement tiles the layers, every stage is a CPU or CUDA backend, and a
    /// split keeps its weights resident. Any other backend is refused before it runs an op.</summary>
    internal static void RequirePlacement(LlmPlacement placement, Qwen4LoadOptions options, int numLayers)
    {
        placement.RequireCovers(numLayers, nameof(placement));
        foreach (LlmStage stage in placement.Stages)
        {
            if (!stage.Backend.Device.IsCpu && !stage.Backend.Device.IsCuda)
                throw new NotSupportedException($"Qwen4Model runs on the CPU and CUDA backends only; {stage.Backend.Device} has no Qwen4 path yet.");
        }
        if (placement.Stages.Count > 1 && !options.ResidentWeights)
            throw new NotSupportedException("A split Qwen4 placement needs ResidentWeights: each stage's dense weights must stay on its "
                + "device; without it every weight uploads lazily on first use and is never released.");
        if (options.OffloadedStages is { } offloaded && offloaded.Count != placement.Stages.Count)
            throw new ArgumentException($"{offloaded.Count} offloaded-stage flags for {placement.Stages.Count} stages.", nameof(options));
    }

    /// <summary>The CPU engine multiplies F32 matrices only: a packed matrix that this stage's layers, or lm_head on the last stage, would
    /// multiply is refused by name.</summary>
    private static void RequireF32ForCpu(LlmStage stage, bool last, Qwen4Weights loaded)
    {
        foreach (KeyValuePair<string, Tensor> kv in loaded.Matrices)
        {
            // A packed gated residual projection is read only by a device stage; a CPU stage reads its F32 decode.
            if (!kv.Value.DType.IsQuantized || kv.Key.EndsWith(PackedSuffix, StringComparison.Ordinal)) continue;
            int layer = LayerOf(kv.Key);
            bool mine = kv.Key == "lm_head.weight" ? last : layer >= stage.StartLayer && layer < stage.EndLayer;
            if (mine)
            {
                throw new NotSupportedException($"Qwen4Model on the CPU backend (layers [{stage.StartLayer},{stage.EndLayer})) reads F32 "
                    + $"matrices; '{kv.Key}' is {kv.Value.DType}, a packed quantized weight, which only the CUDA backend multiplies.");
            }
        }
    }

    /// <summary>The decoder layer a trunk key belongs to, or -1 for a key outside the layer stack.</summary>
    private static int LayerOf(string key)
    {
        string head = Prefix + "layers.";
        if (!key.StartsWith(head, StringComparison.Ordinal)) return -1;
        int end = key.IndexOf('.', head.Length);
        return end > head.Length && int.TryParse(key.AsSpan(head.Length, end - head.Length), out int layer) ? layer : -1;
    }

    /// <summary>The backend decoder layer <paramref name="layer"/> runs on.</summary>
    internal IBackend LayerBackend(int layer) => _layerBackends[layer];

    /// <summary>Decoder layer <paramref name="layer"/>'s MoE block, or null when the layer has none.</summary>
    internal MoeFeedForward? MoeBlock(int layer) => _moe[layer];

    /// <summary>Decoder layers, each with a slot in <see cref="MoeBlock"/>.</summary>
    internal int LayerCount => _moe.Length;

    /// <summary>Builds one <see cref="MoeFeedForward"/> per decoder layer from the checkpoint's <c>mlp.*</c> matrices: softmax router with
    /// top-k and renormalized weights, gated SwiGLU experts, and the sigmoid-gated shared expert — the same math the trunk's MoE always
    /// ran, now on the shared block the expert-offload path drives.</summary>
    private void BuildMoeLayers()
    {
        MoeConfig moe = new()
        {
            NumExperts = _cfg.NumExperts,
            NumExpertsPerTok = _cfg.NumExpertsPerTok,
            MoeIntermediateSize = _cfg.MoeIntermediateSize,
            SharedExpertIntermediateSize = _cfg.SharedExpertIntermediateSize,
            Scoring = MoeScoring.Softmax,
            NormTopKProb = true,
            GatedRoutedExperts = true,
            GatedSharedExpert = true,
            Activation = ActivationKind.Silu,
            FusedDecode = true,
        };
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            string layer = Prefix + $"layers.{i}";
            PrepareRouter(layer + ".mlp.gate.weight");
            if (_cfg.SharedExpertIntermediateSize > 0) PrepareRouter(layer + ".mlp.shared_expert_gate.weight");
            MoeFeedForward ff = new(moe, _d, lowVram: false);
            ff.LoadWeights(_m, layer);
            ff.CountPoolIdleAsRoom = true;
            _moe[i] = ff;
        }
    }

    // The MoE block reads F32 gate tensors. Own the conversion before loading the block so that
    // the stage preloads the same tensor and even a later load failure releases its private bytes.
    private void PrepareRouter(string key)
    {
        if (!_m.TryGetValue(key, out Tensor? source) || source.DType == DType.F32) return;
        Tensor converted = MoeFeedForward.RouterF32(source, key);
        _owned.Add(converted);
        _m[key] = converted;
    }

    /// <inheritdoc/>
    public int ExpertHiddenSize => _d;

    /// <inheritdoc/>
    public int ExpertIntermediateSize => _cfg.MoeIntermediateSize;

    private bool _hostExpertMissesOnly;

    /// <summary>Whether expert misses must use the attached CPU runner instead of uploading a temporary copy.
    /// Set between requests under the model lock. Fully resident stages are unaffected.</summary>
    public bool HostExpertMissesOnly
    {
        get => _hostExpertMissesOnly;
        set
        {
            if (_hostExpertMissesOnly == value) return;
            if (value && _moe.Any(static block => block?.Offload is { Host: null }))
                throw new NotSupportedException("Qwen4 needs a CPU expert runner to avoid temporary expert uploads.");
            foreach (MoeFeedForward? block in _moe)
                if (block is not null) block.HostExpertMissesOnly = value;
            _hostExpertMissesOnly = value;
        }
    }

    /// <summary>Every routed expert projection of every layer.</summary>
    public IEnumerable<Tensor> EnumerateExpertWeights()
    {
        for (int i = 0; i < _moe.Length; i++)
        {
            if (_moe[i] is not { } ff) continue;
            foreach (Tensor t in ff.EnumerateExpertWeights()) yield return t;
        }
    }

    /// <inheritdoc/>
    public IReadOnlyList<(int Layer, int ExpertCount)> AttachExpertOffload(MoeExpertOffload offload) =>
        AttachStageExpertOffload(offload, 0, _cfg.NumLayers);

    /// <summary>Routes the routed experts of layers [<paramref name="startLayer"/>, <paramref name="endLayer"/>) through
    /// <paramref name="offload"/> — the range one split stage owns, so each stage's offload registers only its own layers — and returns
    /// those layers with their expert counts, for seeding the cache. Attach before the first forward.</summary>
    public IReadOnlyList<(int Layer, int ExpertCount)> AttachStageExpertOffload(MoeExpertOffload offload, int startLayer, int endLayer)
    {
        ArgumentNullException.ThrowIfNull(offload);
        ArgumentOutOfRangeException.ThrowIfNegative(startLayer);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(endLayer, _cfg.NumLayers);
        List<(int, int)> layers = [];
        for (int i = startLayer; i < endLayer; i++)
        {
            if (_moe[i] is not { } ff) continue;
            ff.AttachOffload(offload, i);
            layers.Add((i, ff.NumExperts));
        }
        return layers;
    }

    /// <summary>The routed-expert tensors of layers [<paramref name="startLayer"/>, <paramref name="endLayer"/>), for a stage's expert-cache
    /// creation (they are kept out of the backend's auto-promotion).</summary>
    public IEnumerable<Tensor> EnumerateStageExpertWeights(int startLayer, int endLayer)
    {
        for (int i = startLayer; i < endLayer; i++)
        {
            if (_moe[i] is not { } ff) continue;
            foreach (Tensor t in ff.EnumerateExpertWeights()) yield return t;
        }
    }

    /// <summary>The non-expert weight groups of layers [<paramref name="startLayer"/>, <paramref name="endLayer"/>), plus lm_head when
    /// <paramref name="last"/>, for the dense preload an offloaded stage runs before its experts attach.</summary>
    public IEnumerable<IReadOnlyList<Tensor>> EnumerateStageDenseGroups(int startLayer, int endLayer, bool last) =>
        PreloadGroups(StageMatrices(startLayer, endLayer, last, includeExperts: false));

    /// <summary>Builds the trunk from already-read weights (the safetensors reader or <see cref="Qwen4GgufWeights"/>), taking ownership of them.</summary>
    /// <exception cref="NotSupportedException">The CPU backend was asked to multiply a quantized matrix: only the CUDA backend keeps quantized weights packed.</exception>
    internal static Qwen4Model FromWeights(IBackend backend, Qwen4Weights loaded)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(loaded);
        return FromWeights(LlmPlacement.Single(backend, loaded.Config.NumLayers), loaded, new Qwen4LoadOptions());
    }

    /// <summary>Builds the trunk across the stages of <paramref name="placement"/>, taking ownership of <paramref name="loaded"/>. Callers run
    /// <see cref="RequirePlacement"/> first; this checks what needs the weights: a packed matrix on a CPU stage, and each device stage's budget.
    /// A refusal before the trunk exists leaves the weights with the caller; a refusal while placing resident stages disposes them through
    /// <see cref="Dispose"/>, which frees whatever reached a device first.</summary>
    /// <exception cref="NotSupportedException">A CPU stage would multiply a packed quantized weight, or a device stage does not fit its budget.</exception>
    internal static Qwen4Model FromWeights(LlmPlacement placement, Qwen4Weights loaded, Qwen4LoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(placement);
        ArgumentNullException.ThrowIfNull(loaded);
        ArgumentNullException.ThrowIfNull(options);
        foreach (LlmStage stage in placement.Stages)
        {
            if (stage.Backend.Device.IsCpu) RequireF32ForCpu(stage, ReferenceEquals(stage, placement.Stages[^1]), loaded);
        }
        Qwen4Model model = new(placement, loaded, options);
        try
        {
            model.BuildBackendParameters();
            model.BuildMoeLayers();
            model.HostExpertMissesOnly = options.HostExpertMissesOnly;
            if (options.ResidentWeights) model.PlaceResidentStages(placement, options);
            else Logs.Info("Qwen4 load: token embedding on the host: the load keeps no resident weights.");
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Keeps each device stage's weights resident. Every stage's bytes, with the attention caches its layers preallocate
    /// (<see cref="AttentionReserveBytes"/>), must fit its device budget; all stages are checked before any
    /// upload, so a refusal names the stage and uploads nothing. The stage's matrices are recorded for <see cref="Dispose"/> before any upload,
    /// so a partial preload is still freed. A stage flagged in <see cref="Qwen4LoadOptions.OffloadedStages"/> keeps only its non-expert weights
    /// resident — its routed experts are governed by the <see cref="MoeExpertOffload"/> attached after the load. With
    /// <see cref="Qwen4LoadOptions.PreloadExperts"/> the dense weights are uploaded now; otherwise each layer's weights upload on first use.</summary>
    private void PlaceResidentStages(LlmPlacement placement, Qwen4LoadOptions options)
    {
        List<(IBackend Backend, List<KeyValuePair<string, Tensor>> Matrices)> plans = [];
        List<(IBackend Backend, List<Tensor> Weights)> small = [];
        for (int s = 0; s < placement.Stages.Count; s++)
        {
            LlmStage stage = placement.Stages[s];
            if (stage.Backend.Device.IsCpu) continue;
            bool last = ReferenceEquals(stage, placement.Stages[^1]);
            bool expertsOffloaded = options.OffloadedStages is { } offloaded && offloaded[s];
            List<KeyValuePair<string, Tensor>> matrices = StageMatrices(stage.StartLayer, stage.EndLayer, last, includeExperts: !expertsOffloaded);
            long need = 0;
            foreach (KeyValuePair<string, Tensor> kv in matrices) need += Tensor.ComputeByteSize(kv.Value.Shape, kv.Value.DType);
            need += StageParameterBytes(stage.StartLayer, stage.EndLayer, last);
            need += AttentionReserveBytes(stage.StartLayer, stage.EndLayer) + RecurrentReserveBytes(stage.StartLayer, stage.EndLayer);
            DeviceMemoryUsage usage = stage.Backend.GetDeviceMemoryUsage();
            long budget = LlmPlacement.DeviceBudget(usage.FreeBytes, usage.TotalBytes, options.PreloadExperts);
            if (need > budget)
            {
                throw new NotSupportedException($"Qwen4 layers [{stage.StartLayer},{stage.EndLayer}){(last ? " and lm_head" : "")} need "
                    + $"{need >> 20} MB on {stage.Backend.Device}, but its budget is {Math.Max(budget, 0) >> 20} MB "
                    + $"({usage.FreeBytes >> 20} MB free less headroom). Spread the layers over more devices, or load without ResidentWeights.");
            }
            // The token embedding joins the first stage when its device can gather a row of the table's type, the stage keeps no expert
            // offload (cached experts are worth more of its memory than the row read) and the budget still holds it; otherwise the host
            // decodes the row as before.
            if (s == 0)
            {
                Tensor embed = _m[Prefix + "embed_tokens.weight"];
                long embedBytes = Tensor.ComputeByteSize(embed.Shape, embed.DType);
                string? hostReason = options.AllowDeviceEmbedding
                    ? HostEmbedReason(stage.Backend, embed.DType, _d, expertsOffloaded, need, embedBytes, budget)
                    : "the placement budget leaves the table on the host";
                ulong token = hostReason is null ? stage.Backend.AllocDeviceTokenId() : 0;
                if (hostReason is null && token == 0) hostReason = $"{stage.Backend.Device} has no device token buffer";
                if (hostReason is null)
                {
                    _embedToken = token;
                    _embedBackend = stage.Backend;
                    matrices.Add(new KeyValuePair<string, Tensor>(Prefix + "embed_tokens.weight", embed));
                    Logs.Info($"Qwen4 load: token embedding {embed.DType}, {embedBytes >> 20} MB, on {stage.Backend.Device}.");
                }
                else
                {
                    Logs.Info($"Qwen4 load: token embedding {embed.DType}, {embedBytes >> 20} MB, on the host: {hostReason}.");
                }
            }
            plans.Add((stage.Backend, matrices));
            _deviceWeights.Add((stage.Backend, matrices.Select(kv => kv.Value).ToList()));
            small.Add((stage.Backend, StageSmallParameters(stage.StartLayer, stage.EndLayer, last)));
            _deviceWeights.Add(small[^1]);
        }
        foreach ((IBackend backend, List<KeyValuePair<string, Tensor>> matrices) in plans)
        {
            if (options.PreloadExperts) backend.PreloadWeightGroups(PreloadGroups(matrices));
        }
        if (_embedBackend is not null && !options.PreloadExperts) _embedBackend.PreloadWeights([_m[Prefix + "embed_tokens.weight"]]);
        foreach ((IBackend backend, List<Tensor> parameters) in small) backend.PreloadWeights(parameters);
    }

    /// <summary>The parameter tensors (<see cref="_tensors"/>) of decoder layers [<paramref name="start"/>, <paramref name="end"/>), plus the final
    /// mixer's when <paramref name="last"/>, below the size a device backend promotes to resident on its own: without a preload the gated
    /// residual's norm and inject weights would upload on every read. Their bytes are in <see cref="StageParameterBytes"/>.</summary>
    private List<Tensor> StageSmallParameters(int start, int end, bool last)
    {
        List<Tensor> parameters = [];
        foreach (KeyValuePair<string, Tensor> kv in _tensors)
        {
            int layer = LayerOf(kv.Key);
            bool mine = layer < 0 ? last : layer >= start && layer < end;
            if (mine && Tensor.ComputeByteSize(kv.Value.Shape, kv.Value.DType) < SmallParameterBytes) parameters.Add(kv.Value);
        }
        return parameters;
    }


    /// <summary>Device bytes of the F32 parameter tensors (<see cref="_tensors"/>) decoder layers [<paramref name="start"/>, <paramref name="end"/>) read, plus the
    /// final mixer's when <paramref name="last"/>: the gated-residual projections, about 1.4 GB on the 35B, which upload on first use and are not in the matrices.</summary>
    private long StageParameterBytes(int start, int end, bool last, Func<Tensor, bool>? resident = null)
    {
        long bytes = 0;
        foreach (KeyValuePair<string, Tensor> kv in _tensors)
        {
            int layer = LayerOf(kv.Key);
            bool mine = layer < 0 ? last : layer >= start && layer < end;
            if (mine && resident?.Invoke(kv.Value) != true)
                bytes = checked(bytes + Tensor.ComputeByteSize(kv.Value.Shape, kv.Value.DType));
        }
        return bytes;
    }

    /// <summary>Stage parameters that can still upload on first use. The final mixer's tensors
    /// belong only to the output stage. Ask the backend that owns these layers under the slot lock.</summary>
    public long PendingParameterBytes(int startLayer, int endLayer)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(startLayer);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(endLayer, startLayer);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(endLayer, _cfg.NumLayers);
        return StageParameterBytes(startLayer, endLayer, endLayer == _cfg.NumLayers, _layerBackends[startLayer].IsWeightResident);
    }

    /// <summary>A preload can skip individual matrices when device headroom changes during upload.</summary>
    internal long PendingDenseBytes(int startLayer, int endLayer)
    {
        long bytes = PendingParameterBytes(startLayer, endLayer);
        IBackend backend = _layerBackends[startLayer];
        foreach ((_, Tensor weight) in StageMatrices(startLayer, endLayer, endLayer == _cfg.NumLayers, includeExperts: false))
            if (!backend.IsWeightResident(weight)) bytes = checked(bytes + Tensor.ComputeByteSize(weight.Shape, weight.DType));
        return bytes;
    }

    /// <summary>The matrices of decoder layers [<paramref name="start"/>, <paramref name="end"/>), plus lm_head when <paramref name="last"/>.
    /// With <paramref name="includeExperts"/> false the routed-expert projections are left out — an offloaded stage's experts never
    /// reach the device budget.</summary>
    private List<KeyValuePair<string, Tensor>> StageMatrices(int start, int end, bool last, bool includeExperts = true)
    {
        List<KeyValuePair<string, Tensor>> matrices = [];
        foreach (KeyValuePair<string, Tensor> kv in _m)
        {
            int layer = LayerOf(kv.Key);
            // lm_head and the final mixer's packed projections run on the last stage.
            bool outputStage = kv.Key == "lm_head.weight" || kv.Key.StartsWith(Prefix + "hyper_connection_mixer.", StringComparison.Ordinal);
            bool mine = outputStage ? last : layer >= start && layer < end;
            if (!mine || (!includeExperts && IsExpertWeight(kv.Key))) continue;
            // A stage without the packed gated-read kernel built an F32 parameter instead. Upload only the representation it reads.
            if (kv.Key.EndsWith(PackedSuffix, StringComparison.Ordinal)
                && _tensors.ContainsKey(kv.Key[..^PackedSuffix.Length] + ".weight")) continue;
            matrices.Add(kv);
        }
        return matrices;
    }

    /// <summary>Whether a trunk key is a routed-expert projection (<c>mlp.experts.N.*_proj.weight</c>).</summary>
    private static bool IsExpertWeight(string key) => key.IndexOf(".experts.", StringComparison.Ordinal) >= 0;

    /// <summary>Groups routed experts by projection (one device allocation per projection, one member per expert); other weights stand alone.</summary>
    private static List<IReadOnlyList<Tensor>> PreloadGroups(List<KeyValuePair<string, Tensor>> matrices)
    {
        Dictionary<string, List<Tensor>> groups = new(StringComparer.Ordinal);
        foreach (KeyValuePair<string, Tensor> kv in matrices)
        {
            string group = kv.Key;
            int experts = group.IndexOf(".experts.", StringComparison.Ordinal);
            if (experts >= 0)
            {
                int index = experts + ".experts.".Length;
                group = group[..index] + group[(group.IndexOf('.', index) + 1)..];
            }
            if (!groups.TryGetValue(group, out List<Tensor>? members)) groups[group] = members = [];
            members.Add(kv.Value);
        }
        return [.. groups.Values.Cast<IReadOnlyList<Tensor>>()];
    }

    /// <summary>Runs the trunk over <paramref name="ids"/> and returns the logits, <c>[seq, vocab]</c> row-major.</summary>
    public float[] Logits(int[] ids) => Run(ids, null);

    /// <summary>Runs the trunk and returns the residual stream after each decoder layer, <c>[seq, hc * hidden]</c> each.</summary>
    public float[][] Streams(int[] ids)
    {
        List<float[]> streams = [];
        Run(ids, streams);
        return [.. streams];
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        // A resident weight's device copy is released by name, on the backend that holds it, not by disposing the tensor.
        // The host tensors and owned files are released even when a backend is already gone.
        try
        {
            ReleaseStepGraphs();
            ReleaseDecodeResources();
            foreach ((IBackend backend, List<Tensor> weights) in _deviceWeights) backend.FreeWeights(weights);
            _deviceWeights.Clear();
            foreach (IBackend backend in _layerBackends.Append(_outBackend).Distinct()) backend.FreeWeights(_tensors.Values);
        }
        finally
        {
            foreach (Tensor t in _tensors.Values) t.Dispose();
            _tensors.Clear();
            // LIFO: borrowed tensor views must die before the checkpoint mapping they view.
            for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
            _owned.Clear();
        }
    }

    /// <summary>Parameters the backend reads as tensors. The Qwen4 norms apply <c>1 + w</c>, folded here once so
    /// <see cref="IBackend.RmsNorm"/> computes the same product; the DeltaNet decay is <c>-exp(A_log)</c>.</summary>
    private void BuildBackendParameters()
    {
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            string p = Prefix + $"layers.{i}.";
            AddGatedResidualTensors(p + "attn_hyper_connection.", true, _layerBackends[i]);
            AddGatedResidualTensors(p + "mlp_hyper_connection.", true, _layerBackends[i]);
            if (_cfg.IsLinear(i))
            {
                string la = p + "linear_attn.";
                _tensors[la + "conv1d.weight"] = HostMath.Tensor(_w[la + "conv1d.weight"], ConvDim(), _cfg.LinearConvKernel);
                _tensors[la + "dt_bias"] = HostMath.Tensor(_w[la + "dt_bias"], _cfg.LinearNumValueHeads);
                float[] decay = new float[_cfg.LinearNumValueHeads];
                float[] aLog = _w[la + "A_log"];
                for (int h = 0; h < decay.Length; h++) decay[h] = -MathF.Exp(aLog[h]);
                _tensors[la + "neg_exp_A"] = HostMath.Tensor(decay, decay.Length);
                _tensors[la + "norm.weight"] = HostMath.Tensor(_w[la + "norm.weight"], _cfg.LinearValueHeadDim);
            }
            else
            {
                string sa = p + "self_attn.";
                _tensors[sa + "q_norm.weight"] = Folded(_w[sa + "q_norm.weight"], _cfg.HeadDim);
                _tensors[sa + "k_norm.weight"] = Folded(_w[sa + "k_norm.weight"], _cfg.HeadDim);
            }
        }
        AddGatedResidualTensors(Prefix + "hyper_connection_mixer.", false, _outBackend);
        BuildSelectionWeights();
        AddNgramTensors();
        // The PLE projections are the two big matrix products of a decode step (about 84 MB read per token on the host); a device stage runs them there.
        foreach (int layer in _ple.Keys)
        {
            if (_layerBackends[layer].Device.IsCpu) continue;
            string pp = Prefix + $"layers.{layer}.ple.";
            _tensors[pp + "key_proj.weight"] = HostMath.Tensor(_w[pp + "key_proj.weight"], _D, _cfg.PleEmbedDim);
            _tensors[pp + "value_proj.weight"] = HostMath.Tensor(_w[pp + "value_proj.weight"], _d, _cfg.PleEmbedDim);
        }
        // The many-row PLE path's weights on every stage; a host stage gets its own projection tensors.
        foreach ((int layer, Qwen4PleLayer ple) in _ple)
        {
            string pp = Prefix + $"layers.{layer}.ple.";
            Qwen4PleTensors rows = ple.CreateTensors(_tensors.GetValueOrDefault(pp + "key_proj.weight"),
                _tensors.GetValueOrDefault(pp + "value_proj.weight"));
            int k = 0;
            foreach (Tensor t in rows.All())
            {
                if (!_tensors.ContainsValue(t)) _tensors[pp + $"rows.{k++}"] = t;
            }
            _pleRows[layer] = rows;
        }
    }

    /// <summary>Layer <paramref name="layer"/>'s PLE projections on <paramref name="backend"/>, or null on a host stage.</summary>
    private Qwen4PleDevice? PleDeviceFor(int layer, IBackend backend)
    {
        string pp = Prefix + $"layers.{layer}.ple.";
        return backend.Device.IsCpu || !_tensors.TryGetValue(pp + "key_proj.weight", out Tensor? key)
            ? null : new Qwen4PleDevice(backend, key, _tensors[pp + "value_proj.weight"]);
    }

    private int ConvDim() => Qwen4Config.DeltaNetConvDim(_cfg.LinearNumKeyHeads, _cfg.LinearKeyHeadDim, _cfg.LinearNumValueHeads, _cfg.LinearValueHeadDim);

    private static Tensor Folded(float[] w, int dim)
    {
        float[] one = new float[dim];
        for (int c = 0; c < dim; c++) one[c] = 1f + w[c];
        return HostMath.Tensor(one, dim);
    }

    private float[] Run(int[] ids, List<float[]>? streams) => Project(Hidden(ids, streams), ids.Length);

    /// <summary>The final hidden rows after the output mixer, <c>[seq, hidden]</c> row-major, before <c>lm_head</c>. Full recompute over
    /// <paramref name="ids"/>: a fresh state, so every row is computed from the whole sequence. Its attention caches grow with the ids
    /// rather than reserve <see cref="ReservedContextTokens"/>.</summary>
    public float[] Hidden(int[] ids) => Hidden(ids, null);

    /// <summary>Bytes the carried state of a <paramref name="tokens"/>-long sequence holds: per token, the attention keys and values, the
    /// indexer's raw and pooled keys; and, fixed, each Gated DeltaNet layer's conv history and recurrent state and the n-gram layer's conv window.</summary>
    internal long EstimateStateBytes(int tokens)
    {
        long perToken = 4;   // the id
        long fixedBytes = 0;
        int kvWidth = _cfg.NumKvHeads * _cfg.HeadDim, Di = _cfg.IndexerHeadDim, G = Math.Max(1, _cfg.IndexerCompressRatio);
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            if (_cfg.IsLinear(i))
                fixedBytes += _cfg.DeltaNetStateBytes();
            else
                perToken += (2L * kvWidth + Di + Di / G) * sizeof(float);
            if (_ple.ContainsKey(i)) fixedBytes += (long)(_cfg.PleConvKernel - 1) * _cfg.NgramSize * _D * sizeof(float);
        }
        return fixedBytes + tokens * perToken;
    }

    /// <summary>A sequence's carried state, empty: nothing processed, every layer's history at its initial value.</summary>
    /// <param name="reserve">Allocate the attention caches for <see cref="ReservedContextTokens"/>; a one-off recompute passes false,
    /// so it never holds a second reserve beside the sequence's own.</param>
    internal Qwen4DecodeState NewState(bool reserve = true) => NewState(reserve ? ReservedContextTokens : 0);

    /// <summary>A sequence's carried state, empty, its attention caches allocated for <paramref name="reserveTokens"/> on their first
    /// append (0 starts them small and grows by doubling).</summary>
    internal Qwen4DecodeState NewState(int reserveTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegative(reserveTokens);
        Qwen4DecodeState st = new(_cfg.NumLayers);
        for (int i = 0; i < _cfg.NumLayers; i++)
        {
            Qwen4LayerState ls = st.Layers[i];
            if (_cfg.IsLinear(i))
            {
                ls.ConvHistory = HostMath.Tensor(new float[(_cfg.LinearConvKernel - 1) * ConvDim()], _cfg.LinearConvKernel - 1, ConvDim());
                ls.Recurrent = HostMath.Tensor(new float[_cfg.LinearNumValueHeads * _cfg.LinearValueHeadDim * _cfg.LinearKeyHeadDim],
                    _cfg.LinearNumValueHeads, _cfg.LinearValueHeadDim, _cfg.LinearKeyHeadDim);
            }
            else
            {
                ls.Attention = new Qwen4AttentionCache(_cfg, new Qwen4IndexerCache(_cfg, _w, Prefix + $"layers.{i}.self_attn.indexer."),
                    reserveTokens);
            }
            // The n-gram layer's dilated conv reads back (kernel - 1) x dilation positions; nothing older is kept.
            if (_ple.ContainsKey(i)) ls.PleGated = new Qwen4Rows(_D, keepRows: (_cfg.PleConvKernel - 1) * _cfg.NgramSize);
        }
        return st;
    }

    /// <summary>Runs the new <paramref name="ids"/> on top of the sequence <paramref name="st"/> holds and returns their final hidden rows,
    /// <c>[new, hidden]</c>. Each layer reads its carried past, so a decode step costs its own rows, not the sequence. The first call on
    /// an empty state is the prefill; the result is the same as <see cref="Hidden(int[])"/> over the whole sequence.</summary>
    /// <param name="streams">When given, the residual stream after each layer for the new rows, appended in layer order.</param>
    /// <param name="imageTokenId">The image placeholder id whose rows <paramref name="imageRows"/> replaces, or -1 for a text-only call.</param>
    /// <param name="imageRows">The image feature rows, <c>[placeholders, hidden]</c> host F32, in placeholder order.</param>
    /// <param name="positions">Axis-major M-RoPE positions of the new rows, <c>[3 · ids.Length]</c>; null for text positions.</param>
    /// <param name="cancel">Checked before the call and between its passes (on both stages of a pipelined prefill). A cancel before the first
    /// pass leaves the state as it was; one after a pass faults the state (its rows are part of the call), so the caller starts the next
    /// request on a fresh one.</param>
    internal float[] Advance(Qwen4DecodeState st, int[] ids, List<float[]>? streams, int imageTokenId = -1, float[]? imageRows = null,
        int[]? positions = null, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(st);
        ArgumentNullException.ThrowIfNull(ids);
        st.ThrowIfDisposed();
        cancel.ThrowIfCancellationRequested();
        if (st.Faulted)
            throw new InvalidOperationException("The decode state is faulted: a previous call failed partway through. Start a new state.");
        if (ids.Length == 0) throw new ArgumentException("The sequence is empty.", nameof(ids));
        if (positions is not null && positions.Length != 3 * ids.Length)
            throw new ArgumentException($"Expected {3 * ids.Length} axis-major positions, got {positions.Length}.", nameof(positions));
        int placeholders = 0;
        foreach (int id in ids)
        {
            if (id < 0 || id >= _V) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
            if (id == imageTokenId) placeholders++;
        }
        // Each pass takes the rows of its own placeholders in order, so the rows must fill the placeholders exactly.
        if (imageRows is not null && imageRows.Length != (long)placeholders * _d)
        {
            throw new ArgumentException($"The ids hold {placeholders} image placeholders; {imageRows.Length} feature values is not "
                + $"{placeholders} rows of {_d}.", nameof(imageRows));
        }
        long sequence = (long)st.Length + ids.Length;
        if (sequence > MaxSequenceTokens)
        {
            string limit = MaxSequenceTokens == ContextLimit
                ? $"past this model's context of {ContextLimit:N0}"
                : $"past the {MaxSequenceTokens:N0} tokens the engine's per-token state holds for this model";
            throw new InvalidOperationException($"The conversation is {sequence:N0} tokens, {limit}. Shorten the prompt or the reply limit (max tokens).");
        }
        // Only the host selection route builds a mask over every earlier row; the device route's passes are bounded by their activations.
        int rows = HostSelection ? PassRows(st.Length, ids.Length, MaxPassRows) : Math.Min(MaxPassRows, DevicePassRows);
        // The pipelined passes are text passes: they embed without feature rows and rotate at the row index.
        int? pipeline = imageRows is null && positions is null && streams is null && st.PositionDelta == 0 ? PipelineBoundary() : null;
        // On a split the partition is a function of the call's length and the placement alone: whether the pipeline runs (or the profiler
        // serializes the passes) never changes the rows a pass holds. An out-of-memory retry halves from there.
        if (!HostSelection && MaxPassRows == int.MaxValue && SplitPasses) rows = Math.Min(rows, PipelinePassRows(ids.Length));
        if (ids.Length <= rows) return AdvancePassRetrying(st, ids, streams, imageTokenId, imageRows, positions);

        // Even passes of at most `rows` rows: each carries the state of the rows before it (on the CPU the one-pass result to the bit). An image
        // call's feature rows and M-RoPE positions are cut with its ids; every layer is causal per row, so a pass may end inside an image.
        int passes = (ids.Length + rows - 1) / rows, size = (ids.Length + passes - 1) / passes;
        if (pipeline is int boundary) return AdvancePipelined(st, ids, size, boundary, cancel);
        float[] hidden = new float[checked(ids.Length * _d)];
        float[][]? layerStreams = null;
        if (streams is not null)
        {
            layerStreams = new float[_cfg.NumLayers][];
            for (int i = 0; i < layerStreams.Length; i++) layerStreams[i] = new float[checked(ids.Length * _D)];
        }
        int imageRowsTaken = 0;
        for (int at = 0; at < ids.Length; at += size)
        {
            if (at > 0) ThrowIfCancelledBetweenPasses(st, cancel);
            PassHookForTest?.Invoke(at / size, 0);
            int count = Math.Min(size, ids.Length - at);
            int[] chunk = ids[at..(at + count)];
            List<float[]>? part = streams is null ? null : [];
            float[]? chunkRows = imageRows is null ? null : ImageRowsOf(chunk, imageTokenId, imageRows, ref imageRowsTaken);
            int[]? chunkPositions = positions is null ? null : PositionsOf(positions, ids.Length, at, count);
            AdvancePassRetrying(st, chunk, part, imageTokenId, chunkRows, chunkPositions).CopyTo(hidden, at * _d);
            for (int i = 0; part is not null && i < part.Count; i++) part[i].CopyTo(layerStreams![i], at * _D);
        }
        if (layerStreams is not null) streams!.AddRange(layerStreams);
        // Text after the call resumes past its highest position on any axis, wherever in the call that row sat.
        if (positions is not null) st.PositionDelta = NextPosition(positions) - st.Length;
        return hidden;
    }

    /// <summary>The first layer of the second stage when a many-pass prefill can run as a two-stage pipeline: the layers sit on exactly two
    /// backends, one run each, the output backend is the second stage's, the device selection route is in use and <c>numerics.qwen4StagePipeline</c>
    /// is on; null otherwise. Profiling keeps the passes serial (its scopes sync and count per stage).</summary>
    private int? PipelineBoundary()
    {
        if (!HartsyInference.Core.Configuration.EngineKnobs.Qwen4StagePipeline.Value || HostSelection || StageProfiler.Enabled) return null;
        int boundary = -1;
        for (int i = 1; i < _layerBackends.Length; i++)
        {
            if (ReferenceEquals(_layerBackends[i], _layerBackends[i - 1])) continue;
            if (boundary >= 0) return null;
            boundary = i;
        }
        // The second stage's thread also reads the output on the output backend, so that must be its own, never the first stage's.
        return boundary > 0 && !ReferenceEquals(_layerBackends[0], _layerBackends[^1]) && ReferenceEquals(_outBackend, _layerBackends[^1])
            ? boundary : null;
    }

    /// <summary>True when the device route cuts a call into <see cref="PipelinePassRows"/> passes: <c>numerics.qwen4SplitPasses</c> is on and
    /// the layers sit on exactly two stages, one run each (the placement the pipeline serves), whether or not the pipeline itself runs.</summary>
    private bool SplitPasses
    {
        get
        {
            if (!HartsyInference.Core.Configuration.EngineKnobs.Qwen4SplitPasses.Value) return false;
            int changes = 0;
            for (int i = 1; i < _layerBackends.Length; i++)
                if (!ReferenceEquals(_layerBackends[i], _layerBackends[i - 1])) changes++;
            return changes == 1 && !ReferenceEquals(_layerBackends[0], _layerBackends[^1]);
        }
    }

    /// <summary>Rows of one pass of a <paramref name="rows"/>-row call on a split (<see cref="SplitPasses"/>): smaller passes than
    /// <see cref="DevicePassRows"/>, so the second stage starts sooner and the stages overlap longer. Below 1,024 rows the call stays one
    /// pass.</summary>
    internal static int PipelinePassRows(int rows) => rows < 1024 ? DevicePassRows : rows <= 4096 ? 512 : 1024;

    /// <summary>Passes run by <see cref="AdvancePipelined"/> since the model was built; tests read it.</summary>
    internal long PipelinedPasses { get; private set; }

    /// <summary>Calls of <see cref="AdvancePass"/> since the model was built, one-token steps included; tests read it.</summary>
    internal long AdvancePasses { get; private set; }

    /// <summary>Test hook: called with the pass index and the stage (0 for a serial pass or the first stage, 1 for the second stage's thread)
    /// as each pass of a many-pass <see cref="Advance"/> starts.</summary>
    internal Action<int, int>? PassHookForTest { get; set; }

    /// <summary>Test hook: called with the layer index and the pass's rows as each layer of an eager pass starts (a failure injected here
    /// leaves the earlier layers advanced).</summary>
    internal Action<int, int>? LayerHookForTest { get; set; }

    /// <summary>Stops a many-pass call at a pass boundary when <paramref name="cancel"/> is set. The rows of the passes already run are in
    /// the state but the call's are not all there, so the state is faulted and the caller starts over on a fresh one.</summary>
    private static void ThrowIfCancelledBetweenPasses(Qwen4DecodeState st, CancellationToken cancel)
    {
        if (!cancel.IsCancellationRequested) return;
        st.Faulted = true;
        cancel.ThrowIfCancellationRequested();
    }

    /// <summary><see cref="Advance"/>'s passes of <paramref name="size"/> rows on a two-stage placement, pipelined: while the second stage runs
    /// pass N on its own thread, the first stage runs pass N + 1. Each stage still runs its passes in order over its own layers' carried
    /// state, and every op sees the inputs the serial passes give it, so the rows are the serial result to the bit when both take the same
    /// routes (a grouped expert call declined for room can differ). The hand-off is the stream read back from the first stage, as at any
    /// stage boundary. The first stage runs a pass ahead, so a pass cannot be retried alone: on a device placement a mark is taken at the
    /// start of the call, and again at the end of the pass that makes the attention layers' selection live (the second stage is drained
    /// there, once a call; a mark from before that point cannot be gone back to). An out-of-memory failure takes the state back to the
    /// latest mark and runs the rest of the call as even serial passes of at most half the rows, with a warning; a failure in the pass
    /// that makes the selection live cannot go back, and stands with the state faulted, as on the serial path.</summary>
    private float[] AdvancePipelined(Qwen4DecodeState st, int[] ids, int size, int boundary, CancellationToken cancel)
    {
        float[] hidden = new float[checked(ids.Length * _d)];
        IBackend head = _layerBackends[0], tail = _layerBackends[^1];
        // Text rows at their row index, as AdvancePass sets it for a text pass; no pass of it is a prepared decode step.
        _ropeDelta = 0;
        _selectionStepWritten.Clear();
        Task? second = null;
        // Wall time each stage works and the first stage waits for the second, for the log line after the passes.
        long firstTicks = 0, secondTicks = 0, waitTicks = 0, began = Stopwatch.GetTimestamp();
        // The first stage's first n-gram layer, whose table rows are read a pass ahead; -1 when the stage has none.
        // Only the device rows route takes the rows read ahead; with it off the layer reads its own, so none are read ahead.
        int pleLayer = -1;
        if (HartsyInference.Core.Configuration.EngineKnobs.Qwen4DeviceNgramRows.Value)
        {
            foreach (int layer in _ple.Keys)
                if (layer < boundary && (pleLayer < 0 || layer < pleLayer)) pleLayer = layer;
        }
        Task<float[]>? ahead = null;
        StateMark? mark = RetryMark(st, ids.Length, null);
        int markAt = 0;
        try
        {
            for (int at = 0; at < ids.Length; at += size)
            {
                // The catch below joins a running second stage and faults the state.
                if (at > 0) cancel.ThrowIfCancellationRequested();
                // The pass before made the selection live: drain the second stage at this boundary and mark here.
                if (at > 0 && mark is not null && SelectionWentLive(mark, st.Length))
                {
                    second?.GetAwaiter().GetResult();
                    second = null;
                    // Drop the reference before disposal. A failed replacement cannot roll back to a released mark.
                    StateMark previous = mark;
                    mark = null;
                    previous.Dispose();
                    mark = RetryMark(st, ids.Length - at, null);
                    markAt = at;
                    PipelineRemarks++;
                }
                int pass = at / size;
                PassHookForTest?.Invoke(pass, 0);
                int count = Math.Min(size, ids.Length - at), offset = at, start = st.Length;
                int[] part = ids[at..(at + count)];
                st.Ids.AddRange(part);
                int[] all = st.Ids.ToArray();
                float[] handoff;
                long firstBegan = Stopwatch.GetTimestamp();
                if (pleLayer >= 0)
                {
                    // The first stage's n-gram rows depend on the ids alone: this pass takes the rows read while the last pass ran, and the
                    // next pass's are read while this one runs on the device. The reads stay one at a time.
                    float[] rows = ahead is null ? _ple[pleLayer].Embeddings(all, start, count) : ahead.GetAwaiter().GetResult();
                    ahead = null;
                    _pleGiven = new PleGiven(pleLayer, start, rows);
                    if (at + count < ids.Length)
                    {
                        int nextCount = Math.Min(size, ids.Length - at - count), nextStart = start + count;
                        int[] nextAll = [.. all, .. ids.AsSpan(at + count, nextCount)];
                        Qwen4PleLayer layerAhead = _ple[pleLayer];
                        Interlocked.Increment(ref _pleReadAheadsStarted);
                        ahead = Task.Run(() =>
                        {
                            try
                            {
                                return layerAhead.Embeddings(nextAll, nextStart, nextCount);
                            }
                            finally
                            {
                                Interlocked.Increment(ref _pleReadAheadsSettled);
                            }
                        });
                    }
                }
                try
                {
                    Tensor x;
                    using (StageProfiler.Begin(head, StageName, "embed")) x = EmbedStream(part, count, -1, null);
                    x = RunLayers(st, x, count, all, start, null, null, 0, boundary);
                    using (x) handoff = x.AsReadOnlySpan<float>().ToArray();
                }
                finally
                {
                    _pleGiven = null;
                    ReleaseRopeTables(head);
                }
                // The second stage takes passes in order: pass N must leave its layers before pass N + 1 enters them.
                long waitBegan = Stopwatch.GetTimestamp();
                firstTicks += waitBegan - firstBegan;
                second?.GetAwaiter().GetResult();
                waitTicks += Stopwatch.GetTimestamp() - waitBegan;
                second = Task.Run(() =>
                {
                    long secondBegan = Stopwatch.GetTimestamp();
                    // A cancelled call stops here too; the state is faulted either way, so the stage need not finish the pass.
                    cancel.ThrowIfCancellationRequested();
                    PassHookForTest?.Invoke(pass, 1);
                    try
                    {
                        Tensor y = RunLayers(st, HostMath.Tensor(handoff, count, _n, _d), count, all, start, null, null, boundary);
                        if (!ReferenceEquals(tail, _outBackend)) y = MoveStream(y, count);
                        using (y)
                        {
                            (Tensor finalRows, _) = ReadGatedResidual(_outBackend, y, count, Prefix + "hyper_connection_mixer.");
                            using (finalRows) finalRows.AsReadOnlySpan<float>().CopyTo(hidden.AsSpan(offset * _d, count * _d));
                        }
                    }
                    finally
                    {
                        ReleaseRopeTables(tail);
                        Interlocked.Add(ref secondTicks, Stopwatch.GetTimestamp() - secondBegan);
                    }
                });
                PipelinedPasses++;
            }
            second?.GetAwaiter().GetResult();
            double ms = 1000.0 / Stopwatch.Frequency;
            Logs.Debug($"Qwen4 pipelined prefill: {ids.Length} rows in passes of {size}, {(Stopwatch.GetTimestamp() - began) * ms:F0} ms; "
                + $"stage 1 worked {firstTicks * ms:F0} ms and waited {waitTicks * ms:F0} ms for stage 2, "
                + $"stage 2 worked {Interlocked.Read(ref secondTicks) * ms:F0} ms.");
            return hidden;
        }
        catch (OutOfVramException ex) when (mark is not null)
        {
            try { second?.Wait(); } catch (AggregateException) { }
            try { ahead?.Wait(); } catch (AggregateException) { }
            _pleGiven = null;
            st.Faulted = true;
            if (!RollBackAfterOutOfMemory(st, mark)) throw;
            // The state now owns the restored values. Free the temporary copy before a serial pass can take its own retry mark.
            StateMark restored = mark;
            mark = null;
            restored.Dispose();
            ThrowIfCancelledBetweenPasses(st, cancel);
            RetriedPasses++;
            // Even passes of at most half the rows over the rest, as a call of those rows capped at that many would run them.
            int rest = ids.Length - markAt, rows = Math.Max(1, size / 2), passes = (rest + rows - 1) / rows;
            int retrySize = (rest + passes - 1) / passes;
            LastPipelineRetryFrom = markAt;
            Logs.Warning($"[Qwen4] A pipelined {ids.Length}-row prefill ran out of device memory ({ex.Message}); the rows from {markAt:N0} run "
                + $"again from the state before them as {passes} serial passes of up to {retrySize} rows.");
            for (int at = markAt; at < ids.Length; at += retrySize)
            {
                if (at > markAt) ThrowIfCancelledBetweenPasses(st, cancel);
                int count = Math.Min(retrySize, ids.Length - at);
                AdvancePassRetrying(st, ids[at..(at + count)], null, -1, null, null).CopyTo(hidden, at * _d);
            }
            return hidden;
        }
        catch
        {
            // Let a running second stage (and a read ahead) finish before the state is given up; the sequence cannot be continued either way.
            try { second?.Wait(); } catch (AggregateException) { }
            try { ahead?.Wait(); } catch (AggregateException) { }
            st.Faulted = true;
            throw;
        }
        finally
        {
            mark?.Dispose();
        }
    }

    /// <summary>Marks a pipelined call took at the pass where its selection went live (<see cref="AdvancePipelined"/>); tests read it.</summary>
    internal long PipelineRemarks { get; private set; }

    /// <summary>The row the last pipelined out-of-memory retry ran again from; tests read it.</summary>
    internal int LastPipelineRetryFrom { get; private set; } = -1;

    /// <summary>Whether a state of <paramref name="length"/> rows has its attention layers' selection live where <paramref name="mark"/> had
    /// not: the rows past the selection budget (whole groups, as <see cref="Qwen4AttentionCache.AllVisible"/> counts them).</summary>
    private bool SelectionWentLive(StateMark mark, int length)
    {
        int G = Math.Max(1, _cfg.IndexerCompressRatio);
        if (length / G <= _cfg.IndexerBudget / G) return false;
        for (int i = 0; i < mark.IndexerLive.Length; i++)
            if (!_cfg.IsLinear(i) && !mark.IndexerLive[i]) return true;
        return false;
    }

    /// <summary>A cap on the rows of one pass, on top of the mask budget. Unlimited by default, so a prompt of up to 4,096 tokens is one
    /// pass as before; tests lower it to split a short sequence.</summary>
    internal int MaxPassRows { get; set; } = int.MaxValue;

    /// <summary>The longest sequence a state holds: the context length the checkpoint declares (<see cref="ContextLimit"/>), and never more
    /// rows than the widest per-token row table fits in one array.</summary>
    internal int MaxSequenceTokens => Math.Min(ContextLimit, Array.MaxLength / _D);

    /// <summary>The context length the checkpoint declares; <see cref="int.MaxValue"/> when it declares none.</summary>
    internal int ContextLimit { get; set; } = int.MaxValue;

    /// <summary>Rows one pass runs on the device selection route: the stream (32 KiB a row on the 35B), the MoE's grouped rows and the
    /// indexer's scores (a row per complete group) scale with it, and fewer, larger passes keep the expert multiplies efficient.</summary>
    // TODO(qwen4): default prefill is slower than llama.cpp on the same GGUF; numerics.qwen4SplitPasses and numerics.qwen4DensePaged close it at an accuracy cost.
    // Close the gap without that cost (numbers: the Qwen4 pod-gate row in docs/Checklists/MODEL_STATUS_LLM.md).
    public const int DevicePassRows = 2048;

    /// <summary>Passes that ran out of device memory and ran again as two halves (<see cref="AdvancePassRetrying"/>), and calls of pipelined
    /// passes that ran again serially (<see cref="Advance"/>).</summary>
    internal long RetriedPasses { get; private set; }

    /// <summary>Rows a pass must have for <see cref="AdvancePassRetrying"/> to take a mark before it and retry it as two halves.</summary>
    internal const int MinRetryRows = 32;

    /// <summary><see cref="AdvancePass"/>, and on the device selection route, when a pass of at least <see cref="MinRetryRows"/> rows runs
    /// out of device memory (<see cref="OutOfVramException"/> only; another failure stands), the state goes back to the mark taken before
    /// it (<see cref="TryRollBack"/>) and the pass runs again once as two halves, with a warning. On the CPU the halves give the same rows;
    /// on CUDA they can change rounding and, through it, a discrete choice (a top-k selection, an argmax), so a request that would
    /// otherwise have failed gets an answer that can differ from the full pass's. The failure stands, with the state faulted, when no mark
    /// could be taken (it needs memory too) or the state cannot go back to it (an indexer went live during the pass). The failed attempt's
    /// expert-offload stats and admissions stay counted.</summary>
    private float[] AdvancePassRetrying(Qwen4DecodeState st, int[] ids, List<float[]>? streams, int imageTokenId, float[]? imageRows,
        int[]? positions)
    {
        StateMark? mark = RetryMark(st, ids.Length, streams);
        try
        {
            return AdvancePass(st, ids, streams, imageTokenId, imageRows, positions);
        }
        catch (OutOfVramException ex) when (mark is not null)
        {
            if (!RollBackAfterOutOfMemory(st, mark)) throw;
            RetriedPasses++;
            Logs.Warning($"[Qwen4] A {ids.Length}-row pass ran out of device memory ({ex.Message}); it runs again as "
                + "two halves from the state before it.");
            int half = ids.Length / 2, taken = 0;
            int[] first = ids[..half], second = ids[half..];
            float[]? firstRows = imageRows is null ? null : ImageRowsOf(first, imageTokenId, imageRows, ref taken);
            float[]? secondRows = imageRows is null ? null : ImageRowsOf(second, imageTokenId, imageRows, ref taken);
            float[] hidden = new float[checked(ids.Length * _d)];
            AdvancePass(st, first, null, imageTokenId, firstRows, positions is null ? null : PositionsOf(positions, ids.Length, 0, half))
                .CopyTo(hidden, 0);
            AdvancePass(st, second, null, imageTokenId, secondRows,
                positions is null ? null : PositionsOf(positions, ids.Length, half, ids.Length - half)).CopyTo(hidden, half * _d);
            // As the one pass would: text after the call resumes past the highest position of the whole call, not of its second half.
            if (positions is not null) st.PositionDelta = NextPosition(positions) - st.Length;
            return hidden;
        }
        finally
        {
            mark?.Dispose();
        }
    }

    /// <summary>Takes a state that a failed pass left half advanced (and faulted) back to <paramref name="mark"/> for a retry. False, with the
    /// state faulted, when it cannot go back; a rollback that throws (a copy that fails on the device that just ran out of memory) leaves the
    /// state faulted too, so the caller replaces it rather than continue on it.</summary>
    private bool RollBackAfterOutOfMemory(Qwen4DecodeState st, StateMark mark)
    {
        st.Faulted = false;
        bool back;
        try
        {
            if (FailNextRollBackForTest)
            {
                FailNextRollBackForTest = false;
                throw new OutOfVramException("A rollback copy failed for the test.");
            }
            back = TryRollBack(st, mark);
        }
        catch
        {
            st.Faulted = true;
            throw;
        }
        if (!back)
        {
            st.Faulted = true;
            Logs.Warning("[Qwen4] A pass that ran out of device memory is not run again: the state cannot go back to the mark before it (an "
                + "attention layer's selection went live after it). The request fails and the next one starts on a fresh state.");
        }
        return back;
    }

    /// <summary>Test hook: the next rollback after an out-of-memory pass throws, as a device copy that fails would.</summary>
    internal bool FailNextRollBackForTest { get; set; }

    /// <summary>Whether a pass that runs out of device memory is retried (<see cref="AdvancePassRetrying"/>): when a layer runs on a device.
    /// A placement of CPU stages only never takes the pre-pass mark; tests turn it on there.</summary>
    internal bool RetryOutOfMemoryPasses { get; set; }

    /// <summary>The mark <see cref="AdvancePassRetrying"/> retries a pass from, or null when the pass is not retried: retries off, the host
    /// selection route, a pass under <see cref="MinRetryRows"/> rows (a decode step), a call that collects the per-layer streams, or a mark
    /// the memory cannot hold. The mark copies every Gated DeltaNet layer's state (<see cref="Qwen4Config.DeltaNetStateBytes"/> each, on its
    /// stage) and is released when the pass ends.</summary>
    private StateMark? RetryMark(Qwen4DecodeState st, int rows, List<float[]>? streams)
    {
        if (!RetryOutOfMemoryPasses || HostSelection || rows < MinRetryRows || streams is not null) return null;
        try
        {
            return Mark(st);
        }
        catch (Exception e) when (e is OutOfVramException or OutOfHostMemoryException or OutOfMemoryException)
        {
            return null;
        }
    }

    /// <summary>Mask elements (new rows times visible rows) one attention call may build: 64 MiB of F32.</summary>
    public const long PassMaskElements = 16L << 20;

    /// <summary>Rows one pass may run when <paramref name="count"/> new rows follow <paramref name="start"/> carried ones: at most
    /// <paramref name="maxRows"/>, and few enough that the attention mask of the last pass (its rows times every row before it) stays within
    /// <see cref="PassMaskElements"/>. A one-pass prefill builds a mask of prompt times prompt elements, which passes the array limit near
    /// 46,000 tokens.</summary>
    internal static int PassRows(int start, int count, int maxRows)
    {
        long total = (long)start + count;
        return (int)Math.Max(1, Math.Min(maxRows, PassMaskElements / Math.Max(1, total)));
    }

    /// <summary>One pass of <see cref="Advance"/>: every row of <paramref name="ids"/> through every layer, on top of the state. The residual
    /// stream and every hand-off between the pieces are tensors on the layer's backend; the host sees the stream only at the PLE layer, at a
    /// stage boundary (a fresh tensor for the next backend), for the <paramref name="streams"/> diagnostic and for the final rows.</summary>
    private float[] AdvancePass(Qwen4DecodeState st, int[] ids, List<float[]>? streams, int imageTokenId = -1, float[]? imageRows = null,
        int[]? positions = null)
    {
        int T = ids.Length, start = st.Length;
        AdvancePasses++;
        _ropeDelta = 0;
        _selectionStepWritten.Clear();
        // A text row after an image: its positions are the row index plus the offset the image left, the same on all three axes.
        bool textAfterImage = positions is null && st.PositionDelta != 0;
        // After an image the text positions run behind the row index, so they are spelled out on all three axes.
        if (textAfterImage) positions = TextPositions(start + st.PositionDelta, T);
        bool deviceStep = T == 1 && streams is null && imageRows is null && (positions is null || textAfterImage);
        if (T == 1 && streams is null && imageRows is null)
        {
            // The step graph and the device position place the row at st.Length and rotate it at st.Length plus the image's offset.
            if (deviceStep)
            {
                long started = Stopwatch.GetTimestamp();
                PrepareDecodeStep(st);
                long prepared = Stopwatch.GetTimestamp();
                if (StepGraphEligible(st)) return AdvanceGraphed(st, ids[0], started, prepared - started);
            }
            if (textAfterImage) StepGraphStats.PositionOffsetSteps++;
            StepGraphStats.EagerSteps++;
        }
        Tensor? x = null;
        try
        {
            st.Ids.AddRange(ids);
            ReadOnlySpan<int> all = CollectionsMarshal.AsSpan(st.Ids);
            _ngramDeviceStep = deviceStep && PrepareNgramOnDevice(st);
            using (StageProfiler.Begin(_layerBackends[0], StageName, "embed"))
                x = T == 1 && imageRows is null && DeviceEmbedFor(_layerBackends[0])
                    ? EmbedOnDevice(ids[0]) : EmbedStream(ids, T, imageTokenId, imageRows);
            Tensor embedded = x;
            x = null;
            x = RunLayers(st, embedded, T, all, start, streams, positions);
            if (_ngramDeviceStep) CommitNgramStep(st);

            if (!ReferenceEquals(_layerBackends[^1], _outBackend)) x = MoveStream(x, T);
            Tensor finalRows;
            using (StageProfiler.Begin(_outBackend, StageName, "gated_read"))
                (finalRows, _) = ReadGatedResidual(_outBackend, x, T, Prefix + "hyper_connection_mixer.");
            if (positions is not null) st.PositionDelta = NextPosition(positions) - st.Length;
            using (finalRows) return FinalOutput(finalRows);
        }
        catch
        {
            // The ids advanced but only some layers' carried state did; the sequence cannot be continued.
            st.Faulted = true;
            throw;
        }
        finally
        {
            _ngramDeviceStep = false;
            x?.Dispose();
            ReleaseRopeTables();
        }
    }

    /// <summary>The decoder layers <paramref name="from"/>..<paramref name="to"/>-1 over the stream <paramref name="x"/> (<c>[T, n, d]</c>,
    /// consumed); returns the stream after the last of them. With <paramref name="pleDone"/> the first layer's PLE delta is already in
    /// <paramref name="x"/> (a captured segment starts after it).</summary>
    private Tensor RunLayers(Qwen4DecodeState st, Tensor x, int T, ReadOnlySpan<int> all, int start, List<float[]>? streams, int[]? positions, int from = 0,
        int to = -1, bool pleDone = false)
    {
        if (to < 0) to = _cfg.NumLayers;
        // Under the profiler, each stage's run of layers is one more scope (qwen4.stage0, qwen4.stage1, ...), so a split reads per stage.
        StageProfiler.Scope stageScope = default;
        try
        {
            for (int i = from; i < to; i++)
            {
                LayerHookForTest?.Invoke(i, T);
                IBackend be = _layerBackends[i];
                // Each stage owns its cache. A token's recurrent state must not switch to dynamic INT8
                // when a prefill pass crosses the GEMM row threshold and back on the next decode step.
                using F32ProjectionScope projections = F32ProjectionScope.PreserveDenseF32(be);
                bool boundary = i > from && !ReferenceEquals(be, _layerBackends[i - 1]);
                if (StageProfiler.Enabled && (i == from || boundary))
                {
                    stageScope.Dispose();
                    stageScope = StageProfiler.Begin(be, StageName, "stage" + StageIndexOf(i));
                }
                Qwen4PleLayer? ple = pleDone && i == from ? null : _ple.GetValueOrDefault(i);
                if (ple is not null && _ngramDeviceStep)
                {
                    // A one-token text step whose n-gram layers run on their device stages, against the device ring.
                    if (boundary) x = MoveStream(x, T);
                    NgramStepOnDevice(st, i, x);
                }
                // A device stage takes this path for a decode row too, so the first decode step does not pay the host path's first use.
                else if (ple is not null && (T > 1 || !be.Device.IsCpu) && EngineKnobs.Qwen4DeviceNgramRows.Value)
                {
                    // The table reads on the host, everything after them on the stage's backend; the stream stays there.
                    CatchUpNgramHost(st, i);
                    using StageProfiler.Scope pleStage = StageProfiler.Begin(be, StageName, "ple");
                    if (boundary) x = MoveStream(x, T);
                    float[] emb = _pleGiven is { } given && given.Layer == i && given.Start == start && given.Rows.Length == T * ple.EmbedDim
                        ? given.Rows : ple.Embeddings(all, start, T, be);
                    x = ple.ForwardRows(be, x, emb, T, start, st.Layers[i].PleGated!, _pleRows[i]);
                }
                else if (ple is not null)
                {
                    CatchUpNgramHost(st, i);
                    using StageProfiler.Scope pleStage = StageProfiler.Begin(be, StageName, "ple");
                    float[] host = x.AsReadOnlySpan<float>().ToArray();
                    float[] delta = ple.Forward(host, all, start, st.Layers[i].PleGated!, be, PleDeviceFor(i, be));
                    for (int e = 0; e < host.Length; e++) host[e] += delta[e];
                    x.Dispose();
                    x = HostMath.Tensor(host, T, _n, _d);
                }
                else if (boundary)
                {
                    x = MoveStream(x, T);
                }
                string p = Prefix + $"layers.{i}.";

                // Attention (or Gated DeltaNet) behind the attention gated residual.
                Tensor attnIn, sub;
                Tensor? attnInject;
                using (StageProfiler.Begin(be, StageName, "gated_read"))
                    (attnIn, attnInject) = ReadGatedResidual(be, x, T, p + "attn_hyper_connection.");
                using (StageProfiler.Begin(be, StageName, _cfg.IsLinear(i) ? "delta_net" : "attention"))
                    sub = _cfg.IsLinear(i) ? DeltaNetLayer(attnIn, T, i, st) : AttentionLayer(attnIn, T, i, st, positions);
                using (StageProfiler.Begin(be, StageName, "gated_write")) x = Mix(be, x, attnInject!, sub, T);

                // MoE behind the MLP gated residual.
                Tensor mlpIn, ffn;
                Tensor? mlpInject;
                using (StageProfiler.Begin(be, StageName, "gated_read"))
                    (mlpIn, mlpInject) = ReadGatedResidual(be, x, T, p + "mlp_hyper_connection.");
                using (StageProfiler.Begin(be, StageName, "moe")) ffn = MoeLayer(mlpIn, T, i);
                using (StageProfiler.Begin(be, StageName, "gated_write")) x = Mix(be, x, mlpInject!, ffn, T);

                streams?.Add(x.AsReadOnlySpan<float>().ToArray());
            }
            return x;
        }
        catch
        {
            x.Dispose();
            throw;
        }
        finally
        {
            stageScope.Dispose();
        }
    }

    /// <summary>The placement stage layer <paramref name="layer"/> runs on: how many times the backend changes before it.</summary>
    private int StageIndexOf(int layer)
    {
        int stage = 0;
        for (int i = 1; i <= layer; i++)
            if (!ReferenceEquals(_layerBackends[i], _layerBackends[i - 1])) stage++;
        return stage;
    }

    /// <summary>Axis-major positions of <paramref name="count"/> text rows from <paramref name="first"/>: the same index on all three axes.</summary>
    private static int[] TextPositions(int first, int count)
    {
        int[] positions = new int[3 * count];
        for (int a = 0; a < 3; a++)
            for (int t = 0; t < count; t++) positions[a * count + t] = first + t;
        return positions;
    }

    /// <summary>The axis-major positions of rows <paramref name="at"/>..<paramref name="at"/>+<paramref name="count"/>-1 of a call whose
    /// <paramref name="positions"/> cover <paramref name="rows"/> rows.</summary>
    private static int[] PositionsOf(int[] positions, int rows, int at, int count)
    {
        int[] part = new int[3 * count];
        for (int a = 0; a < 3; a++) Array.Copy(positions, a * rows + at, part, a * count, count);
        return part;
    }

    /// <summary>The feature rows the placeholders of <paramref name="chunk"/> take: those of <paramref name="imageRows"/> after the
    /// <paramref name="taken"/> rows earlier chunks took (advanced past them); null when the chunk holds no placeholder.</summary>
    private float[]? ImageRowsOf(int[] chunk, int imageTokenId, float[] imageRows, ref int taken)
    {
        int count = 0;
        foreach (int id in chunk)
        {
            if (id == imageTokenId) count++;
        }
        if (count == 0) return null;
        float[] rows = imageRows[(taken * _d)..((taken + count) * _d)];
        taken += count;
        return rows;
    }

    /// <summary>The position the next text row takes after rows rotated by <paramref name="positions"/>: one past the highest on any axis,
    /// as the reference's <c>get_rope_index</c> resumes text after an image.</summary>
    private static int NextPosition(int[] positions)
    {
        int max = -1;
        foreach (int p in positions) max = Math.Max(max, p);
        return max + 1;
    }

    /// <summary>Runs <paramref name="ids"/> on top of <paramref name="st"/> as <see cref="Advance"/> does and returns the next-token logits of
    /// the last row, <c>[vocab]</c>. A one-token step multiplies lm_head on the device rows it ends with, so only the logits are read
    /// back; the values are those of <see cref="Project"/> over the hidden row.</summary>
    internal float[] AdvanceLastLogits(Qwen4DecodeState st, int[] ids, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Length == 1)
        {
            _logitsOut = true;
            try
            {
                return Advance(st, ids, null, cancel: cancel);
            }
            finally
            {
                _logitsOut = false;
            }
        }
        float[] hidden = Advance(st, ids, null, cancel: cancel);
        return Project(hidden.AsSpan((ids.Length - 1) * _d, _d).ToArray(), 1);
    }

    /// <summary>The step's result from its final rows on the output stage: the rows read back, or with <see cref="AdvanceLastLogits"/> the
    /// logits of its one row. <paramref name="rows"/> is read, not consumed.</summary>
    private float[] FinalOutput(Tensor rows)
    {
        if (!_logitsOut) return rows.AsReadOnlySpan<float>().ToArray();
        using StageProfiler.Scope stage = StageProfiler.Begin(_outBackend, StageName, "lm_head");
        using Tensor logits = new(new TensorShape(1, _V), DType.F32);
        using F32ProjectionScope projections = F32ProjectionScope.PreserveDenseF32(_outBackend);
        _outBackend.Linear(logits, rows, _m["lm_head.weight"], null);
        return logits.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>The running one-token call returns logits (<see cref="AdvanceLastLogits"/>) instead of hidden rows.</summary>
    private bool _logitsOut;

    /// <summary><c>lm_head</c> over <paramref name="rows"/> hidden rows, <c>[rows, vocab]</c> row-major.</summary>
    public float[] Project(float[] hidden, int rows)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using StageProfiler.Scope stage = StageProfiler.Begin(_outBackend, StageName, "lm_head");
        using F32ProjectionScope projections = F32ProjectionScope.PreserveDenseF32(_outBackend);
        return Lin(_outBackend, hidden, rows, _d, _V, "lm_head.weight");
    }

    /// <summary>The <see cref="StageProfiler"/> prefix of this trunk's stages (<c>diagnostics.stageProfile</c>).</summary>
    private const string StageName = "qwen4";

    /// <summary>A projection <c>y = x Wᵀ</c> on <paramref name="backend"/>: <paramref name="x"/> is <c>[rows, inDim]</c> host F32, the result
    /// <c>[rows, outDim]</c>. The weight is the matrix <paramref name="key"/> of the checkpoint, as held (packed or F32).</summary>
    private float[] Lin(IBackend backend, ReadOnlySpan<float> x, int rows, int inDim, int outDim, string key)
    {
        Tensor weight = _m[key];
        using Tensor xT = HostMath.Tensor(x, rows, inDim);
        using Tensor yT = new(new TensorShape(rows, outDim), DType.F32);
        backend.Linear(yT, xT, weight, null);
        return yT.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary><see cref="Hidden(int[])"/> that stops at the next pass boundary when <paramref name="cancel"/> is set (the one-off state is dropped either way).</summary>
    internal float[] Hidden(int[] ids, CancellationToken cancel) => Hidden(ids, null, cancel);

    /// <summary>Row <paramref name="token"/> of <c>lm_head</c> (the output embedding) as F32 in <paramref name="destination"/>, <c>hidden</c> floats, decoded from the table as held.</summary>
    internal void OutputEmbeddingRow(int token, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (token < 0 || token >= _V) throw new ArgumentOutOfRangeException(nameof(token), $"token {token} is outside the vocabulary.");
        EmbedRow(_m["lm_head.weight"], token, destination);
    }

    private float[] Hidden(int[] ids, List<float[]>? streams, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Length == 0) throw new ArgumentException("The sequence is empty.", nameof(ids));
        using Qwen4DecodeState fresh = NewState(reserve: false);
        try
        {
            return Advance(fresh, ids, streams, cancel: cancel);
        }
        finally
        {
            // A one-token call may capture step graphs against this state; they go with it rather than wait for the next step.
            ReleaseStepGraphs(fresh);
        }
    }

    /// <summary>The residual stream <c>[T, n, d]</c> of every token on the first stage's backend: the embedding rows (<see cref="EmbedRows"/>)
    /// go up once and each is replicated into the <c>n</c> groups there.</summary>
    private Tensor EmbedStream(int[] ids, int T, int imageTokenId, float[]? imageRows)
    {
        using Tensor rows = HostMath.Tensor(EmbedRows(ids, T, imageTokenId, imageRows), T, 1, _d);
        Tensor x = new(new TensorShape(T, _n, _d), DType.F32);
        try
        {
            // Every group reads the token's one row: a stride-0 group axis.
            _layerBackends[0].CopyStrided(x, rows, new StridedCopySpec(StridedView.Of(x.Shape), new StridedView([T, _n, _d], [_d, 0, 1])));
            return x;
        }
        catch
        {
            x.Dispose();
            throw;
        }
    }

    /// <summary>The residual stream of every token on the host, <c>[T, n, d]</c>: <see cref="EmbedRows"/> replicated into each group.</summary>
    private float[] Embed(int[] ids, int T)
    {
        float[] rows = EmbedRows(ids, T);
        float[] x = new float[T * _D];
        for (int t = 0; t < T; t++)
            for (int g = 0; g < _n; g++) Array.Copy(rows, t * _d, x, t * _D + g * _d, _d);
        return x;
    }

    /// <summary>The embedding row of every token, <c>[T, d]</c>. A quantized table is decoded one row at a time by its codec (rows are whole
    /// blocks), so the table is never widened. Image rows, when given, are written over the placeholders by <see cref="VisionTokenSplice.Apply"/>
    /// (the reference's masked scatter).</summary>
    private float[] EmbedRows(int[] ids, int T, int imageTokenId = -1, float[]? imageRows = null)
    {
        Tensor table = _m[Prefix + "embed_tokens.weight"];
        foreach (int id in ids)
        {
            if (id < 0 || id >= _V) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
        }
        float[] rows = new float[T * _d];
        // Each row decodes into its own slice, so the split does not change the result.
        if (T >= EmbedParallelRows) Parallel.For(0, T, t => EmbedRow(table, ids[t], rows.AsSpan(t * _d, _d)));
        else for (int t = 0; t < T; t++) EmbedRow(table, ids[t], rows.AsSpan(t * _d, _d));
        if (imageRows is not null)
        {
            using Tensor embeds = HostMath.Tensor(rows, T, _d);
            using Tensor features = HostMath.Tensor(imageRows, imageRows.Length / _d, _d);
            VisionTokenSplice.Apply(embeds, ids, imageTokenId, [features]);
            rows = embeds.AsReadOnlySpan<float>().ToArray();
        }
        return rows;
    }

    /// <summary>Rows from which <see cref="EmbedRows"/> decodes in parallel.</summary>
    private const int EmbedParallelRows = 64;

    /// <summary>Row <paramref name="id"/> of the embedding table as F32: a copy of an F32 row, the half-precision decode of a BF16 or F16
    /// row (a mapped safetensors view keeps its stored dtype), or the codec's decode of a packed block row.</summary>
    private static unsafe void EmbedRow(Tensor table, int id, Span<float> dst)
    {
        if (table.DType == DType.F32)
        {
            table.AsReadOnlySpan<float>().Slice(id * dst.Length, dst.Length).CopyTo(dst);
            return;
        }
        if (table.DType == DType.BF16 || table.DType == DType.F16)
        {
            int count = dst.Length;
            byte* src = (byte*)table.DataPointer + (nint)id * count * 2;
            if (table.DType == DType.BF16)
            {
                for (int e = 0; e < count; e++)
                    dst[e] = BFloat16Bits.ToFloat(*(ushort*)(src + e * 2));
            }
            else
            {
                for (int e = 0; e < count; e++)
                    dst[e] = (float)BitConverter.Int16BitsToHalf(*(short*)(src + e * 2));
            }
            return;
        }
        if (!table.DType.IsQuantized || !GgufCodecRegistry.Supports(table.DType))
            throw new NotSupportedException($"The Qwen4 embedding table is {table.DType}; the trunk has no row decode for it.");
        long rowBytes = (long)dst.Length / table.DType.BlockElementCount * table.DType.BlockByteSize;
        fixed (float* p = dst) GgufCodecRegistry.Get(table.DType).DequantizeToF32((byte*)table.DataPointer + id * rowBytes, p, dst.Length);
    }

    /// <summary>The gated residual read side for every row, on the backend (<see cref="IBackend.HcGatedRead"/>): the sublayer input <c>[T, d]</c>
    /// and, except for the final mixer, the write weights <c>[T, n]</c>. <paramref name="x"/> is read, not consumed.</summary>
    private (Tensor Mixed, Tensor? Inject) ReadGatedResidual(IBackend backend, Tensor x, int T, string hc)
    {
        // A device stage of a GGUF load reads the projections packed (Q8_0), the others their F32 decode; one of the two sets exists.
        Tensor? injectWeight = _tensors.GetValueOrDefault(hc + "block_inject_weight.weight") ?? _m.GetValueOrDefault(hc + "block_inject_weight" + PackedSuffix);
        return Qwen4GatedRead.Read(backend, x, T, _n, _d, _cfg.RmsNormEps, _tensors[hc + HcFoldedNormKey],
            _tensors.GetValueOrDefault(hc + "input_mix_weight_down.weight") ?? _m[hc + "input_mix_weight_down" + PackedSuffix],
            _tensors.GetValueOrDefault(hc + "input_mix_weight_up.weight") ?? _m[hc + "input_mix_weight_up" + PackedSuffix], injectWeight);
    }

    /// <summary>The suffix of a gated residual projection the checkpoint stores packed (Q8_0) under its matrix key without <c>.weight</c>:
    /// a device stage reads it in place of the F32 decode (<see cref="IBackend.HcGatedRead"/> takes Q8_0 projections on CUDA), with the same
    /// values from a quarter of the bytes.</summary>
    internal const string PackedSuffix = ".packed";

    /// <summary>The backend tensors of one gated residual: its folded norm, and its projections as F32 unless <paramref name="backend"/> is a
    /// device that reads the packed ones the checkpoint keeps; the final mixer has no inject weight.</summary>
    private void AddGatedResidualTensors(string hc, bool withInject, IBackend backend)
    {
        _tensors[hc + HcFoldedNormKey] = Folded(_w[hc + "hc_norm.weight"], _D);
        // A stage whose backend reads the packed Q8_0 projections takes them as the file stores them; any other (the host, or a device
        // without the Q8_0 read) gets the F32 copies.
        if (backend.HcGatedReadsQ8_0 && _m.ContainsKey(hc + "input_mix_weight_down" + PackedSuffix)) return;
        _tensors[hc + "input_mix_weight_down.weight"] = HostMath.Tensor(_w[hc + "input_mix_weight_down.weight"], _r, _D);
        _tensors[hc + "input_mix_weight_up.weight"] = HostMath.Tensor(_w[hc + "input_mix_weight_up.weight"], _D, _r);
        if (withInject) _tensors[hc + "block_inject_weight.weight"] = HostMath.Tensor(_w[hc + "block_inject_weight.weight"], _n, _D);
    }

    /// <summary>The gated residual's write side, <c>out[g] = x[g] + inject[g] * sub</c>, as the backend's <see cref="IBackend.HcGatedWrite"/>.
    /// Consumes <paramref name="residual"/>, <paramref name="inject"/> and <paramref name="sub"/>; the result is a new <c>[T, n, d]</c> stream,
    /// never aliasing the residual.</summary>
    private Tensor Mix(IBackend backend, Tensor residual, Tensor inject, Tensor sub, int T)
        => Qwen4GatedRead.Write(backend, residual, inject, sub, T, _n, _d);

    /// <summary>A stream on another backend's stage: one host readback and a fresh tensor, since tensors are not handed between backends.
    /// Consumes <paramref name="x"/>.</summary>
    private Tensor MoveStream(Tensor x, int T)
    {
        using Tensor spent = x;
        return HostMath.Tensor(spent.AsReadOnlySpan<float>(), T, _n, _d);
    }
}
