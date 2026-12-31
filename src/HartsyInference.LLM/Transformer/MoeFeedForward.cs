using HartsyInference.Core.Tensors.Quant;
using HartsyInference.LLM.Transformer.Quant;
using System.Buffers;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>Mixture-of-Experts feed-forward block: a router picks the top-k experts per token, each selected expert (a SwiGLU FFN) runs only on the tokens routed to it (gather → expert GEMM → weighted scatter-add), plus an optional always-on shared expert applied to every token, replacing the dense SwiGLU on MoE layers. Covers Qwen2-MoE/Qwen3-MoE/Mixtral (softmax routing) and DeepSeek (sigmoid routing); experts run through the same quant-aware <see cref="GenericTransformer.Project"/> path as the dense FFN.</summary>
/// <remarks><b>Routing residency:</b> the router logits are read to the host to pick top-k experts and build the per-expert token groups (one D2H per MoE layer); the expert GEMMs and the gather/scatter combine stay device-resident. A fully on-device top-k + dispatch is a follow-up; correctness is unaffected.</remarks>
public sealed class MoeFeedForward(MoeConfig moe, int hiddenSize, bool lowVram)
{
    private readonly MoeConfig _moe = moe;
    private readonly int _modelHidden = hiddenSize;
    private readonly int _hidden = moe.ExpertWidth(hiddenSize);   // the width the routed experts read and write
    private readonly bool _lowVram = lowVram;

    // The routed bank this block holds: every expert by default; an expert-parallel rank holds the contiguous range it owns.
    private int _firstExpert;
    private int _localExperts = moe.NumExperts;

    private Tensor _routerW = null!;                 // [E, hidden]
    private Tensor? _routerW2;                       // second router [E, hidden] of split-feature routing
    private Tensor[] _gateW = null!, _upW = null!, _downW = null!;   // per expert
    private PackedMxfp4Expert[]? _packed;                            // MXFP4-packed routed experts (null when F32)
    private Tensor? _shGateW, _shUpW, _shDownW, _shGateScoreW;       // shared expert (optional)
    private float[]? _correctionBias;                // e_score_correction_bias [E] (selection only)
    private Tensor? _correctionBiasT;                // the same bias as a tensor for the device router
    private Tensor[]? _namedRouterW;                 // named routers' [E, hidden] matrices in MoeConfig.RouterNames order; index 0 is the gate (= _routerW)
    private float[][]? _namedRouterBias;             // each named router's [E] selection bias; index 0 is the gate's (= _correctionBias)
    private Tensor[]? _namedRouterBiasT;             // the same biases as tensors, for EnumerateDenseWeights
    /// <summary>Test hook: called after each group-limited routing call with its host router logits and the chosen experts, <c>topK</c> per row in slot order.</summary>
    internal Action<float[], int[]>? RouteTap { get; set; }
    /// <summary>Test hook: the experts each row must take, <c>topK</c> per row in slot order, overriding the router's picks (teacher forcing). Null routes normally.</summary>
    internal int[]? ForcedPicks { get; set; }
    private float[]? _routedScale;                   // learned per-expert routed scale [E]
    private Tensor? _routedScaleT;
    private Tensor? _latentDown, _latentNorm, _latentUp;            // latent entry/exit (optional)
    private Tensor? _postExpertNorm, _postExpertOnes;               // Muse Spark per-expert output norm (optional)
    private Tensor[]? _expertScaleRows;                              // Ergo per-expert output-norm scale, one [hidden] view per local expert
    private Tensor? _shNorm;                                         // learned RMSNorm on the shared expert's output (optional)

    /// <summary>Largest batch the device-resident routed stage serves: every (token, slot) pair reads its expert's rows once, which only
    /// beats the grouped per-expert path while few tokens share an expert.</summary>
    public const int IndexedMaxTokens = 16;

    /// <summary>Largest batch the fused expert stage (<see cref="MoeConfig.FusedDecode"/>) serves: decode and short draft-verify blocks.</summary>
    internal const int FusedMaxTokens = 8;

    private bool? _deviceShapeOk;                    // dtype/shape/routing eligibility, fixed once the weights are loaded
    private bool? _indexedAlignOk;                   // block alignment the indexed GEMVs need
    private MoeFusedExperts? _fusedExperts;          // the expert stage as IBackend.MoeExpertsFused reads it, built on first use
    private int[] _groupedOffsets = [];              // host copy of the dispatch offsets, reused across calls

    // Opt-in heterogeneous runtime state (CPU-only slice). Created on first use; the direct path never touches it.
    private static readonly ForcedPlacementPolicy CpuOnlyPolicy = new(static _ => ExpertPlacement.Cpu);
    private HostExpertCache? _hostCache;
    private F32ExpertWeights?[]? _hostWeights;
    private ExpertAssignment[]? _lastPlan;
    private int _lastPlanCount;
    private bool _useHostExpertRuntime;

    // Expert offload (attached by the engine when the placement planner chose it). Scratch is reused from call to call.
    private MoeExpertOffload? _offload;
    private int _offloadLayer = -1;
    private int[] _offIds = [];
    private int[] _offCounts = [];
    private bool[] _offResident = [];
    private ExpertKey[] _offKeys = [];
    private ExpertAssignment[] _offPlan = [];
    private List<ExpertKey> _offMisses = [];

    // Routed-expert prefetch scratch (BeginRoutedPrefetch), reused from call to call: the tensors to read, and each expert's [first, end)
    // range in that list.
    private readonly List<Tensor> _prefetchPending = [];
    private int[] _prefetchFirst = [];
    private int[] _prefetchEnd = [];
    private int _prefetchLast = -1;   // the last expert in loop order with something to wait for
    private IBackend? _prefetchBackend;
    private Func<Tensor, bool>? _prefetchResident;
    private int[] _offHostPlan = [];
    private int[] _offHostOffset = [];
    private readonly ExpertLease _offLease = new();

    // Fused offload scratch (ForwardFusedOffload), reused from call to call: each (token, slot) pair's expert and weight as routed, the
    // expert each pair runs on the device (-1: on the host), the experts that run on the device, the layer input on the host.
    private int[] _fusedIds = [];
    private float[] _fusedWeights = [];
    private int[] _fusedRun = [];
    private bool[] _fusedOnDevice = [];
    private int[] _fusedHostTokens = [];
    private float[] _fusedHostWeights = [];
    private float[] _fusedX = [];
    private readonly List<Tensor> _fusedStreamed = [];
    private readonly ExpertLease _offAdmitLease = new();
    private readonly List<ExpertKey> _offAdmit = [];
    private readonly List<ExpertKey> _offAdmitMissed = [];

    /// <summary>
    /// Routes this layer's experts through <paramref name="offload"/>: the experts its device cache holds run on the device as before,
    /// and the others run on the CPU, or on the device from a copy uploaded for one large batch. Registers the layer's experts with
    /// the offload's cache. A later <see cref="LoadWeights"/> detaches it, since the cache would hold the old weights.
    /// </summary>
    /// <param name="offload">The model's offload.</param>
    /// <param name="layer">This block's layer index, the bank layer its experts are keyed by.</param>
    public void AttachOffload(MoeExpertOffload offload, int layer)
    {
        // TODO(ernie5): packed MXFP4 experts are refused here, so the packed-expert offload path is not built. Finish it by letting the offload cache
        // hold and run packed experts, then drop this refusal.
        if (_packed is not null) throw new NotSupportedException("Packed MXFP4 experts run resident; they cannot be offloaded.");
        RefuseUngatedOrPerExpertNorm("Expert offload");
        ArgumentNullException.ThrowIfNull(offload);
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
        if (HostExpertMissesOnly && offload.Host is null)
            throw new NotSupportedException("Expert offload without temporary uploads needs a CPU runner.");
        // Offload may plan any expert on the host, so an activation the host runtime cannot run is refused here, not mid-forward. An offload
        // without a host runner runs every miss on the device, where every activation runs.
        if (offload.Host is not null) _ = HostExpertProgram(_moe.Activation);
        int e = _moe.NumExperts;
        offload.RegisterLayer(layer, e, ResolveExpert);
        _offIds = new int[e * Math.Max(1, _moe.NumExpertsPerTok)];
        _offCounts = new int[e];
        _offResident = new bool[e];
        _offKeys = new ExpertKey[e];
        _offPlan = new ExpertAssignment[e];
        _offMisses = new List<ExpertKey>(e);
        _offHostPlan = new int[e];
        _offHostOffset = new int[e];
        _offloadLayer = layer;
        _offload = offload;
    }

    /// <summary>Where this block's routed experts run: the offload attached to it, or null when every expert runs on the device.</summary>
    public MoeExpertOffload? Offload => _offload;

    /// <summary>An offloaded block may only upload weights within its cache. No temporary expert copies, even on a large batch.</summary>
    internal bool HostExpertMissesOnly { get; set; }

    /// <summary>True when the router carries a trained expert selection bias.</summary>
    public bool HasSelectionBias => _correctionBias is not null;

    /// <summary>Routed experts in this block.</summary>
    public int NumExperts => _moe.NumExperts;

    /// <summary>Inner width of one routed expert.</summary>
    public int IntermediateSize => _moe.MoeIntermediateSize;

    /// <summary>
    /// Opt-in (default off): routes the routed experts through the heterogeneous runtime. The scheduler plans every expert on
    /// the CPU, <see cref="HostExpertCache"/> holds the layer's F32 weights without copying them, and
    /// <see cref="HeterogeneousExpertExecutor"/> runs the F32 reference. The combine is the same weighted scatter-add as the
    /// direct path. Requires F32 expert weights and an activation the host runtime runs; enabling it otherwise throws.
    /// </summary>
    public bool UseHostExpertRuntime
    {
        get => _useHostExpertRuntime;
        set
        {
            // TODO(ernie5): the host expert runtime refuses packed MXFP4 experts; that packed-expert path is not built. Finish it by giving
            // HostExpertCache and HeterogeneousExpertExecutor a packed-weight route, then drop this refusal.
            if (value && _packed is not null) throw new NotSupportedException("The host expert runtime needs F32 experts; packed MXFP4 experts run resident.");
            if (value && !_moe.GatedRoutedExperts) throw new NotSupportedException("The host expert runtime runs gated experts; ungated experts run on the resident path.");
            if (value) _ = HostExpertProgram(_moe.Activation);
            _useHostExpertRuntime = value;
        }
    }

    /// <summary>Expert parallelism: this block holds only experts <c>[firstExpert, firstExpert + count)</c> of its routed bank. The router,
    /// latent projections and shared expert stay whole. Call before <see cref="LoadWeights"/>; the expert entries it reads and
    /// <see cref="LoadPackedExperts"/> then cover that range only. Blocks holding a range run through <see cref="ApplyLocalExperts"/>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The range does not lie inside the routed bank.</exception>
    public void ShardExperts(int firstExpert, int count)
    {
        int e = _moe.NumExperts;
        ArgumentOutOfRangeException.ThrowIfNegative(firstExpert);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        if (firstExpert + count > e) throw new ArgumentOutOfRangeException(nameof(count), count, $"Experts [{firstExpert}, {firstExpert + count}) lie outside the {e} routed experts.");
        _firstExpert = firstExpert;
        _localExperts = count;
    }

    /// <summary>Whether this block holds only part of its routed bank (see <see cref="ShardExperts"/>).</summary>
    internal bool IsExpertShard => _localExperts != _moe.NumExperts;

    /// <summary>Width of the routed expert stream: the latent width when the block has latent projections, else the model width.</summary>
    internal int ExpertStreamWidth => _hidden;

    /// <summary>Whether the block routes its experts through latent entry and exit projections.</summary>
    internal bool HasLatent => _latentDown is not null;

    /// <summary>Global id of the first expert this block holds.</summary>
    internal int FirstExpert => _firstExpert;

    /// <summary>Experts this block holds.</summary>
    internal int LocalExperts => _localExperts;

    /// <summary>A selected expert projection, borrowed from a stable mapped bank or owned for this call.</summary>
    internal readonly record struct StreamedProjection(Tensor Weight, float Scale = 1f, bool Borrowed = false,
        Action<Tensor, Tensor, Tensor>? Project = null) : IDisposable
    {
        public void Dispose()
        {
            if (!Borrowed) Weight.Dispose();
        }
    }

    private (Func<IBackend, int, StreamedProjection> GateUp, Func<IBackend, int, StreamedProjection> Down)? _readExpert;

    /// <summary>Load the router and dense projections, then read owned F32 matrices only for selected experts on the host path.</summary>
    internal void LoadStreamedExperts(IReadOnlyDictionary<string, Tensor> weights, string prefix, Func<int, Tensor> gateUp, Func<int, Tensor> down)
        => LoadStreamedExperts(weights, prefix, (_, index) => new StreamedProjection(gateUp(index)), (_, index) => new StreamedProjection(down(index)));

    /// <summary>Read selected matrices as borrowed views when the backend consumes their packed type, or as owned F32 copies.</summary>
    internal void LoadStreamedExperts(IReadOnlyDictionary<string, Tensor> weights, string prefix,
        Func<IBackend, int, StreamedProjection> gateUp, Func<IBackend, int, StreamedProjection> down)
    {
        LoadWeights(weights, prefix);
        if (!_moe.GatedRoutedExperts || IsExpertShard || _upW.Length != 0 || UseHostExpertRuntime)
            throw new InvalidOperationException("Streamed experts require a complete gated bank without resident projections or a host cache.");
        _readExpert = (gateUp, down);
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix) =>
        LoadWeights(w, prefix, owned: null);

    /// <summary>The enclosing loader owns new F32 routing and norm tensors, including on a later shape failure.
    /// F32 inputs and the expert projections remain borrowed.</summary>
    internal void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, List<Tensor>? owned)
    {
        MoeTopologyFactory.RejectGroupLimitedLogitAdd(_moe);
        // The opt-in runtime caches the layer's weights on first use; a reload must not keep serving the old copies.
        _readExpert = null;
        _hostCache?.Dispose();
        _hostCache = null;
        _hostWeights = null;
        _offload = null;
        _offloadLayer = -1;
        _deviceShapeOk = null;
        _indexedAlignOk = null;
        _fusedExperts = null;
        ValidateRoutingOptions();
        string block = $"{prefix}.mlp";
        // Routers and router vectors may be BF16 or F16 in the checkpoint; they widen to F32 here (exactly), so the router GEMM and the
        // device router see the same F32 values an F32 checkpoint holds.
        _routerW = RouterF32(w[$"{block}.gate.weight"], $"{block}.gate.weight", owned);
        RequireShape(_routerW, $"{block}.gate.weight", _moe.NumExperts, _modelHidden);
        _routerW2 = _moe.SplitFeatureRouting ? RouterF32(w[$"{block}.gate.weight_1"], $"{block}.gate.weight_1", owned) : null;
        if (_routerW2 is not null) RequireShape(_routerW2, $"{block}.gate.weight_1", _moe.NumExperts, _modelHidden);
        // DeepSeek-V3 / Kimi-K2 router correction bias (added to the selection scores only). Optional: V2-Lite and
        // every softmax-routed MoE lack it. Read once to a host array (it is a tiny [E] vector used per token).
        _correctionBias = null;
        _correctionBiasT = null;
        // With named routers the gate bias is loaded (once) by LoadNamedRouters, below.
        if (_moe.RouterNames is null && w.TryGetValue($"{block}.gate.e_score_correction_bias", out Tensor? cb))
        {
            string key = $"{block}.gate.e_score_correction_bias";
            Tensor cbF32 = RouterF32(cb, key, owned);
            _correctionBias = HostVector(cbF32, _moe.NumExperts, key);
            _correctionBiasT = cbF32;
        }
        else if (_moe.Scoring is MoeScoring.SigmoidLogitAdd or MoeScoring.SoftmaxLogitAdd)
        {
            throw new InvalidDataException($"{_moe.Scoring} routing requires an e_score_correction_bias tensor.");
        }
        LoadNamedRouters(w, block, owned);
        Tensor? routedScaleT = _moe.LearnedRoutedScale ? RouterF32(w[$"{block}.gate.routed_scaling_factor_param"], $"{block}.gate.routed_scaling_factor_param", owned) : null;
        _routedScale = routedScaleT is null ? null : HostVector(routedScaleT, _moe.NumExperts, $"{block}.gate.routed_scaling_factor_param");
        _routedScaleT = routedScaleT;
        LoadLatentAndExpertNorm(w, block, owned);
        int e = _localExperts;
        _packed = null;
        if (w.ContainsKey($"{block}.experts.{_firstExpert}.up_proj.weight"))
        {
            _gateW = _moe.GatedRoutedExperts ? new Tensor[e] : [];
            _upW = new Tensor[e];
            _downW = new Tensor[e];
            for (int i = 0; i < e; i++)
            {
                string ep = $"{block}.experts.{_firstExpert + i}";
                if (_moe.GatedRoutedExperts)
                {
                    _gateW[i] = w[$"{ep}.gate_proj.weight"];
                    RequireShape(_gateW[i], $"{ep}.gate_proj.weight", _moe.MoeIntermediateSize, _hidden);
                }
                _upW[i] = w[$"{ep}.up_proj.weight"];
                _downW[i] = w[$"{ep}.down_proj.weight"];
                RequireShape(_upW[i], $"{ep}.up_proj.weight", _moe.MoeIntermediateSize, _hidden);
                RequireShape(_downW[i], $"{ep}.down_proj.weight", _hidden, _moe.MoeIntermediateSize);
            }
        }
        else
        {
            // Packed experts arrive through LoadPackedExperts; until then the layer has no F32 projections.
            _gateW = [];
            _upW = [];
            _downW = [];
        }
        _shGateW = _shUpW = _shDownW = _shGateScoreW = _shNorm = null;
        if (_moe.SharedExpertIntermediateSize > 0)
        {
            string sp = $"{block}.shared_expert";
            _shGateW = _moe.GatedSharedExpert ? w[$"{sp}.gate_proj.weight"] : null;
            _shUpW = w[$"{sp}.up_proj.weight"];
            _shDownW = w[$"{sp}.down_proj.weight"];
            if (_moe.SharedExpertOutputNorm)
            {
                _shNorm = Widen(w[$"{sp}.norm.weight"], owned);
                if (_shNorm.ElementCount != _modelHidden)
                    throw new InvalidDataException($"{sp}.norm.weight must hold {_modelHidden} values, got {_shNorm.Shape}.");
            }
            // The shared-expert sigmoid gate ([1, hidden]) is optional (Qwen2-MoE has it; some variants don't).
            w.TryGetValue($"{block}.shared_expert_gate.weight", out Tensor? sg);
            _shGateScoreW = sg is null ? null : RouterF32(sg, $"{block}.shared_expert_gate.weight", owned);
            // The shared expert reads and writes the model width, not the expert width (a latent block's routed width is the latent).
            if (_shGateW is not null) RequireShape(_shGateW, $"{sp}.gate_proj.weight", _moe.SharedExpertIntermediateSize, _modelHidden);
            RequireShape(_shUpW, $"{sp}.up_proj.weight", _moe.SharedExpertIntermediateSize, _modelHidden);
            RequireShape(_shDownW, $"{sp}.down_proj.weight", _modelHidden, _moe.SharedExpertIntermediateSize);
        }
    }

    /// <summary>Installs MXFP4-packed routed experts after <see cref="LoadWeights"/>, one per expert in order. Packed experts run
    /// through <see cref="PackedMxfp4Linear"/> on the resident path; the indexed, grouped, offload and host-runtime paths need F32
    /// experts and refuse them.</summary>
    public void LoadPackedExperts(IReadOnlyList<PackedMxfp4Expert> experts)
    {
        ArgumentNullException.ThrowIfNull(experts);
        int e = _localExperts;
        if (experts.Count != e) throw new InvalidDataException($"Expected {e} packed experts, got {experts.Count}.");
        if (_offload is not null || _useHostExpertRuntime)
            throw new NotSupportedException("Packed MXFP4 experts run on the resident path; detach the offload or the host expert runtime first.");
        for (int i = 0; i < e; i++)
        {
            if (_moe.GatedRoutedExperts)
                RequireMxfp4Projection(experts[i].Gate ?? throw new InvalidDataException($"Expert {i} has no gate projection, but the block's experts are gated."),
                    _moe.MoeIntermediateSize, _hidden, $"expert {i} gate");
            else if (experts[i].Gate is not null)
                throw new InvalidDataException($"Expert {i} has a gate projection, but the block's experts are ungated.");
            RequireMxfp4Projection(experts[i].Up, _moe.MoeIntermediateSize, _hidden, $"expert {i} up");
            RequireMxfp4Projection(experts[i].Down, _hidden, _moe.MoeIntermediateSize, $"expert {i} down");
        }
        _packed = [.. experts];
        _gateW = [];
        _upW = [];
        _downW = [];
    }

    private static Tensor Widen(Tensor source, List<Tensor>? owned)
    {
        Tensor result = GenericTransformer.EnsureF32(source);
        if (!ReferenceEquals(result, source)) owned?.Add(result);
        return result;
    }

    /// <summary>Routing projections run in single precision even on a backend with packed expert kernels.</summary>
    internal static bool IsGgufRouter(string name) =>
        name.EndsWith(".ffn_gate_inp.weight", StringComparison.Ordinal)
        || name.EndsWith(".ffn_gate_inp_shexp.weight", StringComparison.Ordinal);

    /// <summary>A router or router-vector weight as F32, through the same <see cref="GenericTransformer.EnsureF32"/> the rest of the engine uses:
    /// F32 passes through, F16 and BF16 cast, and quantized GGUF formats (Q8_0, the K-quants) dequantize at load. A dtype that cannot convert
    /// to F32 is refused by name, with the tensor key and its dtype.</summary>
    internal static Tensor RouterF32(Tensor t, string key, List<Tensor>? owned = null)
    {
        try
        {
            return Widen(t, owned);
        }
        catch (HartsyInferenceException ex)
        {
            throw new InvalidDataException($"{key} must convert to F32; got {t.DType}.", ex);
        }
    }

    /// <summary>Refuses a projection whose shape is not the one this block reads, naming the tensor, its shape and the expected shape.</summary>
    private static void RequireShape(Tensor t, string key, long rows, long cols)
    {
        if (t.Shape.Rank == 2 && t.Shape[0] == rows && t.Shape[1] == cols) return;
        throw new InvalidDataException($"{key} has shape {t.Shape}; expected [{rows}, {cols}].");
    }

    private static void RequireMxfp4Projection(PackedMxfp4Projection p, int rows, int cols, string name)
    {
        if (p.Recipe.Encoding != QuantEncoding.Mxfp4E8M0)
            throw new InvalidDataException($"{name} must be MXFP4, got {p.Recipe.Encoding}.");
        if (p.Recipe.LogicalRows != rows || p.Recipe.LogicalCols != cols)
            throw new InvalidDataException($"{name} must be {rows}x{cols}, got {p.Recipe.LogicalRows}x{p.Recipe.LogicalCols}.");
        if (p.Recipe.Scale is null)
            throw new InvalidDataException($"{name} has no scale tensor; a packed projection is its bytes and its scales.");
    }

    /// <summary>Refuses option combinations the host router cannot reproduce.</summary>
    private void ValidateRoutingOptions()
    {
        bool ernieRouting = _moe.SplitFeatureRouting || _moe.LearnedRoutedScale;
        if (ernieRouting && _moe.ExpertGroupCount > 0)
            throw new NotSupportedException("Split-feature routing and a learned routed scale are not supported with group-limited routing.");
        if (_moe.SplitFeatureRouting && _moe.Scoring != MoeScoring.Sigmoid)
            throw new NotSupportedException($"Split-feature routing sums sigmoid scores; {_moe.Scoring} scoring is not supported with it.");
        if (_moe.RouterNames is not null)
        {
            if (_moe.RouterNames.Count < 2 || _moe.RouterNames[0] != "gate")
                throw new NotSupportedException("Named routers are 'gate' followed by at least one more router (BailingMoeV2: gate, image_gate).");
            if (_moe.Scoring != MoeScoring.Sigmoid || _moe.ExpertGroupCount <= 0)
                throw new NotSupportedException("Named routers select per row with sigmoid scores under group-limited routing; other scoring and ungrouped routing are not built.");
            if (ernieRouting || _moe.LatentSize > 0)
                throw new NotSupportedException("Named routers do not combine with split-feature, learned-scale or latent routing.");
        }
    }

    /// <summary>Loads each named router's matrix and selection bias (<see cref="MoeConfig.RouterNames"/>); the gate's become the single-router fields the
    /// rest of the block reads. Null names load nothing.</summary>
    private void LoadNamedRouters(IReadOnlyDictionary<string, Tensor> w, string block, List<Tensor>? owned)
    {
        _namedRouterW = null;
        _namedRouterBias = null;
        _namedRouterBiasT = null;
        if (_moe.RouterNames is not { } names) return;
        _namedRouterW = new Tensor[names.Count];
        _namedRouterBias = new float[names.Count][];
        _namedRouterBiasT = new Tensor[names.Count];
        for (int r = 0; r < names.Count; r++)
        {
            string wKey = $"{block}.{names[r]}.weight", bKey = $"{block}.{names[r]}.e_score_correction_bias";
            if (!w.TryGetValue(wKey, out Tensor? rw) || !w.TryGetValue(bKey, out Tensor? rb))
                throw new InvalidDataException($"Named router '{names[r]}' needs {wKey} and {bKey}.");
            _namedRouterW[r] = r == 0 ? _routerW : RouterF32(rw, wKey, owned);
            RequireShape(_namedRouterW[r], wKey, _moe.NumExperts, _modelHidden);
            Tensor biasT = RouterF32(rb, bKey, owned);
            _namedRouterBiasT[r] = biasT;
            _namedRouterBias[r] = HostVector(biasT, _moe.NumExperts, bKey);
        }
        _correctionBias = _namedRouterBias[0];
        _correctionBiasT = _namedRouterBiasT[0];
    }

    /// <summary>Fills <paramref name="logits"/> (<c>[n, E]</c>) with each row's logits from the named router its <paramref name="rowRouter"/> index
    /// names; null sends every row to the gate. A router no row names is not projected. Each row's logits come from its own router alone.</summary>
    private unsafe void NamedRouterLogits(IBackend backend, Tensor x, int n, int[]? rowRouter, float[] logits)
    {
        int e = _moe.NumExperts;
        int routers = _namedRouterW!.Length;
        if (rowRouter is not null)
        {
            if (rowRouter.Length != n) throw new ArgumentException($"rowRouter must name one router per row: {n} rows, {rowRouter.Length} indices.", nameof(rowRouter));
            foreach (int r in rowRouter)
                if ((uint)r >= (uint)routers) throw new ArgumentOutOfRangeException(nameof(rowRouter), r, $"A router index must lie in [0, {routers}).");
        }
        float[] projected = new float[(long)n * e];
        for (int r = 0; r < routers; r++)
        {
            bool used = false;
            for (int t = 0; t < n && !used; t++) used = rowRouter is null ? r == 0 : rowRouter[t] == r;
            if (!used) continue;
            using Tensor scores = new(new TensorShape(1, n, e), DType.F32);
            GenericTransformer.Project(backend, scores, x, _namedRouterW[r], null, lowVram: false);
            fixed (float* dst = projected)
                Buffer.MemoryCopy((float*)scores.DataPointer, dst, projected.Length * 4L, projected.Length * 4L);   // D2H sync on CUDA
            for (int t = 0; t < n; t++)
            {
                if ((rowRouter is null ? 0 : rowRouter[t]) != r) continue;
                Array.Copy(projected, (long)t * e, logits, (long)t * e, e);
            }
        }
    }

    /// <summary>Loads the optional latent entry/exit projections and the per-expert output norm the config asks for.</summary>
    private void LoadLatentAndExpertNorm(IReadOnlyDictionary<string, Tensor> w, string block, List<Tensor>? owned)
    {
        _latentDown = _latentNorm = _latentUp = _postExpertNorm = _postExpertOnes = null;
        _expertScaleRows = null;
        if (_moe.LatentSize > 0)
        {
            // The latent norm weight keeps its Muse Spark name wherever MoeConfig.LatentNorm places it.
            _latentDown = w[$"{block}.pre_expert_proj.weight"];
            _latentNorm = _moe.LatentNorm == MoeLatentNorm.None ? null : Widen(w[$"{block}.pre_expert_norm.weight"], owned);
            _latentUp = w[$"{block}.post_expert_proj.weight"];
            RequireShape(_latentDown, $"{block}.pre_expert_proj.weight", _hidden, _modelHidden);
            RequireShape(_latentUp, $"{block}.post_expert_proj.weight", _modelHidden, _hidden);
        }
        if (_moe.ExpertOutputNorm == ExpertOutputNorm.ScaleThenRms)
        {
            _postExpertNorm = Widen(w[$"{block}.post_expert_norm.weight"], owned);
        }
        else if (_moe.ExpertOutputNorm == ExpertOutputNorm.RmsThenExpertScale)
        {
            // One [hidden] row per expert; each local expert keeps a zero-copy view of its own row.
            Tensor scales = Widen(w[$"{block}.post_expert_norm.weight"], owned);
            RequireShape(scales, $"{block}.post_expert_norm.weight", _moe.NumExperts, _hidden);
            _postExpertNorm = scales;
            _expertScaleRows = new Tensor[_localExperts];
            for (int i = 0; i < _localExperts; i++) _expertScaleRows[i] = scales.SliceRows(_firstExpert + i, 1).Reshape(new TensorShape(_hidden));
        }
        if (_postExpertNorm is not null)
        {
            _postExpertOnes = GenericTransformer.Ones(_hidden);
            owned?.Add(_postExpertOnes);
        }
    }

    /// <summary>Every weight of the block, the per-token ones (<see cref="EnumerateDenseWeights"/>) first, so a preload that runs out of
    /// room drops routed experts rather than the router.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => EnumerateDenseWeights().Concat(EnumerateExpertWeights());

    /// <summary>The routed experts' tensors in expert order: three projections per expert, and for packed experts each projection's scale tensor beside its bytes.</summary>
    public IEnumerable<Tensor> EnumerateExpertWeights()
    {
        if (_packed is null)
        {
            for (int i = 0; i < _upW.Length; i++)
            {
                if (_gateW.Length > 0) yield return _gateW[i];
                yield return _upW[i];
                yield return _downW[i];
            }
        }
        else
        {
            // A packed projection is its bytes and its scales: a preload that listed only the bytes would leave every scale to upload on each call.
            foreach (PackedMxfp4Expert x in _packed)
            {
                if (x.Gate is { } gate) { yield return gate.Packed; yield return gate.Recipe.Scale!; }
                yield return x.Up.Packed;
                yield return x.Up.Recipe.Scale!;
                yield return x.Down.Packed;
                yield return x.Down.Recipe.Scale!;
            }
        }
    }

    /// <summary>Every weight but the routed experts: the routers, the shared expert, and the latent projections and norms. These run
    /// for every token, so a caller that keeps only part of the block on the device keeps these.</summary>
    public IEnumerable<Tensor> EnumerateDenseWeights()
    {
        yield return _routerW;
        if (_routerW2 is not null) yield return _routerW2;
        if (_shUpW is not null)
        {
            if (_shGateW is not null) yield return _shGateW;
            yield return _shUpW;
            yield return _shDownW!;
        }
        if (_shNorm is not null) yield return _shNorm;
        if (_shGateScoreW is not null) yield return _shGateScoreW;
        if (_correctionBiasT is not null) yield return _correctionBiasT;
        // The gate's matrix and bias are yielded above; the other named routers' pairs follow.
        if (_namedRouterW is not null)
        {
            for (int r = 1; r < _namedRouterW.Length; r++)
            {
                yield return _namedRouterW[r];
                yield return _namedRouterBiasT![r];
            }
        }
        if (_routedScaleT is not null) yield return _routedScaleT;
        if (_latentDown is not null) yield return _latentDown;
        if (_latentNorm is not null) yield return _latentNorm;
        if (_latentUp is not null) yield return _latentUp;
        // The per-expert scale is read through its row views only, so the [E, hidden] matrix is not listed beside them (a preload would hold it twice).
        if (_postExpertNorm is not null)
        {
            if (_expertScaleRows is null) yield return _postExpertNorm;
            yield return _postExpertOnes!;
        }
        if (_expertScaleRows is not null) foreach (Tensor row in _expertScaleRows) yield return row;
    }

    /// <summary>The routed experts' projections as three groups, every expert's gate, then up, then down, each in expert
    /// order. The members are the tensors <see cref="EnumerateWeights"/> yields, grouped so a backend can place each
    /// projection's experts in one device allocation (<see cref="IBackend.PreloadWeightGroups"/>).</summary>
    public IEnumerable<IReadOnlyList<Tensor>> EnumerateExpertGroups()
    {
        if (_packed is not null)
        {
            // Packed experts: per projection, one group of every expert's packed bytes and one of their scales, in expert order, so each stack
            // (4 GiB for Ergo's up projections) lands in one allocation and the scales are resident beside the bytes.
            if (_moe.GatedRoutedExperts)
            {
                yield return [.. _packed.Select(static x => x.Gate!.Value.Packed)];
                yield return [.. _packed.Select(static x => x.Gate!.Value.Recipe.Scale!)];
            }
            yield return [.. _packed.Select(static x => x.Up.Packed)];
            yield return [.. _packed.Select(static x => x.Up.Recipe.Scale!)];
            yield return [.. _packed.Select(static x => x.Down.Packed)];
            yield return [.. _packed.Select(static x => x.Down.Recipe.Scale!)];
            yield break;
        }
        if (_moe.GatedRoutedExperts) yield return _gateW;
        yield return _upW;
        yield return _downW;
    }

    /// <summary>Router logits (<c>x @ router_weight</c>) as their own <c>[1, N, E]</c> tensor, for callers that need to compute them from a DIFFERENT input than the expert FFN's (Gemma-4: the router reads a separately normalized view of the attention output) before passing them to <see cref="Forward"/>.</summary>
    /// <remarks>Under <see cref="MoeConfig.SplitFeatureRouting"/> the tensor already holds the routing scores
    /// <c>sigmoid(x @ gate) + sigmoid(x @ gate_1)</c>, which is what <see cref="Forward"/> then expects.</remarks>
    public Tensor ComputeRouterLogits(IBackend backend, Tensor x, int n)
    {
        if (_namedRouterW is not null)
            throw new NotSupportedException("Named routers pick one router per row inside Forward; ComputeRouterLogits holds a single router's logits.");
        TensorShape shape = new(1, n, _moe.NumExperts);
        Tensor logits = new(shape, DType.F32);
        GenericTransformer.Project(backend, logits, x, _routerW, null, lowVram: false);
        if (_routerW2 is null) return logits;
        Tensor scores = new(shape, DType.F32);
        try
        {
            GenericTransformer.Project(backend, scores, x, _routerW2, null, lowVram: false);
            using Tensor s1 = new(shape, DType.F32);
            backend.Sigmoid(s1, logits);
            backend.Sigmoid(logits, scores);
            backend.Add(scores, s1, logits);
        }
        catch
        {
            scores.Dispose();
            throw;
        }
        finally
        {
            logits.Dispose();
        }
        return scores;
    }

    /// <summary>MoE FFN: <paramref name="x"/> <c>[1, N, hidden]</c> → <c>[1, N, hidden]</c>; <paramref name="routerLogits"/> overrides the internal <c>x @ router_weight</c> projection when provided (Gemma-4: the router reads a differently-normalized view of the attention output, computed by the caller) — same <c>[1, N, E]</c> shape either way, not disposed by this call. Under
    /// <see cref="MoeConfig.SplitFeatureRouting"/> it must hold the summed sigmoid scores <see cref="ComputeRouterLogits"/> returns, not raw
    /// logits.</summary>
    /// <remarks>With <see cref="MoeConfig.LatentSize"/> set the router and the shared expert read the full-width <paramref name="x"/>. The
    /// experts read <c>fc1(x)</c>, normalized first under <see cref="MoeLatentNorm.BeforeExperts"/> (Muse Spark); their weighted sum is
    /// normalized under <see cref="MoeLatentNorm.AfterCombine"/> (ERNIE-5.5) and leaves through <c>fc2</c>; the shared expert's output is
    /// added after <c>fc2</c>.</remarks>
    /// <param name="rowRouter">Named routers only (<see cref="MoeConfig.RouterNames"/>): one router index per row of <paramref name="x"/>, each row routed
    /// by its own router's logits, bias and groups. Null sends every row to the gate. Refused when the block has no named routers.</param>
    public Tensor Forward(IBackend backend, Tensor x, int n, Tensor? routerLogits = null, int[]? rowRouter = null)
    {
        RequireWholeBank();
        if (rowRouter is not null && _namedRouterW is null)
            throw new ArgumentException("rowRouter needs a block with MoeConfig.RouterNames.", nameof(rowRouter));
        if (_latentDown is null) return ForwardRouted(backend, x, n, routerLogits, rowRouter);
        Tensor? ownLogits;
        using (StageProfiler.Begin(backend, "moe", "router"))
            ownLogits = routerLogits is null ? ComputeRouterLogits(backend, x, n) : null;
        Tensor? expertSum = null;
        try
        {
            using (Tensor latent = new(new TensorShape(1, n, _hidden), DType.F32))
            {
                using (StageProfiler.Begin(backend, "moe", "latent.down"))
                    GenericTransformer.Project(backend, latent, x, _latentDown, null, _lowVram);
                using StageProfiler.Scope routedScope = StageProfiler.Begin(backend, "moe", "routed");
                if (_moe.LatentNorm == MoeLatentNorm.BeforeExperts)
                {
                    using Tensor latentNormed = LatentRmsNorm(backend, latent);
                    expertSum = ForwardRouted(backend, latentNormed, n, routerLogits ?? ownLogits, null);
                }
                else
                {
                    expertSum = ForwardRouted(backend, latent, n, routerLogits ?? ownLogits, null);
                }
            }
            if (_moe.LatentNorm == MoeLatentNorm.AfterCombine)
            {
                using StageProfiler.Scope _ = StageProfiler.Begin(backend, "moe", "latent.norm");
                Tensor normed = LatentRmsNorm(backend, expertSum);
                expertSum.Dispose();
                expertSum = normed;
            }
            Tensor output = new(new TensorShape(1, n, _modelHidden), DType.F32);
            using (StageProfiler.Begin(backend, "moe", "latent.up"))
                GenericTransformer.Project(backend, output, expertSum, _latentUp!, null, _lowVram);
            if (HasSharedExpert)
            {
                using StageProfiler.Scope _ = StageProfiler.Begin(backend, "moe", "shared");
                AddSharedExpert(backend, output, x, n);
            }
            return output;
        }
        finally
        {
            expertSum?.Dispose();
            ownLogits?.Dispose();
        }
    }

    private Tensor LatentRmsNorm(IBackend backend, Tensor input)
    {
        Tensor normed = new(input.Shape, DType.F32);
        backend.RmsNorm(normed, input, _latentNorm!, _moe.LatentNormEps);
        return normed;
    }

    /// <summary>True when the routed stage folds the shared expert into its own combine. A latent block's routed stage runs at the expert
    /// width, so its shared expert joins in <see cref="Forward"/> instead, on the full-width input.</summary>
    private bool FoldsSharedExpert => HasSharedExpert && _latentDown is null;

    /// <summary>Whether the block has a shared expert; its up projection is the one every shared expert carries, gated or not.</summary>
    private bool HasSharedExpert => _shUpW is not null;

    /// <summary>Adds the shared expert of <paramref name="x"/>, scaled by its optional per-token sigmoid gate, into
    /// <paramref name="output"/>.</summary>
    private void AddSharedExpert(IBackend backend, Tensor output, Tensor x, int n)
    {
        Tensor shared = SharedExpertOutput(backend, x, n);
        int[] identity = new int[n];
        for (int i = 0; i < n; i++) identity[i] = i;
        float[] gateVals;
        if (_shGateScoreW is not null)
        {
            // sigmoid(x @ shared_expert_gate) scales the shared expert per token. The gate is a per-token
            // scalar already going to the host (as a scatter scale), so apply the sigmoid there — no need
            // for a device Sigmoid op.
            Tensor g = new(new TensorShape(1, n, 1), DType.F32);
            GenericTransformer.Project(backend, g, x, _shGateScoreW, null, lowVram: false);
            gateVals = HostCopy(g, n);
            g.Dispose();
            for (int i = 0; i < n; i++) gateVals[i] = 1f / (1f + MathF.Exp(-gateVals[i]));
        }
        else
        {
            gateVals = new float[n];
            Array.Fill(gateVals, 1f);
        }
        // Identity scatter folds the per-token gate in and accumulates in one device op.
        backend.ScatterAddRows(output, shared, identity, gateVals);
        shared.Dispose();
    }

    /// <summary>The shared expert over <paramref name="n"/> tokens of <paramref name="x"/>, through its output RMSNorm when the block has one, before any per-token gate.</summary>
    private Tensor SharedExpertOutput(IBackend backend, Tensor x, int n)
    {
        Tensor shared = _shGateW is null
            ? UngatedFfn(backend, x, n, _shUpW!, _shDownW!, _moe.SharedExpertIntermediateSize, _modelHidden)
            : SwiGlu(backend, x, n, _shGateW, _shUpW!, _shDownW!, _moe.SharedExpertIntermediateSize, _modelHidden, shared: true);
        if (_shNorm is null) return shared;
        Tensor normed = new(shared.Shape, DType.F32);
        try
        {
            backend.RmsNorm(normed, shared, _shNorm, _moe.SharedExpertOutputNormEps);
        }
        catch
        {
            normed.Dispose();
            throw;
        }
        finally
        {
            shared.Dispose();
        }
        return normed;
    }

    /// <summary>The routed stage at the expert width: <paramref name="x"/> <c>[1, N, expert width]</c> in, the weighted expert sum (plus any shared expert) out.</summary>
    private unsafe Tensor ForwardRouted(IBackend backend, Tensor x, int n, Tensor? routerLogits, int[]? rowRouter)
    {
        int e = _moe.NumExperts;
        int topK = _moe.NumExpertsPerTok;
        // Named routers route on the host (DeviceRoutedShapeOk is false for them): the device router has no per-row bias or group mask.
        if (_namedRouterW is not null && routerLogits is not null)
            throw new NotSupportedException("Named routers compute their own logits per row; the caller's router logits do not apply.");

        if (_offload is not null && CanRunFusedOffload(backend, n)) return ForwardFusedOffload(backend, x, n, routerLogits);
        if (_offload is not null)
        {
            if (CanRunGroupedOffload(backend, n, out long declinedMissing, out DeviceMemoryUsage reading))
                return ForwardGroupedOffload(backend, x, n, routerLogits);
            if (declinedMissing > 0) RecordGroupedOffloadDecline(backend, n, declinedMissing, reading);
        }
        if (n <= IndexedMaxTokens && CanRunIndexed(backend)) return ForwardIndexed(backend, x, n, routerLogits);
        if (n > IndexedMaxTokens && CanRunGrouped(backend)) return ForwardGrouped(backend, x, n, routerLogits);

        // 1. Router logits, read to host for top-k selection.
        float[] logits = new float[(long)n * e];
        bool single = n == 1 && _readExpert is not null && _moe.Activation == ActivationKind.Situ
            && _moe.ExpertGroupCount == 0 && !FoldsSharedExpert && _offload is null && !UseHostExpertRuntime;
        List<int>[] expertTokens = single ? [] : new List<int>[e];
        List<float>[] expertWeights = single ? [] : new List<float>[e];
        // On a latent block the caller passes the logits, so this scope nests inside the caller's moe.routed scope.
        using (StageProfiler.Begin(backend, "moe", "router"))
        {
            if (_namedRouterW is not null)
            {
                NamedRouterLogits(backend, x, n, rowRouter, logits);
            }
            else
            {
                Tensor? ownRouterLogits = routerLogits is null ? ComputeRouterLogits(backend, x, n) : null;
                Tensor routerLogitsT = routerLogits ?? ownRouterLogits!;
                fixed (float* dst = logits)
                {
                    float* src = (float*)routerLogitsT.DataPointer;   // D2H sync on CUDA
                    Buffer.MemoryCopy(src, dst, logits.Length * 4L, logits.Length * 4L);
                }
                ownRouterLogits?.Dispose();
            }

            // 2. Per-token top-k routing → per-expert token groups + weights.
            if (!single)
            {
                for (int i = 0; i < e; i++) { expertTokens[i] = []; expertWeights[i] = []; }
                if (_moe.ExpertGroupCount > 0)
                    RouteGroupLimited(logits, n, e, topK, expertTokens, expertWeights, rowRouter);
                else
                    Route(logits, n, e, topK, expertTokens, expertWeights);
            }
        }
        if (single) return StreamedDecode(backend, x, logits, topK);

        // 3. Output accumulator, seeded with the shared expert (if any).
        Tensor output = new(new TensorShape(1, n, _hidden), DType.F32);
        backend.Fill(output, 0f);
        if (FoldsSharedExpert)
        {
            using (StageProfiler.Begin(backend, "moe", "shared"))
                AddSharedExpert(backend, output, x, n);
        }

        // 4. Routed experts: gather → expert SwiGLU → weighted scatter-add.
        if (_offload is not null || UseHostExpertRuntime)
        {
            bool routed = false;
            try
            {
                if (_offload is not null) RunRoutedWithOffload(backend, x, n, output, expertTokens, expertWeights);
                else RunRoutedThroughRuntime(backend, x, n, output, expertTokens, expertWeights);
                routed = true;
                return output;
            }
            finally
            {
                if (!routed) output.Dispose();
            }
        }
        MappedTensorPrefetch.Batch prefetch = BeginRoutedPrefetch(backend, expertTokens);
        try
        {
            for (int ex = 0; ex < e; ex++)
            {
                int ne = expertTokens[ex].Count;
                if (ne == 0) continue;
                int[] idx = [.. expertTokens[ex]];
                float[] wts = [.. expertWeights[ex]];

                // The readers work through the experts in this loop's order, so expert ex is usually read by the time the one before it
                // has run, and the rest keep reading while it does.
                if (_prefetchFirst[ex] < _prefetchEnd[ex])
                {
                    using (StageProfiler.Begin(backend, "moe", "prefetch.wait"))
                        for (int p = _prefetchFirst[ex]; p < _prefetchEnd[ex]; p++) prefetch.WaitFor(p);
                    // Nothing later waits on the batch, so end it now rather than holding the process-wide prefetch gate through the
                    // remaining experts' compute.
                    if (ex == _prefetchLast) prefetch.Dispose();
                }

                using Tensor gathered = new(new TensorShape(1, ne, _hidden), DType.F32);
                backend.GatherRows(gathered, x, idx);
                using Tensor expOut = RoutedExpert(backend, gathered, ne, ex);
                backend.ScatterAddRows(output, expOut, idx, wts);
            }
        }
        catch
        {
            output.Dispose();
            throw;
        }
        finally
        {
            prefetch.Dispose();
            _prefetchPending.Clear();
        }
        return output;
    }

    /// <summary>A single token uses every chosen expert's whole output. Avoid per-expert row lists and index uploads.</summary>
    private Tensor StreamedDecode(IBackend backend, Tensor x, float[] logits, int topK)
    {
        int[] ids = new int[topK];
        float[] weights = new float[topK];
        RouteRow(logits, 0, logits.Length, topK, new float[logits.Length], new float[logits.Length], ids, weights);
        Array.Sort(ids, weights); // Keep the batched path's ascending expert accumulation order.
        Tensor result = new(new TensorShape(1, 1, _hidden), DType.F32);
        try
        {
            using Tensor scratch = new(result.Shape, DType.F32);
            for (int i = 0; i < topK; i++)
            {
                using Tensor row = RoutedExpert(backend, x, 1, ids[i]);
                bool toResult = (topK - i) % 2 == 1;
                Tensor destination = toResult ? result : scratch;
                if (i == 0) backend.Scale(destination, row, weights[i]);
                else backend.AffineMix(destination, toResult ? scratch : result, row, 1f, weights[i]);
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    /// <summary>Starts reading the selected routed experts that are not on the device into the page cache with parallel readers
    /// (<see cref="MappedTensorPrefetch"/>), so the per-expert loop's uploads copy from memory instead of waiting on storage one expert at a
    /// time. An empty batch when <c>numerics.moeExpertPrefetchThreads</c> is 0 or nothing needs reading. Fills
    /// <see cref="_prefetchFirst"/> and <see cref="_prefetchEnd"/> for every selected expert.</summary>
    private MappedTensorPrefetch.Batch BeginRoutedPrefetch(IBackend backend, List<int>[] expertTokens)
    {
        int threads = HartsyInference.Core.Configuration.EngineKnobs.MoeExpertPrefetchThreads.Value;
        if (_prefetchFirst.Length != expertTokens.Length)
        {
            _prefetchFirst = new int[expertTokens.Length];
            _prefetchEnd = new int[expertTokens.Length];
        }
        if (threads == 0 || _readExpert is not null)
        {
            Array.Clear(_prefetchFirst);
            Array.Clear(_prefetchEnd);
            return default;
        }
        // The delegate, the list and the range arrays are kept from call to call, so the prefetch adds no allocation to a forward.
        if (!ReferenceEquals(_prefetchBackend, backend))
        {
            _prefetchBackend = backend;
            _prefetchResident = backend.IsWeightResident;
        }
        RoutedPrefetchSet(expertTokens, _prefetchResident!, _prefetchPending, _prefetchFirst, _prefetchEnd);
        _prefetchLast = -1;
        for (int ex = expertTokens.Length - 1; ex >= 0 && _prefetchLast < 0; ex--)
            if (_prefetchFirst[ex] < _prefetchEnd[ex]) _prefetchLast = ex;
        return _prefetchPending.Count == 0 ? default : MappedTensorPrefetch.Begin(_prefetchPending, threads);
    }

    /// <summary>Fills <paramref name="pending"/> (cleared first) with the gate, up and down weights of every expert with at least one token
    /// that <paramref name="resident"/> does not report on the device, in expert order, and sets <paramref name="first"/> and
    /// <paramref name="end"/> to each expert's range in it (empty for an expert with no tokens or nothing to read). Packed experts read
    /// through their own recipe, so none are listed for them.</summary>
    internal void RoutedPrefetchSet(List<int>[] expertTokens, Func<Tensor, bool> resident, List<Tensor> pending, int[] first, int[] end)
    {
        pending.Clear();
        for (int ex = 0; ex < expertTokens.Length; ex++)
        {
            first[ex] = pending.Count;
            if (_packed is null && expertTokens[ex].Count > 0)
            {
                int local = ex - _firstExpert;
                if (_gateW.Length > 0 && !resident(_gateW[local])) pending.Add(_gateW[local]);
                if (!resident(_upW[local])) pending.Add(_upW[local]);
                if (!resident(_downW[local])) pending.Add(_downW[local]);
            }
            end[ex] = pending.Count;
        }
    }

    /// <summary>One routed expert over <paramref name="rows"/> gathered tokens, including the per-expert output norm when configured.</summary>
    private Tensor RoutedExpert(IBackend backend, Tensor x, int rows, int expert)
    {
        // The bank arrays hold this block's range; a whole block's range starts at expert 0, so the offset is zero there.
        int local = expert - _firstExpert;
        if (_readExpert is { } read)
        {
            int intermediate = _moe.MoeIntermediateSize;
            using StreamedProjection fused = read.GateUp(backend, expert);
            using StreamedProjection down = read.Down(backend, expert);
            RequireShape(fused.Weight, "gate_up_proj", 2 * intermediate, _hidden);
            RequireShape(down.Weight, "down_proj", _hidden, intermediate);
            if (_moe.Activation == ActivationKind.Situ)
            {
                // One [gate | up] GEMM keeps the bank's cache identity and feeds the backend GLU without a concat.
                using Tensor packed = ProjectScaledExpert(backend, x, rows, fused);
                using Tensor comb = new(new TensorShape(1, rows, intermediate), DType.F32);
                backend.Glu(comb, packed, GatedFfn.GluFor(_moe.Activation, _moe.ActivationSituBeta, _moe.ActivationSituLinearBeta));
                return NormExpertRows(backend, ProjectScaledExpert(backend, comb, rows, down), expert);
            }
            if (fused.Scale != 1f || down.Scale != 1f)
                throw new NotSupportedException("Scaled streamed banks require SiTU.");
            using Tensor gate = fused.Weight.SliceRows(0, intermediate);
            using Tensor up = fused.Weight.SliceRows(intermediate, intermediate);
            return NormExpertRows(backend, SwiGlu(backend, x, rows, gate, up, down.Weight, intermediate, _hidden), expert);
        }
        Tensor raw = _packed is not null
            ? PackedSwiGlu(backend, x, rows, _packed[local])
            : _moe.GatedRoutedExperts
                ? SwiGlu(backend, x, rows, _gateW[local], _upW[local], _downW[local], _moe.MoeIntermediateSize, _hidden)
                : UngatedFfn(backend, x, rows, _upW[local], _downW[local], _moe.MoeIntermediateSize, _hidden);
        return NormExpertRows(backend, raw, expert);
    }

    private Tensor ProjectScaledExpert(IBackend backend, Tensor input, int rows, StreamedProjection matrix)
    {
        Tensor result = new(new TensorShape(1, rows, matrix.Weight.Shape[0]), DType.F32);
        try
        {
            // Fused quantized GEMV kernels have no alpha. Scale each projection explicitly, before the nonlinearity.
            using Tensor? raw = matrix.Scale == 1f ? null : new Tensor(result.Shape, DType.F32);
            if (matrix.Project is { } project) project(raw ?? result, input, matrix.Weight);
            else ProjectGatedExpert(backend, raw ?? result, input, matrix.Weight, shared: false);
            if (raw is not null) backend.Scale(result, raw, matrix.Scale);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    /// <summary>Ungated FFN over <paramref name="rows"/> tokens to <paramref name="width"/> outputs: <c>down(act(up(x)))</c> under <see cref="MoeConfig.Activation"/>
    /// (Ergo: ReLU²). An activation with no elementwise form throws.</summary>
    private Tensor UngatedFfn(IBackend backend, Tensor x, int rows, Tensor upW, Tensor downW, int inter, int width)
    {
        TensorShape ff = new(1, rows, inter);
        Tensor up = new(ff, DType.F32);
        Tensor act = new(ff, DType.F32);
        Tensor outp = new(new TensorShape(1, rows, width), DType.F32);
        try
        {
            GenericTransformer.Project(backend, up, x, upW, null, _lowVram);
            GatedFfn.Activate(backend, _moe.Activation, act, up);
            GenericTransformer.Project(backend, outp, act, downW, null, _lowVram);
            return outp;
        }
        catch
        {
            outp.Dispose();
            throw;
        }
        finally
        {
            up.Dispose();
            act.Dispose();
        }
    }

    /// <summary>The ungated packed FFN: the packed up projection, the elementwise activation, the packed down projection.</summary>
    private Tensor PackedUngated(IBackend backend, Tensor x, int rows, PackedMxfp4Expert w)
    {
        TensorShape ff = new(1, rows, _moe.MoeIntermediateSize);
        Tensor up = new(ff, DType.F32);
        Tensor act = new(ff, DType.F32);
        Tensor outp = new(new TensorShape(1, rows, _hidden), DType.F32);
        try
        {
            backend.Mxfp4LinearF32(up, x, w.Up.Packed, w.Up.Recipe);
            GatedFfn.Activate(backend, _moe.Activation, act, up);
            backend.Mxfp4LinearF32(outp, act, w.Down.Packed, w.Down.Recipe);
            return outp;
        }
        catch
        {
            outp.Dispose();
            throw;
        }
        finally
        {
            up.Dispose();
            act.Dispose();
        }
    }

    // A packed expert: gate and up through the packed linear, the activation as SwiGlu applies it, then the packed down projection.
    private Tensor PackedSwiGlu(IBackend backend, Tensor x, int rows, PackedMxfp4Expert w)
    {
        if (!_moe.GatedRoutedExperts) return PackedUngated(backend, x, rows, w);
        PackedMxfp4Projection wGate = w.Gate ?? throw new InvalidDataException("A gated block's packed expert has no gate projection.");
        int mi = _moe.MoeIntermediateSize;
        Tensor gate = new(new TensorShape(1, rows, mi), DType.F32);
        Tensor up = new(new TensorShape(1, rows, mi), DType.F32);
        backend.Mxfp4LinearF32(gate, x, wGate.Packed, wGate.Recipe);
        backend.Mxfp4LinearF32(up, x, w.Up.Packed, w.Up.Recipe);
        Tensor act = GatedFfn.SwiGlu(backend, _moe.Activation, gate, up, _moe.SwigluLimit, _moe.SwigluAlpha,
            _moe.ActivationSituBeta, _moe.ActivationSituLinearBeta);
        Tensor output = new(new TensorShape(1, rows, _hidden), DType.F32);
        try
        {
            backend.Mxfp4LinearF32(output, act, w.Down.Packed, w.Down.Recipe);
        }
        catch
        {
            output.Dispose();
            throw;
        }
        finally
        {
            act.Dispose();
        }
        return output;
    }

    /// <summary>The per-expert output norm for rows that come from several experts at once (the device-routed and offload paths), which have no
    /// single expert to name; <see cref="ExpertOutputNorm.RmsThenExpertScale"/> needs one and is refused on those paths before it can reach here.</summary>
    private Tensor NormExpertRows(IBackend backend, Tensor rows) => NormExpertRows(backend, rows, expert: -1);

    /// <summary>The routed-row norm of <see cref="MoeConfig.ExpertOutputNorm"/>, for <paramref name="rows"/> produced by global expert <paramref name="expert"/>.
    /// <see cref="ExpertOutputNorm.ScaleThenRms"/> (Muse Spark) scales each row by <c>post_expert_norm</c>, then RMS-normalizes it;
    /// <see cref="ExpertOutputNorm.RmsThenExpertScale"/> (Ergo) RMS-normalizes it, then scales it by that expert's row of <c>post_expert_norm</c>.
    /// Consumes <paramref name="rows"/> and returns the normalized rows; returns <paramref name="rows"/> itself when the block has no such norm.</summary>
    private Tensor NormExpertRows(IBackend backend, Tensor rows, int expert)
    {
        switch (_moe.ExpertOutputNorm)
        {
            case ExpertOutputNorm.None:
                return rows;
            case ExpertOutputNorm.ScaleThenRms:
            {
                Tensor scaled = new(rows.Shape, DType.F32);
                backend.AffineBroadcastLastDim(scaled, rows, _postExpertNorm!, null);
                rows.Dispose();
                Tensor normed = new(scaled.Shape, DType.F32);
                backend.RmsNorm(normed, scaled, _postExpertOnes!, _moe.PostExpertNormEps);
                scaled.Dispose();
                return normed;
            }
            default:
            {
                int local = expert - _firstExpert;
                if (_expertScaleRows is null || (uint)local >= (uint)_expertScaleRows.Length)
                    throw new InvalidOperationException($"The per-expert output norm needs the expert that produced the rows; got expert {expert}.");
                Tensor normed = new(rows.Shape, DType.F32);
                backend.RmsNorm(normed, rows, _postExpertOnes!, _moe.PostExpertNormEps);
                rows.Dispose();
                Tensor scaled = new(normed.Shape, DType.F32);
                backend.AffineBroadcastLastDim(scaled, normed, _expertScaleRows[local], null);
                normed.Dispose();
                return scaled;
            }
        }
    }

    /// <summary>Refuses the paths that run routed experts as one batch of rows from many experts (<paramref name="path"/>) when the block's experts are
    /// ungated or normalize per expert: those paths run the gated kernels and have no expert to name for the norm.</summary>
    private void RefuseUngatedOrPerExpertNorm(string path)
    {
        if (!_moe.GatedRoutedExperts)
            throw new NotSupportedException($"{path} runs gated experts; this block's experts are ungated and run on the resident path.");
        if (_moe.ExpertOutputNorm == ExpertOutputNorm.RmsThenExpertScale)
            throw new NotSupportedException($"{path} normalizes the rows of all its experts at once; this block's per-expert output norm needs each row's expert.");
    }

    /// <summary>Routed experts under expert offload. The plan pins the experts the device cache holds; each runs on the device exactly as
    /// the direct path runs it, its projections finding the cache's copies. A miss serving a large batch runs the same way from a copy
    /// uploaded for this call. The remaining misses run on the CPU: their rows are gathered on the device and read back in one copy
    /// BEFORE any device expert is queued, since a host read waits for the queue; the device experts are then queued and the CPU
    /// experts computed while they run. Each CPU expert's output is combined with its own weighted scatter-add, as on the direct path:
    /// the combine kernel requires distinct rows within one call. With <see cref="HostExpertMissesOnly"/> a large batch instead
    /// runs the missed experts in bounded chunks after the resident ones, without uploading any missing weights.</summary>
    private unsafe void RunRoutedWithOffload(IBackend backend, Tensor x, int n, Tensor output, List<int>[] expertTokens,
        List<float>[] expertWeights)
    {
        MoeExpertOffload offload = _offload!;
        int e = _moe.NumExperts;
        int h = _hidden;
        bool bounded = HostExpertMissesOnly && n >= Math.Min(offload.StreamRowThreshold, MoeExpertOffload.DefaultStreamRowThreshold);
        int pairs = 0;
        for (int ex = 0; ex < e; ex++) pairs += expertTokens[ex].Count;
        if (_offIds.Length < pairs) _offIds = new int[Math.Max(pairs, _offIds.Length * 2)];
        int fill = 0;
        for (int ex = 0; ex < e; ex++)
            for (int j = 0; j < expertTokens[ex].Count; j++) _offIds[fill++] = ex;

        // The moe.plan, moe.host_gather, moe.device_experts and moe.host_experts scopes are disjoint, so their times add.
        int distinct;
        using (StageProfiler.Begin(backend, "moe", "plan"))
            distinct = ExpertScheduler.Plan(offload.Cache, _offIds.AsSpan(0, pairs), _offloadLayer, 0, e, offload.Policy, _offCounts,
                _offResident, _offKeys, _offPlan, _offMisses, _offLease);
        bool admitBeforeRun = offload.Host is null;
        float[]? hostIn = null, hostOut = null;
        int[]? hostIndex = null;
        try
        {
            // With no host runner every miss is uploaded anyway, so the ones admission takes are uploaded into the cache before they run
            // and run from that copy: one read each, not a per-call copy now and a second read for admission after the layer. The second
            // lease pins them (waiting for their uploads) so nothing evicts them before they run; one that did not upload stays a per-call
            // miss. Pinning notes one more access for each, which the eviction scores count.
            if (admitBeforeRun)
            {
                using (StageProfiler.Begin(backend, "moe", "plan"))
                {
                    if (offload.AdmitNow(_offMisses, _offAdmit) > 0)
                    {
                        _offAdmitMissed.Clear();
                        offload.Cache.AcquireResident(CollectionsMarshal.AsSpan(_offAdmit), _offAdmitMissed, _offAdmitLease);
                    }
                }
            }

            // Host experts: those planned on the CPU that serve too few rows to be worth an upload.
            int hostExperts = 0, hostRows = 0;
            for (int i = 0; i < distinct; i++)
            {
                if (!bounded && _offPlan[i].Placement == ExpertPlacement.Cpu && !offload.Streams(_offPlan[i].Rows))
                {
                    hostExperts++;
                    hostRows += _offPlan[i].Rows;
                }
            }

            // 1. Gather every host row on the device and read it back once, before the device experts are queued.
            if (hostExperts > 0)
            {
                using StageProfiler.Scope hostGatherScope = StageProfiler.Begin(backend, "moe", "host_gather");
                hostIndex = ArrayPool<int>.Shared.Rent(hostRows);
                int at = 0;
                for (int i = 0; i < distinct; i++)
                {
                    if (_offPlan[i].Placement != ExpertPlacement.Cpu || offload.Streams(_offPlan[i].Rows)) continue;
                    foreach (int token in expertTokens[_offPlan[i].Key.Expert]) hostIndex[at++] = token;
                }
                using Tensor gathered = new(new TensorShape(1, hostRows, h), DType.F32);
                backend.GatherRows(gathered, x, hostIndex.AsSpan(0, hostRows));
                hostIn = ArrayPool<float>.Shared.Rent(hostRows * h);
                hostOut = ArrayPool<float>.Shared.Rent(hostRows * h);
                gathered.AsReadOnlySpan<float>().CopyTo(hostIn);   // D2H sync, with nothing else queued yet
            }

            // 2. Device experts: resident ones, and misses large enough to stream.
            // The scope's closing sync waits for queued work, so host experts stop overlapping the device while profiling.
            using (StageProfiler.Begin(backend, "moe", "device_experts"))
            {
                for (int i = 0; i < distinct; i++)
                {
                    ExpertAssignment assignment = _offPlan[i];
                    bool streamed = !bounded && assignment.Placement == ExpertPlacement.Cpu && offload.Streams(assignment.Rows);
                    if (assignment.Placement != ExpertPlacement.Gpu && !streamed) continue;
                    int ex = assignment.Key.Expert;
                    ReadOnlySpan<int> idx = CollectionsMarshal.AsSpan(expertTokens[ex]);
                    Tensor gatheredRows = new(new TensorShape(1, idx.Length, h), DType.F32);
                    backend.GatherRows(gatheredRows, x, idx);
                    long callStart = streamed ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                    Tensor expOut = RoutedExpert(backend, gatheredRows, idx.Length, ex);
                    if (streamed)
                    {
                        offload.AddStreamedWait(System.Diagnostics.Stopwatch.GetTimestamp() - callStart);
                        offload.RecordStreamedExpert(assignment.Key);
                    }
                    gatheredRows.Dispose();
                    backend.ScatterAddRows(output, expOut, idx, CollectionsMarshal.AsSpan(expertWeights[ex]));
                    expOut.Dispose();
                    offload.Record(assignment.Placement, streamed, assignment.Rows);
                }
            }

            // 3. Host experts, computed while the device runs, then combined one expert at a time.
            if (bounded)
            {
                RunBoundedHostMisses(backend, x, output, expertTokens, expertWeights, offload, distinct);
            }
            else if (hostExperts > 0)
            {
                using StageProfiler.Scope hostExpertsScope = StageProfiler.Begin(backend, "moe", "host_experts");
                ExpertProgram program = HostExpertProgram(_moe.Activation);
                int[] hostPlan = _offHostPlan;
                int[] hostOffset = _offHostOffset;
                int k = 0, rowAt = 0;
                for (int i = 0; i < distinct; i++)
                {
                    if (_offPlan[i].Placement != ExpertPlacement.Cpu || offload.Streams(_offPlan[i].Rows)) continue;
                    hostPlan[k] = i;
                    hostOffset[k] = rowAt;
                    rowAt += _offPlan[i].Rows;
                    k++;
                }
                float[] inBuf = hostIn!, outBuf = hostOut!;
                ExpertAssignment[] plan = _offPlan;
                IExpertHostRunner runner = offload.Host!;
                // One expert at a time: the runner spreads each expert's rows across every core, which a layer's three or four
                // single-row experts at decode could not fill on their own.
                for (int j = 0; j < hostExperts; j++)
                {
                    ExpertAssignment a = plan[hostPlan[j]];
                    int start = hostOffset[j] * h, length = a.Rows * h;
                    runner.Run(program, a.Key, inBuf.AsSpan(start, length), a.Rows, outBuf.AsSpan(start, length));
                }
                // One host tensor carries every CPU expert's output; each expert's rows are a view of it, combined on their own.
                Tensor rawOut = new(new TensorShape(hostRows, h), DType.F32);
                outBuf.AsSpan(0, hostRows * h).CopyTo(rawOut.AsSpan<float>());
                using Tensor allOut = NormExpertRows(backend, rawOut);
                for (int j = 0; j < hostExperts; j++)
                {
                    ExpertAssignment a = plan[hostPlan[j]];
                    int ex = a.Key.Expert;
                    using Tensor expOut = allOut.SliceRows(hostOffset[j], a.Rows);
                    backend.ScatterAddRows(output, expOut, CollectionsMarshal.AsSpan(expertTokens[ex]), CollectionsMarshal.AsSpan(expertWeights[ex]));
                    offload.Record(ExpertPlacement.Cpu, streamed: false, a.Rows);
                }
            }
        }
        finally
        {
            _offLease.Dispose();
            _offAdmitLease.Dispose();
            if (hostIndex is not null) ArrayPool<int>.Shared.Return(hostIndex);
            if (hostIn is not null) ArrayPool<float>.Shared.Return(hostIn);
            if (hostOut is not null) ArrayPool<float>.Shared.Return(hostOut);
        }
        if (!admitBeforeRun)
        {
            using (StageProfiler.Begin(backend, "moe", "plan"))
                offload.AfterLayer(_offMisses);
        }
    }

    /// <summary>Keep the ordinary combine order (resident experts, then misses in plan order) without a device copy of missed weights
    /// or an input and output table for all routed pairs. A token appears at most once per expert, so a range of its rows scatters
    /// independently. The host runner reads the same packed projections and the same F32 rows as for a short prompt.</summary>
    private void RunBoundedHostMisses(IBackend backend, Tensor x, Tensor output, List<int>[] expertTokens,
        List<float>[] expertWeights, MoeExpertOffload offload, int distinct)
    {
        using StageProfiler.Scope scope = StageProfiler.Begin(backend, "moe", "host_experts");
        ExpertProgram program = HostExpertProgram(_moe.Activation);
        IExpertHostRunner runner = offload.Host!;
        ReadOnlySpan<ExpertAssignment> plan = _offPlan.AsSpan(0, distinct);
        Span<HostChunk> chunks = stackalloc HostChunk[MoeExpertOffload.DefaultStreamRowThreshold];
        Span<int> indices = stackalloc int[MoeExpertOffload.DefaultStreamRowThreshold];
        int next = 0, first = 0;
        while (next < plan.Length)
        {
            int count = NextHostBatch(plan, chunks, ref next, ref first);
            if (count == 0) break;
            int rows = 0;
            foreach (HostChunk chunk in chunks[..count])
            {
                int ex = plan[chunk.Assignment].Key.Expert;
                CollectionsMarshal.AsSpan(expertTokens[ex]).Slice(chunk.First, chunk.Rows).CopyTo(indices[rows..]);
                rows += chunk.Rows;
            }

            // One device readback can repeat a token across experts. Scatter-add needs distinct destinations per call.
            using Tensor input = new(new TensorShape(1, rows, _hidden), DType.F32);
            backend.GatherRows(input, x, indices[..rows]);
            ReadOnlySpan<float> gathered = input.AsReadOnlySpan<float>();
            int at = 0;
            foreach (HostChunk chunk in chunks[..count])
            {
                ExpertAssignment assignment = plan[chunk.Assignment];
                ReadOnlySpan<float> weights = CollectionsMarshal.AsSpan(expertWeights[assignment.Key.Expert]);
                using Tensor raw = new(new TensorShape(chunk.Rows, _hidden), DType.F32);
                runner.Run(program, assignment.Key, gathered.Slice(at * _hidden, chunk.Rows * _hidden), chunk.Rows, raw.AsSpan<float>());
                using Tensor result = NormExpertRows(backend, raw);
                backend.ScatterAddRows(output, result, indices.Slice(at, chunk.Rows), weights.Slice(chunk.First, chunk.Rows));
                if (chunk.First + chunk.Rows == assignment.Rows)
                    offload.Record(ExpertPlacement.Cpu, streamed: false, assignment.Rows);
                at += chunk.Rows;
            }
        }
    }

    /// <summary>Packs whole CPU runner calls into one bounded gather without changing their row counts or plan order.</summary>
    internal static int NextHostBatch(ReadOnlySpan<ExpertAssignment> plan, Span<HostChunk> chunks, ref int next, ref int first)
    {
        const int limit = MoeExpertOffload.DefaultStreamRowThreshold;
        int count = 0, remaining = limit;
        while (next < plan.Length && remaining > 0 && count < chunks.Length)
        {
            ExpertAssignment assignment = plan[next];
            if (assignment.Placement != ExpertPlacement.Cpu)
            {
                next++;
                continue;
            }
            int rows = Math.Min(limit, assignment.Rows - first);
            if (rows > remaining) break;
            chunks[count++] = new HostChunk(next, first, rows);
            remaining -= rows;
            first += rows;
            if (first == assignment.Rows)
            {
                next++;
                first = 0;
            }
        }
        return count;
    }

    /// <summary>True when the routed stage can run entirely on <paramref name="backend"/>: the experts' quant type has an indexed GEMV, the routing is
    /// one the device router reproduces, and no host runtime or offload owns the experts.</summary>
    internal bool CanRunIndexed(IBackend backend)
    {
        if (!DeviceRoutingEligible()) return false;
        _indexedAlignOk ??= IndexedAlignmentOk();
        return _indexedAlignOk.Value && backend.SupportsMoeExpertIndexed(_gateW[0].DType) && backend.SupportsMoeExpertIndexed(_downW[0].DType)
            && backend.MoeExpertsResident(_gateW, _upW, _downW);
    }

    /// <summary>True when a large batch can take the device-routed grouped path: routing the device router reproduces, one quantized type per
    /// projection, and a backend that runs the grouped expert GEMMs for those types.</summary>
    internal bool CanRunGrouped(IBackend backend) =>
        DeviceRoutingEligible() && backend.SupportsMoeExpertsGrouped(_gateW[0].DType) && backend.SupportsMoeExpertsGrouped(_downW[0].DType)
        && backend.MoeExpertsResident(_gateW, _upW, _downW);

    /// <summary>What both device-routed paths need whatever the backend: the knob, experts owned by this layer (no host runtime or offload), and a
    /// routing/dtype/shape combination the device router and expert kernels reproduce.</summary>
    private bool DeviceRoutingEligible()
    {
        if (!HartsyInference.Core.Configuration.EngineKnobs.MoeIndexed.Value) return false;
        // TODO(ernie5): packed experts and offload are refused from the device-routed paths, so the packed-expert offload path is not built. Finish it
        // by adding packed and offloaded experts to the indexed and grouped kernels, then drop those terms.
        if (UseHostExpertRuntime || _offload is not null || _packed is not null) return false;
        _deviceShapeOk ??= DeviceRoutedShapeOk();
        return _deviceShapeOk.Value;
    }

    private bool DeviceRoutedShapeOk()
    {
        // Group-limited, logit-biased, split-feature and learned-scale routing keep the host router: MoeRouteArgs carries none of them.
        // The device expert kernels take only the SiLU or tanh-GELU gate, so every other activation runs the generic path.
        if (_moe.ExpertGroupCount > 0 || _moe.Scoring is MoeScoring.SigmoidLogitAdd or MoeScoring.SoftmaxLogitAdd) return false;
        if (_moe.SplitFeatureRouting || _moe.LearnedRoutedScale) return false;
        // The expert kernels are gated and the combine kernels fold the shared expert in as it is: ungated experts, a shared-expert norm and a per-expert
        // norm keep the generic path. This returns false rather than throwing because graph-decode readiness asks.
        if (!_moe.GatedRoutedExperts || !_moe.GatedSharedExpert || _moe.SharedExpertOutputNorm || _moe.ExpertOutputNorm == ExpertOutputNorm.RmsThenExpertScale) return false;
        if (_moe.Activation is not (ActivationKind.Silu or ActivationKind.GeluTanh)) return false;
        if (_moe.NumExperts > MoeRouteArgs.MaxExperts || _moe.NumExpertsPerTok > _moe.NumExperts) return false;
        if (_gateW.Length != _moe.NumExperts || _upW.Length != _moe.NumExperts || _downW.Length != _moe.NumExperts) return false;
        DType gateType = _gateW[0].DType, downType = _downW[0].DType;
        if (!gateType.IsQuantized || !downType.IsQuantized || _upW[0].DType != gateType) return false;
        for (int i = 1; i < _gateW.Length; i++)
        {
            if (_gateW[i].DType != gateType || _upW[i].DType != gateType || _downW[i].DType != downType) return false;
        }
        return _gateW[0].Shape[0] == _moe.MoeIntermediateSize && _gateW[0].Shape[1] == _hidden
            && _downW[0].Shape[0] == _hidden && _downW[0].Shape[1] == _moe.MoeIntermediateSize;
    }

    /// <summary>The indexed GEMVs read whole quant blocks along the input length, so the hidden and intermediate sizes must be block multiples.</summary>
    private bool IndexedAlignmentOk() =>
        _hidden % _gateW[0].DType.BlockElementCount == 0 && _moe.MoeIntermediateSize % _downW[0].DType.BlockElementCount == 0;

    /// <summary>The routed stage of a large batch with the routing on the device: <see cref="IBackend.MoeRoute"/>, <see cref="IBackend.MoeBuildDispatch"/>
    /// into expert-major order, one read of the E + 1 offsets, the per-expert GEMMs over contiguous row ranges
    /// (<see cref="IBackend.MoeExpertsGrouped"/>), and one combine that folds in the shared expert.</summary>
    private Tensor ForwardGrouped(IBackend backend, Tensor x, int n, Tensor? routerLogits)
    {
        (Tensor perm, Tensor pairSlot, Tensor topkWeight) = GroupedDispatch(backend, x, n, routerLogits);
        Tensor expertOut = new(new TensorShape(1, _groupedOffsets[_moe.NumExperts], _hidden), DType.F32);
        using (StageProfiler.Begin(backend, "moe", "grouped.experts"))
            backend.MoeExpertsGrouped(expertOut, x, perm, _groupedOffsets, _gateW, _upW, _downW, gelu: DeviceGateIsGelu);
        perm.Dispose();
        return GroupedCombine(backend, x, n, expertOut, pairSlot, topkWeight);
    }

    /// <summary>The device router and the expert-major dispatch of a large batch: the permutation, each pair's row in it and the pairs' weights,
    /// with <see cref="_groupedOffsets"/> holding the E + 1 offsets (the layer's one device-to-host read).</summary>
    private (Tensor Perm, Tensor PairSlot, Tensor TopkWeight) GroupedDispatch(IBackend backend, Tensor x, int n, Tensor? routerLogits)
    {
        int e = _moe.NumExperts;
        int k = _moe.NumExpertsPerTok;
        Tensor topkIdx = new(new TensorShape(n, k), DType.I32);
        Tensor topkWeight = new(new TensorShape(n, k), DType.F32);
        using (StageProfiler.Begin(backend, "moe", "grouped.route")) RouteOnDevice(backend, x, n, routerLogits, topkIdx, topkWeight);

        Tensor counts = new(new TensorShape(e), DType.I32);
        Tensor offsets = new(new TensorShape(e + 1), DType.I32);
        Tensor perm = new(new TensorShape(n * k), DType.I32);
        Tensor pairSlot = new(new TensorShape(n * k), DType.I32);
        using (StageProfiler.Begin(backend, "moe", "grouped.dispatch"))
        {
            backend.MoeBuildDispatch(counts, offsets, perm, pairSlot, topkIdx, e);
            topkIdx.Dispose();
            counts.Dispose();
            if (_groupedOffsets.Length != e + 1) _groupedOffsets = new int[e + 1];
            offsets.AsReadOnlySpan<int>().CopyTo(_groupedOffsets);   // the layer's one device-to-host read
            offsets.Dispose();
        }
        return (perm, pairSlot, topkWeight);
    }

    /// <summary>The routed rows of a large batch combined: the expert-row norm, the shared expert and one weighted combine. Consumes
    /// <paramref name="expertOut"/>, <paramref name="pairSlot"/> and <paramref name="topkWeight"/>.</summary>
    private Tensor GroupedCombine(IBackend backend, Tensor x, int n, Tensor expertOut, Tensor pairSlot, Tensor topkWeight)
    {
        int k = _moe.NumExpertsPerTok;
        expertOut = NormExpertRows(backend, expertOut);
        Tensor? shared = null, sharedGate = null;
        if (FoldsSharedExpert)
        {
            using StageProfiler.Scope sharedScope = StageProfiler.Begin(backend, "moe", "grouped.shared");
            shared = SwiGlu(backend, x, n, _shGateW!, _shUpW!, _shDownW!, _moe.SharedExpertIntermediateSize, _modelHidden, shared: true);
            if (_shGateScoreW is not null)
            {
                sharedGate = new(new TensorShape(1, n, 1), DType.F32);
                GenericTransformer.Project(backend, sharedGate, x, _shGateScoreW, null, lowVram: false);
            }
        }
        Tensor output = new(new TensorShape(1, n, _hidden), DType.F32);
        using (StageProfiler.Begin(backend, "moe", "grouped.combine"))
            backend.MoeCombinePairs(output, expertOut, pairSlot, topkWeight, shared, sharedGate, k);
        expertOut.Dispose();
        pairSlot.Dispose();
        topkWeight.Dispose();
        shared?.Dispose();
        sharedGate?.Dispose();
        return output;
    }

    /// <summary>Large-batch calls that took <see cref="ForwardGroupedOffload"/>.</summary>
    internal long GroupedOffloadCalls { get; private set; }

    /// <summary>Experts <see cref="ForwardGroupedOffload"/> uploaded for one call (misses the cache did not hold), summed over its calls.</summary>
    internal long GroupedOffloadStreamedExperts { get; private set; }

    /// <summary>Large batches the grouped offload route declined for want of device memory, so the host-routed loop ran them.</summary>
    internal long GroupedOffloadDeclines { get; private set; }

    /// <summary>True when a batch of <paramref name="n"/> tokens under an attached offload can take <see cref="ForwardGroupedOffload"/>: a
    /// large batch, the knobs allow it, routing and shapes the device router and the grouped expert GEMMs reproduce, and room on the device
    /// for every expert of the layer the cache does not hold (a cold cache uploads them all for the call; <see cref="GroupedOffloadFits"/>).
    /// <paramref name="declinedMissing"/> is the miss bytes when only the room was missing, else 0; <paramref name="reading"/> the device
    /// reading that decided it (default when none was read).</summary>
    internal bool CanRunGroupedOffload(IBackend backend, int n, out long declinedMissing, out DeviceMemoryUsage reading)
    {
        declinedMissing = 0;
        reading = default;
        if (_offload is null || HostExpertMissesOnly || n <= IndexedMaxTokens || !HartsyInference.Core.Configuration.EngineKnobs.MoeIndexed.Value
            || !HartsyInference.Core.Configuration.EngineKnobs.MoeGroupedOffload.Value) return false;
        if (_packed is not null || UseHostExpertRuntime || _namedRouterW is not null || IsExpertShard) return false;
        _deviceShapeOk ??= DeviceRoutedShapeOk();
        if (!_deviceShapeOk.Value || !backend.SupportsMoeExpertsGrouped(_gateW[0].DType) || !backend.SupportsMoeExpertsGrouped(_downW[0].DType))
            return false;
        long missing = 0;
        for (int ex = 0; ex < _gateW.Length; ex++)
        {
            foreach (Tensor w in (ReadOnlySpan<Tensor>)[_gateW[ex], _upW[ex], _downW[ex]])
                if (!backend.IsWeightResident(w)) missing += Tensor.ComputeByteSize(w.Shape, w.DType);
        }
        if (missing <= FreeUploadBytes) return true;
        reading = backend.GetDeviceMemoryUsage();
        // Without the opt-in the pool's idle bytes are not room, as before the rule counted them: only a model that ran with them opts in.
        if (!CountPoolIdleAsRoom) reading = reading with { PoolReservedBytes = -1, PoolUsedBytes = -1 };
        if (GroupedOffloadFits(missing, reading, FreeUploadBytes)) return true;
        declinedMissing = missing;
        return false;
    }

    /// <summary>Whether the room rule counts the stream-ordered pool's idle bytes (<see cref="DeviceMemoryUsage.PoolIdleBytes"/>) as room, so
    /// the route does not depend on what earlier calls left in a pool that keeps them. Qwen4 sets it on its blocks; other models keep the
    /// driver's free bytes alone until their offloaded prefill is checked with it.</summary>
    internal bool CountPoolIdleAsRoom { get; set; }

    /// <summary>Miss bytes this block's grouped offload calls upload without reading the device memory: <see cref="GroupedOffloadFreeUploadBytes"/>;
    /// tests lower it so a small block reaches the memory rule.</summary>
    internal long FreeUploadBytes { get; set; } = GroupedOffloadFreeUploadBytes;

    /// <summary>Whether a grouped offload call that uploads <paramref name="missingBytes"/> of misses fits the device: a mostly warm cache
    /// (at most <paramref name="freeUploadBytes"/>) always does; otherwise the misses and <see cref="GroupedOffloadReserveBytes"/> must fit
    /// what an allocation can take (<see cref="DeviceMemoryUsage.AvailableBytes"/>: the free bytes and the pool's idle bytes, so the copies
    /// an earlier call released into a pool that keeps them count as room and the route does not depend on that history). A device that
    /// reports no free memory keeps the loop.</summary>
    internal static bool GroupedOffloadFits(long missingBytes, DeviceMemoryUsage usage, long freeUploadBytes = GroupedOffloadFreeUploadBytes)
    {
        if (missingBytes <= freeUploadBytes) return true;
        long available = usage.AvailableBytes;
        return available > 0 && missingBytes + GroupedOffloadReserveBytes <= available;
    }

    /// <summary>Counts a large batch the grouped route declined for room (here and in the offload's stats) and logs it: the first decline of
    /// a layer as a warning, every one at debug level, with the numbers.</summary>
    private void RecordGroupedOffloadDecline(IBackend backend, int n, long missing, DeviceMemoryUsage reading)
    {
        GroupedOffloadDeclines++;
        _offload?.RecordGroupedDecline();
        string line = $"[MoE] Layer {_offloadLayer}: a {n}-token batch needs {missing >> 20:N0} MB of uncached experts plus "
            + $"{GroupedOffloadReserveBytes >> 20} MB on {backend.Device}, which has {reading.Describe()}; it runs on the "
            + "host-routed expert loop instead of the grouped route (the two agree to rounding, not to the bit).";
        if (GroupedOffloadDeclines == 1) Logs.Warning(line);
        else Logs.Debug(line);
    }

    /// <summary>Miss bytes a grouped offload call uploads without asking the device for its free memory (a mostly warm cache).</summary>
    private const long GroupedOffloadFreeUploadBytes = 256L << 20;

    /// <summary>Device memory a grouped offload call leaves free after uploading its misses, for the call's own activations.</summary>
    private const long GroupedOffloadReserveBytes = 512L << 20;

    /// <summary>Writes each routed pair's expert in expert-major order from the dispatch <paramref name="offsets"/> (E + 1 entries) into the
    /// first <c>offsets[E]</c> entries of <paramref name="ids"/>: the ids <see cref="RunRoutedWithOffload"/> plans from its per-expert token
    /// lists.</summary>
    internal static void ExpertMajorIds(ReadOnlySpan<int> offsets, Span<int> ids)
    {
        for (int ex = 0; ex + 1 < offsets.Length; ex++) ids[offsets[ex]..offsets[ex + 1]].Fill(ex);
    }

    /// <summary>The routed stage of a large batch under expert offload. Routing and dispatch run on the device as in
    /// <see cref="ForwardGrouped"/>; the plan, pins, admissions and stats are those of <see cref="RunRoutedWithOffload"/> for the same pairs
    /// (the dispatch offsets give its expert-major ids). Every expert the cache holds runs from its cached copy and every miss from a copy
    /// uploaded in one batch for the call (on an offload with no host runner the admitted misses are uploaded into the cache first, as the
    /// loop does), all in one grouped expert call over an address table; the uploaded copies are released after it. Nothing runs on the
    /// host.</summary>
    private Tensor ForwardGroupedOffload(IBackend backend, Tensor x, int n, Tensor? routerLogits)
    {
        MoeExpertOffload offload = _offload!;
        int e = _moe.NumExperts;
        (Tensor perm, Tensor pairSlot, Tensor topkWeight) = GroupedDispatch(backend, x, n, routerLogits);
        Tensor? expertOut = null;
        bool combined = false;
        bool admitBeforeRun = offload.Host is null;
        try
        {
            int pairs = _groupedOffsets[e];
            if (_offIds.Length < pairs) _offIds = new int[Math.Max(pairs, _offIds.Length * 2)];
            ExpertMajorIds(_groupedOffsets, _offIds);
            int distinct;
            using (StageProfiler.Begin(backend, "moe", "plan"))
            {
                distinct = ExpertScheduler.Plan(offload.Cache, _offIds.AsSpan(0, pairs), _offloadLayer, 0, e, offload.Policy, _offCounts,
                    _offResident, _offKeys, _offPlan, _offMisses, _offLease);
                // As in the loop: with no host runner every miss is uploaded anyway, so the ones admission takes go into the cache now and
                // run from there, pinned by a second lease.
                if (admitBeforeRun && offload.AdmitNow(_offMisses, _offAdmit) > 0)
                {
                    _offAdmitMissed.Clear();
                    offload.Cache.AcquireResident(CollectionsMarshal.AsSpan(_offAdmit), _offAdmitMissed, _offAdmitLease);
                }
            }
            // Only the tensors this call uploads; a cached expert's copy (pinned by the lease, resident even while its upload is in flight)
            // stays the cache's.
            _fusedStreamed.Clear();
            int streamedExperts = 0;
            for (int i = 0; i < distinct; i++)
            {
                int ex = _offPlan[i].Key.Expert;
                int before = _fusedStreamed.Count;
                foreach (Tensor w in (ReadOnlySpan<Tensor>)[_gateW[ex], _upW[ex], _downW[ex]])
                    if (!backend.IsWeightResident(w)) _fusedStreamed.Add(w);
                if (_fusedStreamed.Count > before) streamedExperts++;
            }
            expertOut = new Tensor(new TensorShape(1, pairs, _hidden), DType.F32);
            using (StageProfiler.Begin(backend, "moe", "grouped.experts"))
            {
                IStreamingWeightCache? streaming = backend.StreamingCache;
                try
                {
                    if (_fusedStreamed.Count > 0)
                    {
                        using StageProfiler.Scope uploadScope = StageProfiler.Begin(backend, "moe", "miss_upload");
                        if (streaming is not null) streaming.AwaitWeights(streaming.BeginUploadAsync(_fusedStreamed));
                        else backend.PreloadWeights(_fusedStreamed);
                    }
                    backend.MoeExpertsGrouped(expertOut, x, perm, _groupedOffsets, _gateW, _upW, _downW, gelu: DeviceGateIsGelu);
                }
                finally
                {
                    if (_fusedStreamed.Count > 0)
                    {
                        if (streaming is not null) streaming.EvictAsync(_fusedStreamed);
                        else backend.FreeWeights(_fusedStreamed);
                    }
                }
            }
            for (int i = 0; i < distinct; i++)
            {
                bool cached = _offPlan[i].Placement == ExpertPlacement.Gpu;
                offload.Record(cached ? ExpertPlacement.Gpu : ExpertPlacement.Cpu, streamed: !cached, _offPlan[i].Rows);
                if (!cached) offload.RecordStreamedExpert(_offPlan[i].Key);
            }
            GroupedOffloadCalls++;
            GroupedOffloadStreamedExperts += streamedExperts;
            Tensor output = GroupedCombine(backend, x, n, expertOut, pairSlot, topkWeight);
            combined = true;
            return output;
        }
        finally
        {
            perm.Dispose();
            if (!combined)
            {
                expertOut?.Dispose();
                pairSlot.Dispose();
                topkWeight.Dispose();
            }
            _offLease.Dispose();
            _offAdmitLease.Dispose();
            if (!admitBeforeRun)
            {
                using (StageProfiler.Begin(backend, "moe", "plan"))
                    offload.AfterLayer(_offMisses);
            }
        }
    }

    private MoeRouteArgs RouteArgs => _moe.SplitFeatureRouting || _moe.LearnedRoutedScale || _moe.Scoring == MoeScoring.SoftmaxLogitAdd
        ? throw new NotSupportedException("The device MoE router takes neither split-feature routing, a learned per-expert routed scale nor a logit-space selection bias.")
        : new(_moe.NumExperts, _moe.NumExpertsPerTok, _moe.Scoring == MoeScoring.Softmax ? MoeRouteScoring.Softmax : MoeRouteScoring.Sigmoid,
            Renormalize: _moe.NormTopKProb, RenormEpsilon: _moe.RenormConvention == RenormConvention.AddEpsilon ? _moe.RenormEpsilon : 0f,
            Scale: _moe.RoutedScalingFactor);

    /// <summary>The device expert kernels' gate flag: tanh-GELU or SiLU, and nothing else.</summary>
    private bool DeviceGateIsGelu => _moe.Activation switch
    {
        ActivationKind.Silu => false,
        ActivationKind.GeluTanh => true,
        _ => throw new NotSupportedException($"The device MoE expert kernels do not run the {_moe.Activation} expert activation."),
    };

    /// <summary>The routed stage with nothing leaving the device: router logits, <see cref="IBackend.MoeRoute"/>, the expert-indexed gate/up and down
    /// GEMVs, then one combine that also folds in the shared expert. Capturable in a CUDA graph.</summary>
    private Tensor ForwardIndexed(IBackend backend, Tensor x, int n, Tensor? routerLogits)
    {
        if (CanRunFused(backend, n)) return ForwardFused(backend, x, n, routerLogits);
        using MoeCombineParts parts = ForwardIndexedParts(backend, x, n, routerLogits);
        Tensor output = new(new TensorShape(1, n, _hidden), DType.F32);
        backend.MoeCombineSlots(output, parts.SlotOut, parts.TopkWeight, parts.Shared, parts.SharedGate, parts.TopK);
        return output;
    }

    /// <summary>True when a batch of <paramref name="n"/> tokens on the device-routed path can run as one fused expert stage: the model opted in,
    /// the knob allows it, the block has no latent projections or per-expert norm, and the backend fuses this layer's types and shapes.</summary>
    internal bool CanRunFused(IBackend backend, int n) =>
        _moe.FusedDecode && n <= FusedMaxTokens && HartsyInference.Core.Configuration.EngineKnobs.MoeFused.Value && _latentDown is null
        && _moe.ExpertOutputNorm == ExpertOutputNorm.None && backend.SupportsMoeExpertsFused(FusedExperts, n, _moe.NumExpertsPerTok);

    /// <summary>Decode calls that took <see cref="ForwardFusedOffload"/>.</summary>
    internal long FusedOffloadCalls { get; private set; }

    /// <summary>True when a batch of <paramref name="n"/> tokens under an attached offload can take <see cref="ForwardFusedOffload"/>: the fused
    /// stage is allowed and covers this layer, the offload has a host runner, and no expert of so small a batch would stream.</summary>
    internal bool CanRunFusedOffload(IBackend backend, int n)
    {
        if (_offload is not { Host: not null } offload || n > FusedMaxTokens || offload.StreamRowThreshold <= n) return false;
        if (!_moe.FusedDecode || !HartsyInference.Core.Configuration.EngineKnobs.MoeFused.Value
            || !HartsyInference.Core.Configuration.EngineKnobs.MoeIndexed.Value) return false;
        if (_latentDown is not null || _moe.ExpertOutputNorm != ExpertOutputNorm.None || _packed is not null || UseHostExpertRuntime
            || _namedRouterW is not null) return false;
        _deviceShapeOk ??= DeviceRoutedShapeOk();
        _indexedAlignOk ??= IndexedAlignmentOk();
        return _deviceShapeOk.Value && _indexedAlignOk.Value && backend.SupportsMoeExpertsFusedRows(FusedExperts, n, _moe.NumExpertsPerTok);
    }

    /// <summary>The routed stage under expert offload for a decode-sized batch. The router and top-k run on the device and only the
    /// <c>[n, topK]</c> ids and weights are read back; the plan, pins, access scores and admissions are those of
    /// <see cref="RunRoutedWithOffload"/> for the same ids. Every pair whose expert the cache holds runs in one fused stage with the shared
    /// expert (<see cref="IBackend.MoeExpertsFusedRows"/>), and the remaining experts run on the CPU while it does, each added by its own
    /// weighted scatter-add.</summary>
    private Tensor ForwardFusedOffload(IBackend backend, Tensor x, int n, Tensor? routerLogits)
    {
        MoeExpertOffload offload = _offload!;
        int e = _moe.NumExperts, k = _moe.NumExpertsPerTok, rows = n * k, h = _hidden;
        if (_fusedIds.Length < rows)
        {
            _fusedIds = new int[rows];
            _fusedWeights = new float[rows];
            _fusedRun = new int[rows];
            _fusedHostTokens = new int[rows];
            _fusedHostWeights = new float[rows];
        }
        if (_fusedOnDevice.Length != e) _fusedOnDevice = new bool[e];
        using Tensor topkIdx = new(new TensorShape(n, k), DType.I32);
        using Tensor topkWeight = new(new TensorShape(n, k), DType.F32);
        using (StageProfiler.Begin(backend, "moe", "router"))
        {
            RouteOnDevice(backend, x, n, routerLogits, topkIdx, topkWeight);
            topkIdx.AsReadOnlySpan<int>().CopyTo(_fusedIds);   // the layer's one device-to-host read
            topkWeight.AsReadOnlySpan<float>().CopyTo(_fusedWeights);
        }

        ReadOnlySpan<int> ids = _fusedIds.AsSpan(0, rows);
        int distinct;
        using (StageProfiler.Begin(backend, "moe", "plan"))
            distinct = ExpertScheduler.Plan(offload.Cache, ids, _offloadLayer, 0, e, offload.Policy, _offCounts, _offResident, _offKeys, _offPlan,
                _offMisses, _offLease);
        Tensor output = new(new TensorShape(1, n, h), DType.F32);
        bool done = false;
        try
        {
            int hostExperts = 0;
            for (int i = 0; i < distinct; i++)
            {
                int ex = _offPlan[i].Key.Expert;
                // A pinned expert runs from the cache's device copy; one whose copy is not a device weight of this backend runs on the host.
                bool device = _offPlan[i].Placement == ExpertPlacement.Gpu && backend.IsWeightResident(_gateW[ex])
                    && backend.IsWeightResident(_upW[ex]) && backend.IsWeightResident(_downW[ex]);
                _fusedOnDevice[ex] = device;
                if (!device) _offHostPlan[hostExperts++] = i;
            }
            // Host-only misses have no temporary upload budget outside the expert cache.
            _fusedStreamed.Clear();
            if (hostExperts > 0 && !HostExpertMissesOnly && HartsyInference.Core.Configuration.EngineKnobs.MoeFusedStreamMisses.Value)
            {
                for (int j = 0; j < hostExperts; j++)
                {
                    int ex = _offPlan[_offHostPlan[j]].Key.Expert;
                    // Only the tensors this call uploads. The one other owner is the expert cache, which registers all three tensors in one
                    // upload under its lock and reports such an expert resident (pinned by the plan's lease) even while in flight; a resident
                    // expert the policy sent to the host lands here with all three on the device, and they stay the cache's.
                    foreach (Tensor w in (ReadOnlySpan<Tensor>)[_gateW[ex], _upW[ex], _downW[ex]])
                        if (!backend.IsWeightResident(w)) _fusedStreamed.Add(w);
                    _fusedOnDevice[ex] = true;
                }
                hostExperts = 0;
            }
            for (int r = 0; r < rows; r++) _fusedRun[r] = _fusedOnDevice[ids[r]] ? ids[r] : -1;
            // The host experts read the layer input; it is read before the fused stage is queued, since a host read waits for the queue.
            if (hostExperts > 0)
            {
                using StageProfiler.Scope hostGatherScope = StageProfiler.Begin(backend, "moe", "host_gather");
                if (_fusedX.Length < n * h) _fusedX = new float[n * h];
                x.AsReadOnlySpan<float>()[..(n * h)].CopyTo(_fusedX);
            }
            using (StageProfiler.Begin(backend, "moe", "device_experts"))
            {
                // Every miss of the call goes up in one batch on the streaming cache's upload stream (from page-locked host copies where the
                // offload keeps them), and only the kernels wait for it; the copies are freed after the stage, ordered on the compute stream.
                IStreamingWeightCache? streaming = backend.StreamingCache;
                try
                {
                    if (_fusedStreamed.Count > 0)
                    {
                        using StageProfiler.Scope uploadScope = StageProfiler.Begin(backend, "moe", "miss_upload");
                        long uploadStart = System.Diagnostics.Stopwatch.GetTimestamp();
                        if (streaming is not null) streaming.AwaitWeights(streaming.BeginUploadAsync(_fusedStreamed));
                        else backend.PreloadWeights(_fusedStreamed);
                        offload.AddStreamedWait(System.Diagnostics.Stopwatch.GetTimestamp() - uploadStart);
                    }
                    using StageProfiler.Scope fusedScope = StageProfiler.Begin(backend, "moe", "fused");
                    backend.MoeExpertsFusedRows(output, x, _fusedRun.AsSpan(0, rows), topkWeight, FusedExperts, k);
                }
                finally
                {
                    if (_fusedStreamed.Count > 0)
                    {
                        if (streaming is not null) streaming.EvictAsync(_fusedStreamed);
                        else backend.FreeWeights(_fusedStreamed);
                    }
                }
            }
            for (int i = 0; i < distinct; i++)
            {
                if (!_fusedOnDevice[_offPlan[i].Key.Expert]) continue;
                bool streamed = _offPlan[i].Placement != ExpertPlacement.Gpu;
                offload.Record(streamed ? ExpertPlacement.Cpu : ExpertPlacement.Gpu, streamed, _offPlan[i].Rows);
                if (streamed) offload.RecordStreamedExpert(_offPlan[i].Key);
            }
            if (hostExperts > 0)
            {
                using StageProfiler.Scope hostExpertsScope = StageProfiler.Begin(backend, "moe", "host_experts");
                RunHostExperts(backend, offload, output, n, k, hostExperts);
            }
            FusedOffloadCalls++;
            done = true;
            return output;
        }
        finally
        {
            _offLease.Dispose();
            if (!done) output.Dispose();
            using (StageProfiler.Begin(backend, "moe", "plan"))
                offload.AfterLayer(_offMisses);
        }
    }

    /// <summary>The host experts of <see cref="ForwardFusedOffload"/> (<see cref="_offHostPlan"/>), each over the tokens routed to it, added to
    /// <paramref name="output"/> by its own weighted scatter-add in expert order.</summary>
    private void RunHostExperts(IBackend backend, MoeExpertOffload offload, Tensor output, int n, int k, int hostExperts)
    {
        int h = _hidden, rows = n * k;
        ExpertProgram program = HostExpertProgram(_moe.Activation);
        IExpertHostRunner runner = offload.Host!;
        for (int j = 0; j < hostExperts; j++)
        {
            ExpertAssignment a = _offPlan[_offHostPlan[j]];
            int ex = a.Key.Expert, count = 0;
            for (int r = 0; r < rows; r++)
            {
                if (_fusedIds[r] != ex) continue;
                _fusedHostTokens[count] = r / k;
                _fusedHostWeights[count++] = _fusedWeights[r];
            }
            float[] input = ArrayPool<float>.Shared.Rent(count * h);
            using Tensor expOut = new(new TensorShape(count, h), DType.F32);
            try
            {
                for (int t = 0; t < count; t++) _fusedX.AsSpan(_fusedHostTokens[t] * h, h).CopyTo(input.AsSpan(t * h, h));
                runner.Run(program, a.Key, input.AsSpan(0, count * h), count, expOut.AsSpan<float>());
            }
            finally
            {
                ArrayPool<float>.Shared.Return(input);
            }
            backend.ScatterAddRows(output, expOut, _fusedHostTokens.AsSpan(0, count), _fusedHostWeights.AsSpan(0, count));
            offload.Record(ExpertPlacement.Cpu, streamed: false, count);
        }
    }

    private MoeFusedExperts FusedExperts => _fusedExperts ??=
        new MoeFusedExperts(_gateW, _upW, _downW, _shGateW, _shUpW, _shDownW, _shGateScoreW, DeviceGateIsGelu);

    /// <summary>The routed stage as the router, <see cref="IBackend.MoeRoute"/> and one fused expert stage that also adds the shared expert
    /// (<see cref="IBackend.MoeExpertsFused"/>): nothing leaves the device and nothing between the ops is allocated but the route.</summary>
    private Tensor ForwardFused(IBackend backend, Tensor x, int n, Tensor? routerLogits)
    {
        int k = _moe.NumExpertsPerTok;
        using Tensor topkIdx = new(new TensorShape(n, k), DType.I32);
        using Tensor topkWeight = new(new TensorShape(n, k), DType.F32);
        RouteOnDevice(backend, x, n, routerLogits, topkIdx, topkWeight);
        Tensor output = new(new TensorShape(1, n, _hidden), DType.F32);
        try
        {
            backend.MoeExpertsFused(output, x, topkIdx, topkWeight, FusedExperts, k);
        }
        catch
        {
            output.Dispose();
            throw;
        }
        return output;
    }

    /// <summary>Single-token device-routed MoE up to (not including) the combine, for a caller that fuses the combine into the next op
    /// (<see cref="IBackend.MoeCombineAddRmsNormEmitQ8"/>). Null when this layer does not take the device-routed path; the caller then
    /// runs <see cref="Forward"/>.</summary>
    public MoeCombineParts? TryForwardDeferred(IBackend backend, Tensor x)
    {
        RequireWholeBank();
        return _latentDown is null && CanRunIndexed(backend) ? ForwardIndexedParts(backend, x, 1, routerLogits: null) : null;
    }

    private void RequireWholeBank()
    {
        if (IsExpertShard) throw new NotSupportedException(
            $"This block holds experts [{_firstExpert}, {_firstExpert + _localExperts}) of {_moe.NumExperts}; run it through the expert-parallel path.");
    }

    /// <summary>Expert-parallel routing: the top-k experts of each of the first <paramref name="n"/> rows of <paramref name="x"/>, as
    /// <paramref name="routes"/> and <paramref name="weights"/> laid out <c>[n, topK]</c> (slot-major within a row). Weights carry the
    /// normalization and routed scale; the router is whole on every block, so every rank routes identically.</summary>
    internal unsafe void RouteRows(IBackend backend, Tensor x, int n, int[] routes, float[] weights)
    {
        // TODO(kimi): RouteRows runs on the host, so the GPU expert path does a per-token host round trip. Finish it by routing on the device and
        // returning only the per-expert counts to the host.
        int e = _moe.NumExperts, k = _moe.NumExpertsPerTok;
        if (routes.Length < n * k || weights.Length < n * k) throw new ArgumentException($"routes and weights must hold {n}x{k} entries.");
        Tensor logitsT = ComputeRouterLogits(backend, x, n);
        float[] logits = new float[(long)n * e];
        try
        {
            fixed (float* dst = logits)
            {
                float* src = (float*)logitsT.DataPointer;   // D2H sync on CUDA
                Buffer.MemoryCopy(src, dst, logits.Length * 4L, logits.Length * 4L);
            }
        }
        finally
        {
            logitsT.Dispose();
        }
        List<int>[] expertTokens = new List<int>[e];
        List<float>[] expertWeights = new List<float>[e];
        for (int i = 0; i < e; i++) { expertTokens[i] = []; expertWeights[i] = []; }
        if (_moe.ExpertGroupCount > 0) RouteGroupLimited(logits, n, e, k, expertTokens, expertWeights);
        else Route(logits, n, e, k, expertTokens, expertWeights);
        int[] filled = new int[n];
        for (int ex = 0; ex < e; ex++)
        {
            for (int j = 0; j < expertTokens[ex].Count; j++)
            {
                int t = expertTokens[ex][j];
                int slot = filled[t]++;
                if (slot >= k) throw new InvalidOperationException($"The router picked more than {k} experts for row {t}.");
                routes[t * k + slot] = ex;
                weights[t * k + slot] = expertWeights[ex][j];
            }
        }
    }

    /// <summary>Expert-parallel expert compute: row <c>i</c> of <paramref name="rows"/> (<c>[1, m, stream width]</c>) runs through expert
    /// <c>experts[i]</c>, a global id this block holds, and lands unweighted in row <c>i</c> of <paramref name="output"/> (same shape). The
    /// caller applies the routing weights when the rows return to their source.</summary>
    internal void ApplyLocalExperts(IBackend backend, Tensor rows, int m, ReadOnlySpan<int> experts, Tensor output)
    {
        long width = _hidden;
        if (rows.ElementCount != m * width || output.ElementCount != m * width || experts.Length != m)
            throw new ArgumentException($"rows and output must hold {m} x {width} values, with one expert per row.");
        int[] count = new int[_localExperts];
        for (int i = 0; i < m; i++)
        {
            int local = experts[i] - _firstExpert;
            if ((uint)local >= (uint)_localExperts) throw new ArgumentOutOfRangeException(nameof(experts), experts[i], "Expert is not held by this block.");
            count[local]++;
        }
        backend.Fill(output, 0f);
        for (int local = 0; local < _localExperts; local++)
        {
            int ne = count[local];
            if (ne == 0) continue;
            int[] idx = new int[ne];
            float[] ones = new float[ne];
            Array.Fill(ones, 1f);
            int at = 0;
            for (int i = 0; i < m; i++)
            {
                if (experts[i] - _firstExpert == local) idx[at++] = i;
            }
            Tensor gathered = new(new TensorShape(1, ne, width), DType.F32);
            backend.GatherRows(gathered, rows, idx);
            Tensor expOut = RoutedExpert(backend, gathered, ne, _firstExpert + local);
            gathered.Dispose();
            backend.ScatterAddRows(output, expOut, idx, ones);
            expOut.Dispose();
        }
    }

    /// <summary>Latent entry for the rows of <paramref name="x"/> (<c>[1, n, model width]</c>): the down projection, then the pre-expert
    /// norm when configured. The result is <c>[1, n, stream width]</c>, and the caller disposes it.</summary>
    internal Tensor LatentEnter(IBackend backend, Tensor x, int n)
    {
        if (_latentDown is null) throw new InvalidOperationException("This block has no latent projection.");
        Tensor latent = new(new TensorShape(1, n, _hidden), DType.F32);
        try
        {
            GenericTransformer.Project(backend, latent, x, _latentDown, null, _lowVram);
            if (_moe.LatentNorm != MoeLatentNorm.BeforeExperts) return latent;
            Tensor normed = LatentRmsNorm(backend, latent);
            latent.Dispose();
            return normed;
        }
        catch
        {
            latent.Dispose();
            throw;
        }
    }

    /// <summary>Latent exit for the combined expert rows <paramref name="combined"/> (<c>[1, n, stream width]</c>): the post-combine norm when
    /// configured, then the up projection. The result is <c>[1, n, model width]</c>, and the caller disposes it; <paramref name="combined"/>
    /// is not consumed.</summary>
    internal Tensor LatentExit(IBackend backend, Tensor combined, int n)
    {
        if (_latentUp is null) throw new InvalidOperationException("This block has no latent projection.");
        Tensor? normed = _moe.LatentNorm == MoeLatentNorm.AfterCombine ? LatentRmsNorm(backend, combined) : null;
        try
        {
            Tensor output = new(new TensorShape(1, n, _modelHidden), DType.F32);
            try
            {
                GenericTransformer.Project(backend, output, normed ?? combined, _latentUp, null, _lowVram);
            }
            catch
            {
                output.Dispose();
                throw;
            }
            return output;
        }
        finally
        {
            normed?.Dispose();
        }
    }

    /// <summary>The router on the device: the logits (projected here when <paramref name="routerLogits"/> is null) and
    /// <see cref="IBackend.MoeRoute"/> into <paramref name="topkIdx"/> and <paramref name="topkWeight"/>, which the caller owns.</summary>
    private void RouteOnDevice(IBackend backend, Tensor x, int n, Tensor? routerLogits, Tensor topkIdx, Tensor topkWeight)
    {
        Tensor? ownLogits = null;
        Tensor logits = routerLogits ?? (ownLogits = new(new TensorShape(1, n, _moe.NumExperts), DType.F32));
        try
        {
            if (routerLogits is null) GenericTransformer.Project(backend, logits, x, _routerW, null, lowVram: false);
            backend.MoeRoute(topkIdx, topkWeight, logits, RouteArgs, _correctionBiasT);
        }
        finally
        {
            ownLogits?.Dispose();
        }
    }

    private MoeCombineParts ForwardIndexedParts(IBackend backend, Tensor x, int n, Tensor? routerLogits)
    {
        int k = _moe.NumExpertsPerTok;
        Tensor topkIdx = new(new TensorShape(n, k), DType.I32);
        Tensor topkWeight = new(new TensorShape(n, k), DType.F32);
        RouteOnDevice(backend, x, n, routerLogits, topkIdx, topkWeight);

        int rows = n * k;
        Tensor act = new(new TensorShape(1, rows, _moe.MoeIntermediateSize), DType.F32);
        backend.MoeExpertGateUp(act, x, _gateW, _upW, topkIdx, k, gelu: DeviceGateIsGelu);
        Tensor slotOut = new(new TensorShape(1, rows, _hidden), DType.F32);
        backend.MoeExpertDown(slotOut, act, _downW, topkIdx, k);
        slotOut = NormExpertRows(backend, slotOut);
        act.Dispose();
        topkIdx.Dispose();

        Tensor? shared = null, sharedGate = null;
        if (FoldsSharedExpert)
        {
            shared = SwiGlu(backend, x, n, _shGateW!, _shUpW!, _shDownW!, _moe.SharedExpertIntermediateSize, _modelHidden, shared: true);
            if (_shGateScoreW is not null)
            {
                sharedGate = new(new TensorShape(1, n, 1), DType.F32);
                GenericTransformer.Project(backend, sharedGate, x, _shGateScoreW, null, lowVram: false);
            }
        }
        return new MoeCombineParts(slotOut, topkWeight, shared, sharedGate, k);
    }

    /// <summary>Gated FFN over <paramref name="rows"/> tokens to <paramref name="width"/> outputs: down(act(gate(x)) * up(x)) under
    /// <see cref="MoeConfig.Activation"/>: SiLU, tanh-GELU, ReLU or ReLU², the clamped alpha-SwiGLU, or SiTU-GLU. Any other activation throws.</summary>
    private Tensor SwiGlu(IBackend backend, Tensor x, int rows, Tensor gateW, Tensor upW, Tensor downW, int inter, int width, bool shared = false)
    {
        TensorShape ff = new(1, rows, inter);
        Tensor gate = new(ff, DType.F32);
        ProjectGatedExpert(backend, gate, x, gateW, shared);
        Tensor comb;
        // The clamp belongs to the routed experts unless ClampSharedExpert says otherwise; a shared expert beside them is then plain SiLU.
        bool clamped = _moe.Activation is ActivationKind.SwigluClamped or ActivationKind.SwigluPostClamped;
        ActivationKind activation = shared && !_moe.ClampSharedExpert && clamped ? ActivationKind.Silu : _moe.Activation;
        if (activation is ActivationKind.SwigluOai or ActivationKind.SwigluClamped or ActivationKind.SwigluPostClamped or ActivationKind.Situ)
        {
            Tensor gatedUp = new(ff, DType.F32);
            ProjectGatedExpert(backend, gatedUp, x, upW, shared);
            comb = GatedFfn.SwiGlu(backend, activation, gate, gatedUp, _moe.SwigluLimit, _moe.SwigluAlpha,
                _moe.ActivationSituBeta, _moe.ActivationSituLinearBeta);
        }
        else
        {
            Tensor act = new(ff, DType.F32);
            GatedFfn.Activate(backend, activation, act, gate);
            gate.Dispose();
            Tensor up = new(ff, DType.F32);
            ProjectGatedExpert(backend, up, x, upW, shared);
            comb = new(ff, DType.F32);
            backend.Mul(comb, act, up);
            act.Dispose(); up.Dispose();
        }
        Tensor outp = new(new TensorShape(1, rows, width), DType.F32);
        ProjectGatedExpert(backend, outp, comb, downW, shared);
        comb.Dispose();
        return outp;
    }

    private void ProjectGatedExpert(IBackend backend, Tensor output, Tensor input, Tensor weight, bool shared)
    {
        // Routed token counts vary with pass size; keep their bias-free F32 projections on the same compute policy.
        if (!shared && input.DType == DType.F32 && weight.DType == DType.F32 && output.DType == DType.F32)
            backend.LinearF32Input(output, input, weight);
        else
            GenericTransformer.Project(backend, output, input, weight, null, _lowVram);
    }

    /// <summary>Whether the host expert runtime, and so expert offload, runs routed experts with <paramref name="activation"/>.</summary>
    public static bool HostRunsExpertActivation(ActivationKind activation) => activation is ActivationKind.Silu or ActivationKind.GeluTanh;

    /// <summary>The host expert runtime's program for an expert activation; refuses the ones it does not run.</summary>
    private static ExpertProgram HostExpertProgram(ActivationKind activation)
    {
        if (!HostRunsExpertActivation(activation))
            throw new NotSupportedException($"The host expert runtime does not run the {activation} expert activation.");
        return activation == ActivationKind.GeluTanh ? ExpertProgram.GeGlu : ExpertProgram.Swiglu;
    }

    /// <summary>Per-token top-k expert selection + routing weights (softmax, sigmoid, or Kolibri's biased-logit
    /// selection with unbiased sigmoid weights; optional renorm).
    /// Equal selection scores go to the lower expert index: the scan keeps the first strict maximum.</summary>
    internal void Route(float[] logits, int n, int e, int topK, List<int>[] expertTokens, List<float>[] expertWeights)
    {
        if (n < ParallelRouteRows)
        {
            int[] pick = new int[topK];
            float[] picked = new float[topK];
            float[] selection = new float[e];
            float[] weight = new float[e];
            for (int t = 0; t < n; t++)
            {
                RouteRow(logits, t, e, topK, selection, weight, pick, picked);
                for (int kk = 0; kk < topK; kk++)
                {
                    expertTokens[pick[kk]].Add(t);
                    expertWeights[pick[kk]].Add(picked[kk]);
                }
            }
            return;
        }
        // A prefill's rows route independently; their picks join the expert lists in row order, as the loop above appends them.
        int[] picks = new int[n * topK];
        float[] weights = new float[n * topK];
        Parallel.For(0, n, () => (new float[e], new float[e], new int[topK], new float[topK]), (t, _, scratch) =>
        {
            RouteRow(logits, t, e, topK, scratch.Item1, scratch.Item2, scratch.Item3, scratch.Item4);
            scratch.Item3.CopyTo(picks, t * topK);
            scratch.Item4.CopyTo(weights, t * topK);
            return scratch;
        }, static _ => { });
        for (int i = 0; i < picks.Length; i++)
        {
            expertTokens[picks[i]].Add(i / topK);
            expertWeights[picks[i]].Add(weights[i]);
        }
    }

    /// <summary>Rows from which <see cref="Route"/> scores the rows in parallel.</summary>
    private const int ParallelRouteRows = 64;

    /// <summary>Row <paramref name="t"/>'s top-k experts into <paramref name="pick"/> and their routing weights into <paramref name="picked"/>;
    /// <paramref name="selection"/> and <paramref name="weight"/> are scratch of <paramref name="e"/> values.</summary>
    private void RouteRow(float[] logits, int t, int e, int topK, float[] selection, float[] weight, int[] pick, float[] picked)
    {
        long baseOff = (long)t * e;
        if (_moe.Scoring is MoeScoring.Softmax or MoeScoring.SoftmaxLogitAdd)
        {
            float max = float.NegativeInfinity;
            for (int i = 0; i < e; i++) max = MathF.Max(max, logits[baseOff + i]);
            float sum = 0f;
            for (int i = 0; i < e; i++) { float v = MathF.Exp(logits[baseOff + i] - max); weight[i] = v; sum += v; }
            bool logitSpace = _moe.Scoring == MoeScoring.SoftmaxLogitAdd;
            for (int i = 0; i < e; i++)
            {
                weight[i] /= sum;
                selection[i] = (logitSpace ? logits[baseOff + i] : weight[i]) + (_correctionBias?[i] ?? 0f);
            }
        }
        else if (_moe.SplitFeatureRouting)
        {
            // The router already summed the two sigmoids, so the input holds the scores themselves.
            for (int i = 0; i < e; i++)
            {
                weight[i] = logits[baseOff + i];
                selection[i] = weight[i] + (_correctionBias?[i] ?? 0f);
            }
        }
        else
        {
            for (int i = 0; i < e; i++)
            {
                float logit = logits[baseOff + i];
                weight[i] = 1f / (1f + MathF.Exp(-logit));
                // A selection-only bias moves which experts win, never their weights (HF noaux_tc, llama.cpp exp_probs_b).
                selection[i] = _moe.Scoring == MoeScoring.SigmoidLogitAdd
                    ? logit + _correctionBias![i]
                    : weight[i] + (_correctionBias?[i] ?? 0f);
            }
        }

        // Top-k by score (k is small; a partial selection scan is fine).
        float wsum = 0f;
        for (int kk = 0; kk < topK; kk++)
        {
            int best = -1;
            float bestVal = float.NegativeInfinity;
            for (int i = 0; i < e; i++)
            {
                bool already = false;
                for (int j = 0; j < kk; j++) if (pick[j] == i) { already = true; break; }
                if (already) continue;
                if (selection[i] > bestVal) { bestVal = selection[i]; best = i; }
            }
            pick[kk] = best;
            wsum += weight[best];
        }
        if (_moe.Scoring == MoeScoring.SoftmaxLogitAdd)
        {
            // The weights are a softmax over the chosen experts' own logits (llama.cpp SOFTMAX_WEIGHT), so they sum to 1 whatever NormTopKProb says.
            float pickedMax = float.NegativeInfinity;
            for (int kk = 0; kk < topK; kk++) pickedMax = MathF.Max(pickedMax, logits[baseOff + pick[kk]]);
            float pickedSum = 0f;
            for (int kk = 0; kk < topK; kk++)
            {
                float v = MathF.Exp(logits[baseOff + pick[kk]] - pickedMax);
                picked[kk] = v;
                pickedSum += v;
            }
            for (int kk = 0; kk < topK; kk++)
                picked[kk] = picked[kk] / pickedSum * (_routedScale is null ? _moe.RoutedScalingFactor : _routedScale[pick[kk]]);
            return;
        }
        // MaxClamp: the clamp only matters when every picked score underflows; above it the divisor is wsum itself. AddEpsilon (Ergo) always adds it.
        float denom = _moe.RenormConvention == RenormConvention.AddEpsilon ? wsum + _moe.RenormEpsilon : MathF.Max(wsum, 1e-20f);
        for (int kk = 0; kk < topK; kk++)
        {
            int ex = pick[kk];
            float wt = weight[ex];
            if (_moe.NormTopKProb) wt /= denom;
            // llama.cpp scales the routed weights by w_scale unconditionally (1.0 is a no-op for Qwen/Mixtral);
            // a learned per-expert scale replaces it.
            wt *= _routedScale is null ? _moe.RoutedScalingFactor : _routedScale[ex];
            picked[kk] = wt;
        }
    }

    /// <summary>Routed experts through the heterogeneous runtime. Plans on the CPU, gathers the routed rows expert-major, runs the
    /// F32 reference, then combines each expert's rows with the same weighted scatter-add the direct path uses.</summary>
    private void RunRoutedThroughRuntime(IBackend backend, Tensor x, int n, Tensor output, List<int>[] expertTokens,
        List<float>[] expertWeights)
    {
        int e = _moe.NumExperts;
        int h = _hidden;
        HostExpertCache cache = EnsureHostRuntime();

        // The planner counts (token, slot) pairs per expert, so one id per routed pair is enough.
        int pairs = 0;
        for (int ex = 0; ex < e; ex++) pairs += expertTokens[ex].Count;
        int[] ids = new int[pairs];
        int fill = 0;
        for (int ex = 0; ex < e; ex++)
            for (int j = 0; j < expertTokens[ex].Count; j++) ids[fill++] = ex;

        ExpertAssignment[] plan = new ExpertAssignment[e];
        int[] countScratch = new int[e];
        bool[] residentScratch = new bool[e];
        ExpertKey[] keyScratch = new ExpertKey[e];
        List<ExpertKey> misses = new(e);
        using ExpertLease lease = new();
        int distinct = ExpertScheduler.Plan(cache, ids, 0, 0, e, CpuOnlyPolicy, countScratch, residentScratch, keyScratch,
            plan, misses, lease);
        _lastPlan = plan;
        _lastPlanCount = distinct;

        // Expert-major gather: rows of each planned expert are contiguous, in the router's token order.
        float[] gathered = new float[pairs * h];
        ReadOnlySpan<float> xs = x.AsReadOnlySpan<float>();
        int offset = 0;
        for (int i = 0; i < distinct; i++)
        {
            List<int> tokens = expertTokens[plan[i].Key.Expert];
            for (int j = 0; j < tokens.Count; j++)
            {
                xs.Slice(tokens[j] * h, h).CopyTo(gathered.AsSpan(offset, h));
                offset += h;
            }
        }

        float[] expertOut = new float[gathered.Length];
        ExpertProgram program = HostExpertProgram(_moe.Activation);
        HeterogeneousExpertExecutor.Execute(program, plan.AsSpan(0, distinct), gathered, h, expertOut, ResolveHostWeights, device: null);

        // Combine exactly as the direct path: one weighted scatter-add per expert, rows in the router's token order.
        offset = 0;
        for (int i = 0; i < distinct; i++)
        {
            int ex = plan[i].Key.Expert;
            int rows = plan[i].Rows;
            Tensor rawOut = new(new TensorShape(1, rows, h), DType.F32);
            expertOut.AsSpan(offset, rows * h).CopyTo(rawOut.AsSpan<float>());
            Tensor expOut = NormExpertRows(backend, rawOut, ex);
            backend.ScatterAddRows(output, expOut, expertTokens[ex].ToArray(), expertWeights[ex].ToArray());
            expOut.Dispose();
            offset += rows * h;
        }
    }

    /// <summary>Plan of the last routed call through the heterogeneous runtime; for tests.</summary>
    internal ExpertAssignment[] LastPlanForTest() => _lastPlan is null ? [] : _lastPlan[.._lastPlanCount];

    /// <summary>Builds the host cache once: every expert is registered and made resident. Entries reference the layer's F32 tensors,
    /// so nothing is copied.</summary>
    private HostExpertCache EnsureHostRuntime()
    {
        if (_hostCache is not null) return _hostCache;
        int e = _moe.NumExperts;
        long elements = 0;
        for (int i = 0; i < e; i++)
        {
            RequireF32(_gateW[i]);
            RequireF32(_upW[i]);
            RequireF32(_downW[i]);
            elements += _gateW[i].ElementCount + _upW[i].ElementCount + _downW[i].ElementCount;
        }
        ExpertBank bank = new(0, e, ResolveExpert, 0);
        HostExpertCache cache = new(elements * sizeof(float), [bank]);
        ExpertKey[] keys = new ExpertKey[e];
        for (int i = 0; i < e; i++) keys[i] = bank.Key(i);
        cache.Acquire(keys).Dispose();
        _hostWeights = new F32ExpertWeights?[e];
        _hostCache = cache;
        return cache;
    }

    private ExpertWeights ResolveExpert(ExpertKey key) =>
        new(key, new ExpertMatrix(_gateW[key.Expert]), new ExpertMatrix(_downW[key.Expert]), new ExpertMatrix(_upW[key.Expert]));

    /// <summary>Device bytes one routed expert occupies in an expert cache. Unpacked experts only.</summary>
    internal long ExpertBytes => ResolveExpert(new ExpertKey(0, 0)).Bytes;

    private F32ExpertWeights ResolveHostWeights(ExpertKey key)
    {
        F32ExpertWeights? weights = _hostWeights![key.Expert];
        if (weights is null)
        {
            weights = new F32ExpertWeights(_hidden, _moe.MoeIntermediateSize, _gateW[key.Expert].AsReadOnlySpan<float>().ToArray(),
                _upW[key.Expert].AsReadOnlySpan<float>().ToArray(), _downW[key.Expert].AsReadOnlySpan<float>().ToArray()).Validated();
            _hostWeights[key.Expert] = weights;
        }
        return weights;
    }

    private static void RequireF32(Tensor t)
    {
        if (t.DType != DType.F32) throw new NotSupportedException("The host expert runtime needs F32 expert weights; dequantize the layer at load.");
    }

    /// <summary>DeepSeek-V3/Kimi-K2 node-limited (group-limited) routing (HF <c>noaux_tc</c>): sigmoid scores + per-expert correction bias form the SELECTION score; experts are partitioned into groups scored by the sum of their top-2 selection scores; only the top <c>ExpertGroupUsedCount</c> groups are eligible; the per-token top-k is taken over the kept groups; the routing WEIGHT is the raw sigmoid score (no bias), optionally renormalized, then scaled by <c>RoutedScalingFactor</c>.</summary>
    /// <param name="rowRouter">Named routers: the router index of each row, whose bias selects that row's experts. Null uses the gate's bias for every row.</param>
    private void RouteGroupLimited(float[] logits, int n, int e, int topK, List<int>[] expertTokens, List<float>[] expertWeights, int[]? rowRouter = null)
    {
        int nGroup = _moe.ExpertGroupCount;
        int topkGroup = _moe.ExpertGroupUsedCount;
        int perGroup = e / nGroup;
        float scale = _moe.RoutedScalingFactor;
        float[] sig = new float[e];        // raw sigmoid → the routing weight
        float[] choice = new float[e];     // sigmoid + this row's router's correction bias → the selection score
        float[] tmp = new float[e];        // choice, or minus infinity outside the kept groups (HF masked_fill(-inf): modeling_deepseek_v3.py, DeepSeek-V3 inference/model.py)
        float[] groupScore = new float[nGroup];
        bool[] groupKept = new bool[nGroup];
        int[] pick = new int[topK];
        int[]? picksAll = RouteTap is null ? null : new int[n * topK];
        for (int t = 0; t < n; t++)
        {
            long baseOff = (long)t * e;
            float[]? bias = _namedRouterBias is null ? _correctionBias : _namedRouterBias[rowRouter is null ? 0 : rowRouter[t]];
            for (int i = 0; i < e; i++)
            {
                float s = 1f / (1f + MathF.Exp(-logits[baseOff + i]));
                sig[i] = s;
                choice[i] = s + (bias is not null ? bias[i] : 0f);
            }
            // Group score = sum of the top-2 selection scores in the group.
            for (int g = 0; g < nGroup; g++)
            {
                int gb = g * perGroup;
                float top1 = float.NegativeInfinity, top2 = float.NegativeInfinity;
                for (int j = 0; j < perGroup; j++)
                {
                    float v = choice[gb + j];
                    if (v > top1) { top2 = top1; top1 = v; }
                    else if (v > top2) top2 = v;
                }
                groupScore[g] = top1 + top2;
                groupKept[g] = false;
            }
            // Keep the top `topkGroup` groups (ties → lower index, matching torch.topk).
            for (int kk = 0; kk < topkGroup; kk++)
            {
                int bestG = -1; float bestV = float.NegativeInfinity;
                for (int g = 0; g < nGroup; g++)
                {
                    if (groupKept[g]) continue;
                    if (groupScore[g] > bestV) { bestV = groupScore[g]; bestG = g; }
                }
                if (bestG >= 0) groupKept[bestG] = true;
            }
            for (int i = 0; i < e; i++) tmp[i] = groupKept[i / perGroup] ? choice[i] : float.NegativeInfinity;
            // Per-token top-k over the masked selection scores.
            float wsum = 0f;
            for (int kk = 0; kk < topK; kk++)
            {
                int best = -1; float bestVal = float.NegativeInfinity;
                for (int i = 0; i < e; i++)
                {
                    bool already = false;
                    for (int j = 0; j < kk; j++) if (pick[j] == i) { already = true; break; }
                    if (already) continue;
                    if (tmp[i] > bestVal) { bestVal = tmp[i]; best = i; }
                }
                if (ForcedPicks is not null) best = ForcedPicks[t * topK + kk];
                if (best < 0) throw new InvalidOperationException($"Group-limited routing found fewer than {topK} eligible experts for row {t}.");
                pick[kk] = best;
                if (picksAll is not null) picksAll[t * topK + kk] = best;
                wsum += sig[best];
            }
            for (int kk = 0; kk < topK; kk++)
            {
                int ex = pick[kk];
                float wt = sig[ex];
                if (_moe.NormTopKProb) wt /= wsum + 1e-20f;
                wt *= scale;
                expertTokens[ex].Add(t);
                expertWeights[ex].Add(wt);
            }
        }
        RouteTap?.Invoke(logits, picksAll!);
    }

    /// <summary>A per-expert F32 router vector read once to the host; refuses any other dtype or length, naming the tensor.</summary>
    private static float[] HostVector(Tensor t, int experts, string key)
    {
        if (t.DType != DType.F32) throw new InvalidDataException($"{key} must be F32; got {t.DType}.");
        if (t.ElementCount != experts) throw new InvalidDataException($"{key} has shape {t.Shape}; expected [{experts}] (one value per expert).");
        return HostCopy(t, experts);
    }

    private static unsafe float[] HostCopy(Tensor t, int count)
    {
        float[] r = new float[count];
        fixed (float* dst = r)
        {
            float* src = (float*)t.DataPointer;   // D2H sync on CUDA
            Buffer.MemoryCopy(src, dst, count * 4L, count * 4L);
        }
        return r;
    }

    /// <summary>One CPU runner call over a contiguous range of an expert's routed rows.</summary>
    internal readonly record struct HostChunk(int Assignment, int First, int Rows);
}

/// <summary>A device-routed MoE output before its combine: the per-slot expert rows, their routing weights and the optional shared-expert
/// row and gate logit. Disposing it frees all four.</summary>
public sealed record MoeCombineParts(Tensor SlotOut, Tensor TopkWeight, Tensor? Shared, Tensor? SharedGate, int TopK) : IDisposable
{
    public void Dispose()
    {
        SlotOut.Dispose();
        TopkWeight.Dispose();
        Shared?.Dispose();
        SharedGate?.Dispose();
    }
}
