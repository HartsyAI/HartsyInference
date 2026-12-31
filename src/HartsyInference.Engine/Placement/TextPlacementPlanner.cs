namespace HartsyInference.Engine.Placement;

/// <summary>How a text model's weights are placed on the devices it runs on.</summary>
public enum TextPlacementMode
{
    /// <summary>Choose the fastest placement that fits: one GPU, then a layer split across GPUs, then expert offload.</summary>
    Auto,

    /// <summary>Everything on the request's GPU; refuse when it does not fit.</summary>
    Gpu,

    /// <summary>Layers split across the GPUs, in proportion to their free memory.</summary>
    Split,

    /// <summary>Dense weights and the hottest routed experts on the GPU; the other experts run on the CPU. MoE models only.</summary>
    Offload,

    /// <summary>Host execution selected through the CPU backend.</summary>
    Cpu,
}

/// <summary>Spelling of <see cref="TextPlacementMode"/> on requests and settings.</summary>
public static class TextPlacementModes
{
    /// <summary>Parses <c>auto</c>, <c>gpu</c>, <c>split</c> or <c>offload</c>, any case; null or blank is <see cref="TextPlacementMode.Auto"/>.</summary>
    /// <exception cref="Core.Exceptions.HartsyInferenceException">Any other value.</exception>
    public static TextPlacementMode Parse(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        null or "" or "auto" => TextPlacementMode.Auto,
        "gpu" => TextPlacementMode.Gpu,
        "split" => TextPlacementMode.Split,
        "offload" => TextPlacementMode.Offload,
        _ => throw new Core.Exceptions.HartsyInferenceException(
            $"Placement '{value}' is not one of auto, gpu, split or offload."),
    };
}

/// <summary>The device memory a text model needs, read from its checkpoint header before anything is mapped.</summary>
/// <param name="DenseBytes">Device bytes of every weight except the routed experts, as the load keeps them (quantized
/// where the device reads the format, widened to F32 where it does not, duplicated where the load keeps a fused copy).</param>
/// <param name="ExpertBytes">Device bytes of the routed experts; zero for a dense model.</param>
/// <param name="LayerCount">Transformer layers, for a layer split.</param>
/// <param name="KvBytesPerToken">KV-cache bytes one token adds across every layer.</param>
/// <param name="ContextTokens">Tokens the KV cache is sized for.</param>
/// <param name="PrefillBytesPerToken">Activation bytes one prompt token holds during prefill, when the whole prompt runs as one pass
/// (the residual, the normalized input, the attention and FFN intermediates). Zero when unknown.</param>
public readonly record struct TextPlacementDemand(long DenseBytes, long ExpertBytes, int LayerCount, long KvBytesPerToken,
    int ContextTokens, long PrefillBytesPerToken = 0)
{
    /// <summary>Whether the model has routed experts to offload.</summary>
    public bool IsMoe => ExpertBytes > 0;

    /// <summary>KV-cache bytes for the whole context: the per-token rows and <see cref="KvFixedBytes"/>.</summary>
    public long KvBytes => KvBytesPerToken * ContextTokens + KvFixedBytes;

    /// <summary>Carried-state device bytes that stop growing past a bounded number of tokens (qwen4exp's hidden rows waiting for its
    /// indexer), already sized for <see cref="ContextTokens"/>.</summary>
    public long KvFixedBytes { get; init; }

    /// <summary>Prefill activation bytes at the full context. A prompt as long as the context runs in one prefill pass, and its
    /// activations are live on the device while the KV cache fills, so they count beside the cache rather than after it. A model
    /// that runs a long prompt in bounded passes holds at most <see cref="PrefillBytesBound"/>.</summary>
    public long PrefillBytes => checked(Math.Min(PrefillBytesPerToken * ContextTokens, PrefillBytesBound) + GroupedWorkspaceBytes);

    /// <summary>Temporary storage for the routed device kernels on a generic transformer.</summary>
    internal long GroupedWorkspaceBytes { get; init; }

    /// <summary>The most prefill activation bytes the model holds on the device whatever the prompt length, for a model whose prefill
    /// runs in passes of bounded size (qwen4exp). Unbounded by default.</summary>
    public long PrefillBytesBound { get; init; } = long.MaxValue;

    /// <summary>Maximum additional KV allocation while retaining a shortened prefix after decoding.</summary>
    internal long RetentionCopyBytes { get; init; }

    /// <summary>Prefill workspace has been released when the prefix is copied.</summary>
    internal long PeakScratchBytes => Math.Max(PrefillBytes, RetentionCopyBytes);

    /// <summary>Everything the model needs on one device.</summary>
    public long TotalBytes => checked(DenseBytes + ExpertBytes + KvBytes + PeakScratchBytes);

    /// <summary>Whether the CPU can run the routed experts in place: every expert tensor in a format the packed CPU kernels read,
    /// with widths that fit its blocks, and an expert activation the host runtime runs (<c>MoeFeedForward.HostRunsExpertActivation</c>).
    /// Offload needs it; the other placements do not.</summary>
    public bool ExpertsHostRunnable { get; init; } = true;

    /// <summary>Why <see cref="ExpertsHostRunnable"/> is false; null when it is true.</summary>
    public string? ExpertsHostReason { get; init; }

    /// <summary>Whether a layer split may spill each stage's routed experts that do not fit its device to the host (and on to
    /// storage through the memory map) instead of refusing the split — the qwen4exp trunk's per-stage expert offload.</summary>
    public bool SplitExpertOffload { get; init; }

    /// <summary>Optional CUDA conversions made lazily by matrix multiplication.</summary>
    internal WeightCastProfile? WeightCasts { get; init; }

    /// <summary>Weights by physical layer for a split whose loader consumes exact cuts.</summary>
    internal long[]? LayerBytes { get; init; }

    /// <summary>The generic stage loader needs per-block sizes that the checkpoint header did not provide.</summary>
    internal bool MissingLayerMap { get; init; }

    /// <summary>Weights assigned to the logits stage.</summary>
    internal long HeadBytes { get; init; }

    /// <summary>Explicit ratios for a byte-weighted layer split.</summary>
    internal IReadOnlyList<float>? Ratios { get; init; }

    /// <summary>Keep every stage in the supplied order for an explicit composite selector or engine placement.</summary>
    internal bool RequireAllDevices { get; init; }

    /// <summary>Only enabled for a loader with validated mapped expert reads.</summary>
    internal bool MappedExperts { get; init; }

    /// <summary>The offload executor can run every cold expert on the host, even with an empty GPU cache.</summary>
    internal bool SupportsEmptyExpertCache { get; init; }

    /// <summary>Physical room required by an eager resident loader, independent of a smaller user limit.</summary>
    internal (long Required, long Available)? ResidentAdmission { get; init; }

    /// <summary>Single-device Qwen4 cache fixed by the executor. Zero executes every routed expert on the host.</summary>
    internal long? FixedExpertCache { get; init; }

    /// <summary>Optional upper bound on the auto-sized expert cache.</summary>
    internal long? ExpertLimit { get; init; }

    /// <summary>All misses use the device-only executor, which does not depend on CPU expert kernels.</summary>
    internal bool DeviceExpertMisses { get; init; }

    /// <summary>Per-layer expert routing for the generic GGUF pipeline.</summary>
    internal RoutedExpertWindow ExpertWindow { get; init; }

    /// <summary>Additional peak device bytes for temporary expert uploads alongside a full cache.</summary>
    internal ExpertUploads Uploads { get; init; }

    /// <summary>Whether the loader implements layer placement.</summary>
    internal bool SingleDeviceOnly { get; init; }

}

/// <summary>One candidate device: its selector (<c>cuda:0</c>) and the bytes it has free now.</summary>
public readonly record struct TextPlacementDevice(string Device, long FreeBytes)
{
    /// <summary>Device-local allocations consume the host RAM budget on this device.</summary>
    internal bool SharesHostMemory { get; init; }

    /// <summary>Physical capacity for backends with a proportional workspace reserve.</summary>
    internal long TotalBytes { get; init; }
}

/// <summary>One stage's peak compared with the usable device budget. Required bytes include the workspace reserve.</summary>
public sealed record TextDeviceBudget(string Device, long RequiredBytes, long AvailableBytes, long ReserveBytes)
{
    /// <summary>Maximum lazy CUDA projection cache charged to this device, including any part already held.</summary>
    public long WeightCastBytes { get; init; }

    /// <summary>Temporary conversion storage above the standard workspace reserve when caching is disabled.</summary>
    public long ExtraCastWorkspaceBytes { get; init; }
}

/// <summary>One primary examined by Auto before the slot lock. The final placement uses fresh readings.</summary>
public sealed record TextPlacementCandidate(string Primary, string DeviceKey, TextPlacementMode Mode, bool Feasible,
    bool TelemetryMissing, long RequiredBytes, long AvailableBytes, string Reason)
{
    /// <summary>One budget per evaluated stage. A total alone can hide a shortage on one card.</summary>
    public IReadOnlyList<TextDeviceBudget>? DeviceBudgets { get; init; }

    /// <summary>Half-open layer ranges for the executor, in device order.</summary>
    public IReadOnlyList<LlmStagePlan>? Stages { get; init; }

    /// <summary>Incremental host peak when the loader has a host profile.</summary>
    public long? HostRequiredBytes { get; init; }

    /// <summary>Host room after applying this request's constraints, if known.</summary>
    public long? HostAvailableBytes { get; init; }

    /// <summary>Loader phase with the largest host requirement.</summary>
    public string? HostPeakPhase { get; init; }

    /// <summary>Projected system commit when the planner priced this resource.</summary>
    public long? CommitBytes { get; init; }

    /// <summary>Live system commit room, where reported.</summary>
    public long? CommitAvailableBytes { get; init; }

    /// <summary>Context used when sizing the candidate.</summary>
    public int? ContextTokens { get; init; }

    /// <summary>KV storage type used to price this request when known, such as F16 or F32.</summary>
    public string? KvCacheType { get; init; }

    /// <summary>True for a preview based on an assumed request.</summary>
    public bool AssumedContext { get; init; }

    /// <summary>True when the device and host allocations draw from a shared memory pool.</summary>
    public bool SharesHostMemory { get; init; }

    /// <summary>True when the device budget is an estimate without live telemetry.</summary>
    public bool DeviceBudgetEstimated { get; init; }

    // Copy only planning facts. A placement can itself contain earlier probes, requests and loader state.
    internal static TextPlacementCandidate Capture(string primary, TextPlacement plan) =>
        new(primary, plan.DeviceKey, plan.Mode, plan.Feasible, plan.TelemetryMissing,
            plan.RequiredBytes, plan.AvailableBytes, plan.Reason)
        {
            DeviceBudgets = plan.DeviceBudgets?.ToArray(),
            Stages = plan.Stages?.ToArray(),
            HostRequiredBytes = plan.HostRequiredBytes,
            HostAvailableBytes = plan.HostAvailableBytes,
            HostPeakPhase = plan.HostPeakPhase,
            CommitBytes = plan.CommitBytes > 0 || plan.CommitAvailableBytes.HasValue ? plan.CommitBytes : null,
            CommitAvailableBytes = plan.CommitAvailableBytes,
            ContextTokens = plan.ContextTokens,
            KvCacheType = plan.KvCacheType,
            AssumedContext = plan.AssumedContext,
            SharesHostMemory = plan.SharesHostMemory,
            DeviceBudgetEstimated = plan.DeviceBudgetEstimated,
        };
}

/// <summary>The planner's decision.</summary>
/// <param name="Mode">The placement chosen; never <see cref="TextPlacementMode.Auto"/>.</param>
/// <param name="Feasible">False when nothing the mode allows fits; <paramref name="Reason"/> says which account failed.</param>
/// <param name="Devices">The devices the model runs on: one, or the stages of a split in order.</param>
/// <param name="ExpertBudgetBytes">Device bytes the expert cache may hold under <see cref="TextPlacementMode.Offload"/>;
/// zero otherwise.</param>
/// <param name="RequiredBytes">Bytes the placement needs on its devices, reserve included.</param>
/// <param name="AvailableBytes">Free bytes on those devices when it was planned.</param>
/// <param name="Reason">One user-facing line: why this placement, or why none fits.</param>
public sealed record TextPlacement(TextPlacementMode Mode, bool Feasible, IReadOnlyList<string> Devices, long ExpertBudgetBytes,
    long RequiredBytes, long AvailableBytes, string Reason)
{
    /// <summary>Examined primaries in probe order, including any CPU fallback. A warm or resident fit can end the search early.</summary>
    public IReadOnlyList<TextPlacementCandidate> AutoCandidates { get; init; } = [];

    /// <summary>Why a failed upload was retried before any tokens were generated.</summary>
    public string? UploadRetryReason { get; init; }

    /// <summary>Effective CUDA weight cast retention. Null for a loader without a cast profile.</summary>
    public bool? CacheWeightCasts { get; init; }

    /// <summary>Extra scratch for the validated on-demand alternative. Null when retention is fixed.</summary>
    internal long? AutoCastWorkspace { get; init; }

    /// <summary>Reason the automatic GPU choice was rejected before CPU fallback.</summary>
    public string? AutoFallbackReason { get; init; }

    /// <summary>Own idle slot bytes credited provisionally. The loader takes a fresh reading after release.</summary>
    public long ReplaceableDeviceBytes { get; init; }

    /// <summary>Owned CPU allocations credited only until the live post-unload admission check.</summary>
    public long ReplaceableHostBytes { get; init; }

    /// <summary>F32 concatenations avoided by running separate projections on CPU.</summary>
    public long ProjectionCopyBytesAvoided { get; init; }

    /// <summary>Use separate projections instead of creating additional fused weights during load.</summary>
    public bool SkipProjectionFusion => ProjectionCopyBytesAvoided > 0;

    /// <summary>True when the host requirement includes the GPU allocations that use the same physical RAM.</summary>
    public bool SharesHostMemory { get; init; }

    /// <summary>The adapter lacks live heap telemetry. Other applications may have used part of this estimate.</summary>
    public bool DeviceBudgetEstimated { get; init; }

    /// <summary>Peak additional non-reclaimable host memory including headroom.</summary>
    public long? HostRequiredBytes { get; init; }

    /// <summary>Host budget when the placement was evaluated.</summary>
    public long? HostAvailableBytes { get; init; }

    /// <summary>Phase which determines the host requirement.</summary>
    public string? HostPeakPhase { get; init; }

    /// <summary>Resolved limits and ordered ratios applied at load, for validating a later request against the same slot.</summary>
    internal Planning.Memory.MemoryPolicy? AdmissionPolicy { get; init; }

    /// <summary>Fixed KV cache and prefill costs of a generic CUDA text pipeline.</summary>
    internal TransformerContext? Transformer { get; init; }

    /// <summary>F32 CPU transformer conversion and execution lifetimes, excluding the fixed KV cache.</summary>
    internal CpuTransformerProfile? CpuTransformer { get; init; }

    /// <summary>Immutable loader facts reused after construction without reopening the checkpoint.</summary>
    internal HybridMemoryProfile? Hybrid { get; init; }

    /// <summary>Whether the loader has room to promote the optional token table to the first stage.</summary>
    internal bool AllowQwen4DeviceEmbedding { get; init; }

    /// <summary>Maximum workspace for a bounded pass on each Qwen4 stage, before the device reserve.</summary>
    internal long Qwen4PrefillBytes { get; init; }

    /// <summary>Activation cost per row before the full-context scratch cap.</summary>
    internal long Qwen4PrefillBytesPerToken { get; init; }

    /// <summary>Incremental demand for the on-demand GGUF route, excluding already loaded conversion buffers.</summary>
    internal (long Window, long Commit)? Qwen4MappedRun { get; init; }

    /// <summary>Host allowance for mapped reads and execution scratch already included in the forecast.
    /// The OS determines how much file data stays resident.</summary>
    public long? MappedRunHostBytes => Qwen4MappedRun?.Window;

    /// <summary>Per-token scratch allowance from the same header as the loaded hybrid weights.</summary>
    internal long HybridPrefillBytesPerToken { get; init; }

    /// <summary>Prompt including template and known media tokens. Null when a default was assumed.</summary>
    public int? PromptTokens { get; init; }

    /// <summary>Requested completion budget. Null when no request was supplied.</summary>
    public int? MaxNewTokens { get; init; }

    /// <summary>Sequence length charged to the placement.</summary>
    public int? ContextTokens { get; init; }

    /// <summary>KV storage type used to price this request when known, such as F16 or F32.</summary>
    public string? KvCacheType { get; init; }

    /// <summary>KV storage seen after the most recent run on the loaded hybrid, if any.</summary>
    public string? CurrentKvCacheType { get; init; }

    /// <summary>Actual capacity after that run. Early termination can leave it below the forecast.</summary>
    public int? CurrentKvCapacityTokens { get; init; }

    /// <summary>Whether the forecast used a default context.</summary>
    public bool AssumedContext { get; init; }

    /// <summary>A required memory reading was unavailable.</summary>
    public bool TelemetryMissing { get; init; }

    /// <summary>Whether sustained reads from storage are expected.</summary>
    public bool StorageBacked { get; init; }

    /// <summary>Peak committed bytes on systems with commit telemetry, including charged graphics allocations.</summary>
    public long CommitBytes { get; init; }

    /// <summary>Remaining system commit, when the operating system reports it.</summary>
    public long? CommitAvailableBytes { get; init; }

    /// <summary>Device requirements per stage including the reserve.</summary>
    internal long StageReserve { get; init; }

    /// <summary>Qwen4 layer and cache decisions passed to its specialized executor.</summary>
    internal Qwen4StagePlacement? Qwen4Stages { get; init; }

    /// <summary>Whether an attached Qwen4 cache can admit a whole expert from its own layers, including on reuse.</summary>
    internal bool? CanPrefetchExperts { get; init; }

    /// <summary>Smallest complete expert the mapped Qwen4 cache can prefetch.</summary>
    internal long? Qwen4PrefetchFloorBytes { get; init; }

    /// <summary>A construction-time cache size must survive changes to the process knob.</summary>
    internal bool Qwen4FixedCache { get; init; }

    /// <summary>A required prefetch executor was unavailable, distinct from an insufficient memory budget.</summary>
    internal bool PrefetchRejected { get; init; }

    /// <summary>Whether expert misses may execute on the CPU.</summary>
    public bool CpuExperts { get; init; }

    /// <summary>Exact layer ranges selected for the stage loader.</summary>
    public IReadOnlyList<LlmStagePlan>? Stages { get; init; }

    /// <summary>Device peaks in execution order, including the fixed reserve on each GPU.</summary>
    public IReadOnlyList<TextDeviceBudget>? DeviceBudgets { get; init; }

    /// <summary>Additional device bytes reserved at peak for expert uploads that bypass the resident cache.</summary>
    public long ExpertUploadBytes { get; init; }

    /// <summary>Maximum bytes for host copies of missed experts.</summary>
    public long? ExpertHostBudgetBytes { get; init; }

    /// <summary>The device key a split loads under (<c>cuda:0+cuda:1</c>); the single device otherwise.</summary>
    public string DeviceKey => string.Join('+', Devices);
}

/// <summary>
/// Decides where a text model runs before any weight is uploaded. In <see cref="TextPlacementMode.Auto"/> it takes the first of:
/// everything on the primary GPU; a layer split across a usable subset of candidate GPUs; expert offload on the primary GPU (MoE models only).
/// Faster placements come first. A forced mode is checked alone and refused when it does not fit, so a request never runs out of
/// memory partway through loading.
/// </summary>
/// <remarks>Each device keeps <see cref="ReserveBytes"/> free for activations, workspaces and dequantized casts, the same order as
/// the layer-split planner's reserve. Expert offload also needs the experts it leaves on the host to stay readable, which a memory
/// map provides from the page cache, so host RAM is checked against the experts the device does not hold.</remarks>
public static class TextPlacementPlanner
{
    /// <summary>Device bytes held back on every device the model uses.</summary>
    public const long ReserveBytes = 1536L << 20;

    /// <summary>Fewest tokens a plan sizes the KV cache for: a loaded model serves later, longer requests than the one that loaded
    /// it.</summary>
    public const int MinContextTokens = 8192;

    /// <summary>Smallest expert cache worth offloading into: below this nearly every expert runs on the CPU.</summary>
    public const long MinExpertBudgetBytes = 512L << 20;

    /// <summary>Plans a placement.</summary>
    /// <param name="demand">What the model needs.</param>
    /// <param name="devices">Candidate GPUs; the first is the request's primary device.</param>
    /// <param name="hostFreeBytes">Free host RAM; null when unknown, which skips the host check.</param>
    /// <param name="mode">The requested mode.</param>
    public static TextPlacement Plan(TextPlacementDemand demand, IReadOnlyList<TextPlacementDevice> devices, long? hostFreeBytes,
        TextPlacementMode mode)
    {
        ArgumentNullException.ThrowIfNull(devices);
        if (devices.Count == 0) throw new ArgumentException("At least one device is required.", nameof(devices));
        TextPlacementDevice primary = devices[0];

        if (mode == TextPlacementMode.Auto && (demand.RequireAllDevices || demand.Ratios is not null))
            mode = TextPlacementMode.Split;
        if (mode == TextPlacementMode.Offload || demand.FixedExpertCache.HasValue) return OnDevice(Offload(demand, primary, hostFreeBytes));
        TextPlacement single = OnDevice(Single(demand, primary));
        if (mode == TextPlacementMode.Gpu || (mode == TextPlacementMode.Auto && single.Feasible)) return single;

        TextPlacement split = Split(demand, devices);
        if (mode == TextPlacementMode.Split)
        {
            if (demand.SingleDeviceOnly || demand.MissingLayerMap || demand.LayerCount < devices.Count || demand.Ratios is not null)
                return split;
            // A split the resident weights do not fit still runs when each stage's experts can spill to the host.
            return split.Feasible || !demand.SplitExpertOffload ? split : SplitOffload(demand, devices, hostFreeBytes);
        }
        if (mode == TextPlacementMode.Auto && split.Feasible && devices.Count > 1) return split;

        if (demand.SplitExpertOffload && !demand.SingleDeviceOnly && !demand.MissingLayerMap
            && devices.Count > 1 && devices.Count <= demand.LayerCount)
        {
            TextPlacement splitOffload = SplitOffload(demand, devices, hostFreeBytes);
            if (mode == TextPlacementMode.Auto && splitOffload.Feasible) return splitOffload;
        }

        TextPlacement offload = OnDevice(Offload(demand, primary, hostFreeBytes));
        // Auto fell through to offload: say why the faster placements did not fit, so the reason names what would change it.
        if (offload.Feasible) return offload with { Reason = $"{offload.Reason} One GPU: {single.Reason} Split: {split.Reason}" };

        // Keep the measured bottleneck when the model has no expert runtime to fall back to.
        TextPlacement failure = demand.IsMoe ? offload : single;
        if (split.Stages is not null && split.RequiredBytes - split.AvailableBytes < failure.RequiredBytes - failure.AvailableBytes)
            failure = split;
        return failure with
        {
            Reason = $"No placement fits. One GPU: {single.Reason} Split: {split.Reason} Offload: {offload.Reason}",
        };
    }

    private static TextPlacement OnDevice(TextPlacement plan) => plan with
    {
        DeviceBudgets = [new TextDeviceBudget(plan.Devices[0], plan.RequiredBytes, plan.AvailableBytes, ReserveBytes)],
    };

    private static TextPlacement Single(TextPlacementDemand demand, TextPlacementDevice device)
    {
        if (demand.ResidentAdmission is { } resident && resident.Required > resident.Available)
            return new TextPlacement(TextPlacementMode.Gpu, false, [device.Device], 0, resident.Required, resident.Available,
                $"Resident upload on {device.Device} needs {Gb(resident.Required)} including device headroom. "
                    + $"{Gb(resident.Available)} available. Free {Gb(resident.Required - resident.Available)}.");
        long need = demand.TotalBytes + ReserveBytes;
        bool fits = need <= device.FreeBytes;
        string reason = fits
            ? $"Fits {device.Device}: needs {Gb(need)} of {Gb(device.FreeBytes)} free."
            : $"{device.Device} has {Gb(device.FreeBytes)} free; the model needs {Gb(need)}. Increase the available budget by {Gb(need - device.FreeBytes)}.";
        return new TextPlacement(TextPlacementMode.Gpu, fits, [device.Device], 0, need, device.FreeBytes, reason);
    }

    /// <summary>The longest contiguous prefix a chain of middle stages can consume, always leaving the head a layer.</summary>
    private sealed record Prefix(int End, int DeviceIndex, Prefix? Previous);

    /// <summary>Prefer fewer transfers. Keep the primary fixed and consider each allowed secondary for the output head.
    /// Middle stages retain their preference order. For each stage count a longer prefix dominates a shorter one:
    /// every later interval costs no more when it starts further on. The byte planner still chooses the actual cuts.</summary>
    private static IReadOnlyList<TextPlacementDevice> SelectDevices(IReadOnlyList<TextPlacementDevice> devices,
        long[] layers, long head, long reserve, long perLayer, StageRetention retention)
    {
        long[] prefix = new long[layers.Length + 1];
        for (int i = 0; i < layers.Length; i++)
            prefix[i + 1] = checked(prefix[i] + layers[i] + perLayer);

        int Advance(int start, int device)
        {
            long room = Math.Max(0, devices[device].FreeBytes - reserve);
            int low = start, high = layers.Length - 1;
            while (low < high)
            {
                int mid = low + (high - low + 1) / 2;
                if (retention.Interval(prefix, start, mid) <= room) low = mid;
                else high = mid - 1;
            }
            return low;
        }

        int first = Advance(0, 0);
        int limit = Math.Min(layers.Length, devices.Count);
        int[]? best = null;
        for (int last = 1; first > 0 && last < devices.Count; last++)
        {
            long tail = devices[last].FreeBytes - reserve;
            if (tail < head || tail - head < retention.Interval(prefix, layers.Length - 1, layers.Length)) continue;
            Prefix?[] paths = new Prefix?[limit];
            paths[1] = new Prefix(first, 0, null);
            for (int middle = 1; middle < devices.Count && limit > 2; middle++)
            {
                if (middle == last) continue;
                // Descending order prevents selecting the same device twice.
                for (int count = Math.Min(middle, limit - 2); count >= 1; count--)
                {
                    if (paths[count] is not Prefix path) continue;
                    int end = Advance(path.End, middle);
                    if (end > path.End && end > (paths[count + 1]?.End ?? 0))
                        paths[count + 1] = new Prefix(end, middle, path);
                }
            }
            for (int count = 1; count < limit; count++)
            {
                if (paths[count] is not Prefix path || retention.Interval(prefix, path.End, layers.Length) > tail - head) continue;
                int[] selection = new int[count + 1];
                selection[^1] = last;
                for (int i = count - 1; i >= 0; i--, path = path.Previous!)
                    selection[i] = path.DeviceIndex;
                if (best is null || selection.Length < best.Length || selection.AsSpan().SequenceCompareTo(best) < 0)
                {
                    best = selection;
                    limit = selection.Length;
                }
                break;
            }
            if (limit == 2) break;
        }
        if (best is not null) return best.Select(index => devices[index]).ToArray();
        // A failed search should still explain which device is short, even when there are more GPUs than layers.
        return devices.Count <= limit ? devices : devices.Take(1)
            .Concat(devices.Skip(1).OrderByDescending(static gpu => gpu.FreeBytes).Take(limit - 1)).ToArray();
    }

    /// <summary>Charge each physical stage for its layers and KV rows, a full prefill and the fixed workspace reserve.</summary>
    private static TextPlacement Split(TextPlacementDemand demand, IReadOnlyList<TextPlacementDevice> devices)
    {
        string[] names = [.. devices.Select(static d => d.Device)];
        long free = devices.Sum(static d => d.FreeBytes);
        long need = demand.TotalBytes + ReserveBytes * devices.Count;
        if (demand.MissingLayerMap || demand.LayerBytes is null && demand.RetentionCopyBytes > 0)
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, need, free,
                "The checkpoint header has no complete layer map for a safe split.");
        if (demand.SingleDeviceOnly)
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, need, free, "This loader has no layer split.");
        if (devices.Count < 2)
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, need, free, "A split needs at least two GPUs.");
        if (demand.Ratios is not null && demand.Ratios.Count != devices.Count)
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, need, free, "A split requires one ratio per device.");
        bool choose = !demand.RequireAllDevices && demand.Ratios is null && demand.LayerBytes is not null;
        if (demand.LayerCount < 2 || (!choose && demand.LayerCount < devices.Count))
        {
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, need, free,
                $"The model has {demand.LayerCount} layers, fewer than the {devices.Count} GPUs.");
        }
        if (demand.LayerBytes is { } layers)
        {
            if (names.Distinct(StringComparer.OrdinalIgnoreCase).Count() != names.Length)
                return new TextPlacement(TextPlacementMode.Split, false, names, 0, need, free,
                    "A split requires distinct GPUs. A repeated device cannot supply its memory twice.");
            if (layers.Length != demand.LayerCount)
                throw new ArgumentException("A split requires a weight size for every layer.", nameof(demand));
            long reserve = checked(ReserveBytes + demand.PrefillBytes + demand.KvFixedBytes);
            long kv = checked(demand.KvBytesPerToken * demand.ContextTokens);
            long perLayer = checked(kv + layers.Length - 1) / layers.Length;
            StageRetention retention = StageRetention.For(demand.RetentionCopyBytes, demand.PrefillBytes, layers.Length);
            if (choose && devices.Count > 2)
            {
                devices = SelectDevices(devices, layers, demand.HeadBytes, reserve, perLayer, retention);
                names = [.. devices.Select(static d => d.Device)];
            }
            SplitPlan exact = ByteWeightedSplitPlanner.Plan(names, devices.Select(static d => d.FreeBytes).ToArray(),
                layers, demand.HeadBytes, reserve, perLayer, demand.Ratios, retention);
            TextDeviceBudget[] budgets = [.. exact.Stages.Select((stage, index) => new TextDeviceBudget(stage.Device,
                checked(stage.RequiredBytes + reserve), devices[index].FreeBytes, ReserveBytes))];
            TextDeviceBudget limiting = budgets.MaxBy(static b => b.RequiredBytes - b.AvailableBytes)!;
            bool exactFits = limiting.RequiredBytes <= limiting.AvailableBytes;
            SplitStage peak = exact.Stages[Array.IndexOf(budgets, limiting)];
            string phase = retention.Extra(peak.EndLayer - peak.StartLayer) > 0 ? "Prefix retention" : "Prefill";
            string exactReason = exactFits ? $"Split across {string.Join(" and ", names)}. Every stage fits including prefill."
                : $"{phase} on {limiting.Device} needs {Gb(limiting.RequiredBytes)}, {Gb(limiting.AvailableBytes)} available. "
                    + $"Free {Gb(limiting.RequiredBytes - limiting.AvailableBytes)}.";
            return new TextPlacement(TextPlacementMode.Split, exactFits, names, 0, limiting.RequiredBytes, limiting.AvailableBytes, exactReason)
            {
                StageReserve = reserve,
                DeviceBudgets = budgets,
                Stages = exact.Stages.Select(static s => new LlmStagePlan(s.Device, s.StartLayer, s.EndLayer)).ToArray(),
            };
        }
        // Every stage runs the whole prompt's prefill on its own device, so each device must hold its share of the weights and KV
        // cache plus a full prefill and its reserve. The share is proportional to free memory, as the layer split is. An aggregate
        // check alone would accept two cards whose sum covers the weights and one prefill, then run out of memory in prefill.
        if (free <= 0)
        {
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, need, free, "The GPUs report no free memory.");
        }
        long shared = demand.DenseBytes + demand.ExpertBytes + demand.KvBytes;
        // The stage with the least room left decides the split; its own need and free are what the placement reports.
        TextPlacementDevice worst = devices[0];
        List<TextDeviceBudget> estimates = new(devices.Count);
        long worstNeed = 0, worstMargin = long.MinValue;
        foreach (TextPlacementDevice d in devices)
        {
            long stage = (long)(shared * (d.FreeBytes / (double)free)) + demand.PrefillBytes + ReserveBytes;
            estimates.Add(new TextDeviceBudget(d.Device, stage, d.FreeBytes, ReserveBytes));
            if (stage - d.FreeBytes <= worstMargin) continue;
            worst = d;
            worstNeed = stage;
            worstMargin = stage - d.FreeBytes;
        }
        bool fits = worstMargin <= 0;
        string reason = fits
            ? $"Split across {string.Join(" and ", names)}: each stage fits its share, prefill included."
            : $"{worst.Device} has {Gb(worst.FreeBytes)} free; its share of the split plus the prefill needs {Gb(worstNeed)}.";
        return new TextPlacement(TextPlacementMode.Split, fits, names, 0, worstNeed, worst.FreeBytes, reason)
        {
            DeviceBudgets = estimates,
        };
    }

    /// <summary>A layer split whose stages keep only their dense weights resident: each stage's routed experts fill the VRAM its
    /// dense share leaves (<paramref name="hostFreeBytes"/> is not a refusal — experts past every cache run on the host from the
    /// memory-mapped checkpoint, page cache first, then storage). Feasible when every stage's dense share plus prefill and reserve
    /// fits and the caches together hold at least <see cref="MinExpertBudgetBytes"/>; the reason names each device's expert budget
    /// and the host/SSD share.</summary>
    private static TextPlacement SplitOffload(TextPlacementDemand demand, IReadOnlyList<TextPlacementDevice> devices, long? hostFreeBytes)
    {
        string[] names = [.. devices.Select(static d => d.Device)];
        long free = devices.Sum(static d => d.FreeBytes);
        if (devices.Count < 2)
        {
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, 0, free, "A split needs at least two GPUs.");
        }
        if (!demand.ExpertsHostRunnable)
        {
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, 0, free,
                $"Split expert offload runs missed experts on the CPU, and {demand.ExpertsHostReason}");
        }
        if (free <= 0)
        {
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, 0, free, "The GPUs report no free memory.");
        }
        // Each stage is charged its free-memory share of the dense weights and KV cache, a full prefill and its reserve — the
        // same accounting Split uses, minus the routed experts, which are the spillable part.
        long shared = demand.DenseBytes + demand.KvBytes;
        long[] budgets = new long[devices.Count];
        TextDeviceBudget[] estimates = new TextDeviceBudget[devices.Count];
        long totalBudget = 0;
        bool denseFits = true;
        string? denseMiss = null;
        for (int s = 0; s < devices.Count; s++)
        {
            TextPlacementDevice d = devices[s];
            long stageNeed = (long)(shared * (d.FreeBytes / (double)free)) + demand.PrefillBytes + ReserveBytes;
            if (stageNeed > d.FreeBytes)
            {
                denseFits = false;
                denseMiss ??= $"{d.Device} has {Gb(d.FreeBytes)} free; its share of the split plus the prefill needs {Gb(stageNeed)}.";
            }
            long stageExpertDemand = (long)(demand.ExpertBytes * (d.FreeBytes / (double)free));
            budgets[s] = Math.Max(0, Math.Min(d.FreeBytes - stageNeed, stageExpertDemand));
            estimates[s] = new TextDeviceBudget(d.Device, stageNeed + budgets[s], d.FreeBytes, ReserveBytes);
            totalBudget += budgets[s];
        }
        if (!denseFits)
        {
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, 0, free, denseMiss!)
            {
                DeviceBudgets = estimates,
            };
        }
        if (totalBudget < MinExpertBudgetBytes)
        {
            return new TextPlacement(TextPlacementMode.Split, false, names, 0, MinExpertBudgetBytes, free,
                $"The dense split leaves {Gb(totalBudget)} of expert cache across {names.Length} GPUs, under the "
                + $"{Gb(MinExpertBudgetBytes)} minimum; the routed experts would all run on the CPU.")
            {
                DeviceBudgets = estimates,
            };
        }
        long hostExperts = demand.ExpertBytes - totalBudget;
        string host = hostExperts <= 0
            ? "every expert cached on the GPUs"
            : hostFreeBytes is long hostFree && hostExperts > hostFree
                ? $"{Gb(hostExperts)} of experts stay on the host, past the {Gb(hostFree)} of free RAM — streamed from storage"
                : $"{Gb(hostExperts)} of experts stay on the host";
        string perDevice = string.Join(", ", devices.Select((d, s) => $"{d.Device} caches {Gb(budgets[s])}"));
        return new TextPlacement(TextPlacementMode.Split, true, names, 0, shared + totalBudget, free,
            $"Split across {string.Join(" and ", names)} with per-stage expert offload: {perDevice}; {host}.")
        {
            DeviceBudgets = estimates,
            CpuExperts = true,
            StorageBacked = hostFreeBytes is long ram && hostExperts > ram,
        };
    }

    private static TextPlacement Offload(TextPlacementDemand demand, TextPlacementDevice device, long? hostFreeBytes)
    {
        long fixedNeed = checked(demand.DenseBytes + demand.KvBytes + demand.PeakScratchBytes + ReserveBytes);
        if (!demand.IsMoe)
        {
            return new TextPlacement(TextPlacementMode.Offload, false, [device.Device], 0, fixedNeed, device.FreeBytes,
                "Expert offload needs a mixture-of-experts model; this one is dense.");
        }
        if (!demand.ExpertsHostRunnable && !demand.DeviceExpertMisses)
        {
            return new TextPlacement(TextPlacementMode.Offload, false, [device.Device], 0, fixedNeed, device.FreeBytes,
                $"Expert offload runs missed experts on the CPU, and {demand.ExpertsHostReason}");
        }
        // A stream of distinct misses can arrive with a full cache. An expert already in the cache needs no second copy.
        long room = device.FreeBytes - fixedNeed;
        // Temporary expert uploads happen before retention. A larger copy already covers the
        // difference between the two phases, including when sizing the largest feasible cache.
        long extra = demand.PeakScratchBytes - demand.PrefillBytes;
        ExpertUploads window = demand.Uploads with
        {
            PrefillSlack = checked(demand.Uploads.PrefillSlack + extra),
            DecodeSlack = checked(demand.Uploads.DecodeSlack + extra),
        };
        long cacheRoom = window.CacheRoom(room, demand.ExpertBytes);
        long budget = demand.FixedExpertCache ?? Math.Min(cacheRoom, Math.Min(demand.ExpertBytes, demand.ExpertLimit ?? long.MaxValue));
        long minimum = demand.SupportsEmptyExpertCache && demand.ExpertsHostRunnable ? 0 : MinExpertBudgetBytes;
        if (!demand.FixedExpertCache.HasValue && budget < minimum)
        {
            long uploads = window.Peak(Math.Max(0, demand.ExpertBytes - minimum));
            if (minimum == 0)
            {
                long hostOnly = checked(fixedNeed + uploads);
                return new TextPlacement(TextPlacementMode.Offload, false, [device.Device], 0, hostOnly, device.FreeBytes,
                    $"Offload on {device.Device} needs {Gb(hostOnly)} even with all experts on the CPU. "
                        + $"{Gb(device.FreeBytes)} available. Free {Gb(hostOnly - device.FreeBytes)}.") { ExpertUploadBytes = uploads };
            }
            long required = checked(fixedNeed + MinExpertBudgetBytes + uploads);
            string reason = demand.ExpertLimit < MinExpertBudgetBytes
                ? $"Expert cache limit is below the {Gb(MinExpertBudgetBytes)} minimum."
                : $"{device.Device} has {Gb(device.FreeBytes)} free. Offload needs {Gb(required)} including at least {Gb(MinExpertBudgetBytes)} for experts"
                    + (uploads == 0 ? "." : $" and {Gb(uploads)} for temporary uploads.")
                    + (required > device.FreeBytes ? $" Free {Gb(required - device.FreeBytes)}." : "");
            return new TextPlacement(TextPlacementMode.Offload, false, [device.Device], 0, required,
                device.FreeBytes, reason) { ExpertUploadBytes = uploads };
        }
        long hostExperts = Math.Max(0, demand.ExpertBytes - budget);
        long upload = window.Peak(hostExperts);
        long peak = checked(fixedNeed + budget + upload);
        if (peak > device.FreeBytes)
            return new TextPlacement(TextPlacementMode.Offload, false, [device.Device], budget, peak, device.FreeBytes,
                $"Offload with a fixed {Gb(budget)} expert cache needs {Gb(peak)} on {device.Device}. "
                + $"{Gb(device.FreeBytes)} available. Free {Gb(peak - device.FreeBytes)} or unset vram.qwen4ExpertCacheMb.")
                { ExpertUploadBytes = upload };
        if (!demand.MappedExperts && hostFreeBytes is long host && hostExperts > host)
        {
            return new TextPlacement(TextPlacementMode.Offload, false, [device.Device], budget, peak, device.FreeBytes,
                $"The {Gb(hostExperts)} of experts left on the CPU do not fit the {Gb(host)} of free host RAM.");
        }
        bool storage = hostFreeBytes is long free && hostExperts > free;
        string experts = budget == 0 ? "every routed expert runs on the CPU" : budget >= demand.ExpertBytes
            ? $"every expert ({Gb(budget)}) cached there"
            : $"{(double)budget / demand.ExpertBytes:P0} of the experts ({Gb(budget)}) cached there, the rest run on the CPU";
        return new TextPlacement(TextPlacementMode.Offload, true, [device.Device], budget, peak, device.FreeBytes,
            $"Offload on {device.Device}: dense weights and KV cache on the GPU, {experts}."
            + (storage ? " Cold experts stream from storage and may slow generation." : ""))
        {
            StorageBacked = storage,
            ExpertUploadBytes = upload,
            CpuExperts = !demand.DeviceExpertMisses,
        };
    }

    private static string Gb(long bytes) => bytes switch
    {
        < (1L << 20) => $"{bytes} bytes",
        < (1L << 30) => FormattableString.Invariant($"{bytes / (double)(1L << 20):0.00} MiB"),
        _ => FormattableString.Invariant($"{bytes / (double)(1L << 30):0.00} GiB"),
    };
}
