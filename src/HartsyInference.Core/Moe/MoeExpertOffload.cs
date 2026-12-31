using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe.Residency;

namespace HartsyInference.Core.Moe;

/// <summary>Running totals of where a model's routed experts ran.</summary>
/// <param name="ResidentRows">Routed (token, slot) pairs served by an expert resident in the device cache.</param>
/// <param name="StreamedRows">Pairs served on the device by an expert uploaded for that call: a miss copied for one large batch (a
/// prefill), and, on an offload with no host runner, a miss admitted into the cache just before it ran.</param>
/// <param name="HostRows">Pairs served on the CPU.</param>
/// <param name="Admitted">Experts queued for upload into the cache after a miss.</param>
public readonly record struct MoeOffloadStats(long ResidentRows, long StreamedRows, long HostRows, long Admitted)
{
    /// <summary>Large batches (prefill passes) a layer would have run as one grouped device call but ran on the host-routed loop, because the
    /// device had no room for the experts it would upload.</summary>
    public long GroupedDeclines { get; init; }

    /// <summary>Distinct experts served by a copy uploaded for one call (a miss that ran on the device without entering the cache), counted per
    /// layer and call. This is the miss count the cache's own <see cref="ExpertCacheStats.Misses"/> never sees: the planner does not upload.</summary>
    public long StreamedExperts { get; init; }

    /// <summary>Bytes those per-call copies hold.</summary>
    public long StreamedBytes { get; init; }

    /// <summary>Host time spent inside the calls that served per-call uploads, in ticks of <see cref="System.Diagnostics.Stopwatch"/>: the time the
    /// calling thread waited for the copies (reading a mapped file included), not device time.</summary>
    public long StreamedWaitTicks { get; init; }

    /// <summary>Share of routed pairs served from the device cache.</summary>
    public double ResidentShare => ResidentRows + StreamedRows + HostRows == 0 ? 0 : (double)ResidentRows / (ResidentRows + StreamedRows + HostRows);

    /// <summary>Share of routed pairs that ran on the device, from the cache or streamed for a large batch.</summary>
    public double DeviceShare => ResidentRows + StreamedRows + HostRows == 0 ? 0 : (double)(ResidentRows + StreamedRows) / (ResidentRows + StreamedRows + HostRows);
}

/// <summary>
/// Expert offload for one model: a device cache holds as many routed experts as its budget allows, and the rest run elsewhere.
/// An expert the cache holds runs on the device; a miss runs on the CPU through <see cref="Host"/>, or, when it serves at least
/// <see cref="StreamRowThreshold"/> rows in one call (a prefill), on the device from a copy uploaded for that call, since moving its
/// weights once costs less than computing that many rows on the CPU. With no host runner every miss runs on the device that way,
/// for experts the CPU kernels cannot read.
/// </summary>
/// <remarks>
/// <para><b>Admission.</b> After a layer runs, its misses may be queued for upload so later steps find them resident; with no host
/// runner they are admitted before the layer runs them instead (<see cref="AdmitNow"/>), since each miss is uploaded anyway. Misses fill
/// free room first, as many as fit without evicting anything (at most <see cref="MaxFillsPerLayer"/>). Beyond that a miss may
/// displace a resident expert only when its recent use (<see cref="DecayedLfuHysteresisPolicy"/>, the same scores that choose
/// eviction victims) reaches <see cref="AdmitMinScore"/>, and at most <see cref="MaxSwapsPerLayer"/> per layer per step, so a full
/// cache does not churn its upload ring on every token. Uploads run on the cache's upload stream; the
/// next step's plan waits only for the experts it uses.</para>
/// <para><b>Model contract.</b> A MoE block registers each layer's experts with <see cref="RegisterLayer"/>, plans each forward with
/// <see cref="ExpertScheduler.Plan"/> against <see cref="Cache"/> and <see cref="Policy"/>, and reports with
/// <see cref="Record"/> and <see cref="AfterLayer"/>, or, with no host runner, admits with <see cref="AdmitNow"/> before running the
/// misses and pins them with a second lease. The weights a layer registers must be the tensors its device path projects
/// with, so a resident expert's device copy is the one the projection finds.</para>
/// </remarks>
public sealed class MoeExpertOffload : IDisposable
{
    private readonly DecayedLfuHysteresisPolicy? _scores;
    private readonly IDisposable? _owned;
    private readonly List<ExpertKey> _admit = [];
    private readonly Dictionary<int, Func<ExpertKey, ExpertWeights>> _layers = [];
    private readonly Dictionary<int, long> _expertBytes = [];
    private long _residentRows, _streamedRows, _hostRows, _admitted, _groupedDeclines, _streamedExperts, _streamedBytes, _streamedWaitTicks;
    private int _disposed;

    /// <summary>Creates the offload over <paramref name="cache"/>, which must not have been used yet.</summary>
    /// <param name="cache">The device expert cache; its budget is the offload's expert budget.</param>
    /// <param name="host">Runs experts on the CPU; null runs every miss on the device from a copy uploaded for that call.</param>
    /// <param name="scores">The eviction policy, attached to <paramref name="cache"/>; a <see cref="DecayedLfuHysteresisPolicy"/>'s recent-use scores
    /// are also what the admission rule reads.</param>
    /// <param name="owned">Disposed with the offload after the cache, for whatever else the caller built for it.</param>
    public MoeExpertOffload(ExpertCacheBase cache, IExpertHostRunner? host, IRankedResidencyPolicy scores, IDisposable? owned = null)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(scores);
        if (cache is not IResidencyAwareExpertCache residency)
            throw new ArgumentException("The offload needs a residency-aware cache.", nameof(cache));
        cache.AttachResidencyPolicy(scores);
        CacheBase = cache;
        Cache = residency;
        Host = host;
        _scores = scores as DecayedLfuHysteresisPolicy;
        _owned = owned;
    }

    /// <summary>The device cache.</summary>
    public IResidencyAwareExpertCache Cache { get; }

    /// <summary>The device cache, for prefetching and stats.</summary>
    public ExpertCacheBase CacheBase { get; }

    /// <summary>Runs the experts the device does not hold; null when every miss runs on the device.</summary>
    public IExpertHostRunner? Host { get; }

    /// <summary>Resident experts on the device, misses elsewhere; the planner never uploads.</summary>
    public IMissExecutionPolicy Policy => ResidentFirstPolicy.Instance;

    /// <summary>First row count for device execution of a miss with the standard CPU runner.</summary>
    public const int DefaultStreamRowThreshold = 16;

    /// <summary>Rows at or above which a miss runs on the device from a copy uploaded for that call.</summary>
    public int StreamRowThreshold { get; init; } = DefaultStreamRowThreshold;

    /// <summary>Decayed accesses a miss needs before it may displace a resident expert.</summary>
    public double AdmitMinScore { get; init; } = 8.0;

    /// <summary>Most misses one layer may queue for upload in one step once the cache is full.</summary>
    public int MaxSwapsPerLayer { get; init; } = 1;

    /// <summary>Most misses one layer may queue for upload in one step while the cache has room.</summary>
    public int MaxFillsPerLayer { get; init; } = 16;

    /// <summary>Controls speculative seed and post-layer uploads. A device-only miss still needs
    /// the weights for this call, so AdmitNow remains available. Changed only between requests.</summary>
    public bool PrefetchEnabled { get; internal set; } = true;

    /// <summary>Where routed pairs have run so far.</summary>
    public MoeOffloadStats Stats => new(Interlocked.Read(ref _residentRows), Interlocked.Read(ref _streamedRows),
        Interlocked.Read(ref _hostRows), Interlocked.Read(ref _admitted))
    {
        GroupedDeclines = Interlocked.Read(ref _groupedDeclines),
        StreamedExperts = Interlocked.Read(ref _streamedExperts),
        StreamedBytes = Interlocked.Read(ref _streamedBytes),
        StreamedWaitTicks = Interlocked.Read(ref _streamedWaitTicks),
    };

    /// <summary>Counts a large batch that ran on the host-routed loop because the grouped device call had no room
    /// (<see cref="MoeOffloadStats.GroupedDeclines"/>).</summary>
    public void RecordGroupedDecline() => Interlocked.Increment(ref _groupedDeclines);

    /// <summary>Counts one expert served by a copy uploaded for this call, and its bytes.</summary>
    public void RecordStreamedExpert(ExpertKey key) => RecordStreamedExpertBytes(ExpertBytes(key));

    /// <summary>Count a transient projection pair without resolving and retaining an expert in its bank.</summary>
    public void RecordStreamedExpertBytes(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        Interlocked.Increment(ref _streamedExperts);
        Interlocked.Add(ref _streamedBytes, bytes);
    }

    /// <summary>Adds host time spent waiting inside a call that served per-call uploads, in <see cref="System.Diagnostics.Stopwatch"/> ticks.</summary>
    public void AddStreamedWait(long ticks) => Interlocked.Add(ref _streamedWaitTicks, ticks);

    /// <summary>Makes <paramref name="layer"/>'s experts resolvable; call once per MoE layer before its first forward.</summary>
    public void RegisterLayer(int layer, int expertCount, Func<ExpertKey, ExpertWeights> resolve)
    {
        ArgumentNullException.ThrowIfNull(resolve);
        CacheBase.RegisterBank(new ExpertBank(layer, expertCount, resolve));
        lock (_layers) _layers[layer] = resolve;
    }

    /// <summary>An expert's weights, from the layer that registered it: what the CPU runner reads.</summary>
    /// <exception cref="KeyNotFoundException">No layer registered <paramref name="key"/>'s layer.</exception>
    public ExpertWeights Resolve(ExpertKey key)
    {
        Func<ExpertKey, ExpertWeights> resolve;
        lock (_layers) resolve = _layers[key.Layer];
        return resolve(key);
    }

    /// <summary>Whether a miss serving <paramref name="rows"/> pairs runs on the device from an uploaded copy rather than on the CPU.</summary>
    public bool Streams(int rows) => Host is null || rows >= StreamRowThreshold;

    /// <summary>Counts one expert's rows by where they ran.</summary>
    public void Record(ExpertPlacement placement, bool streamed, int rows)
    {
        if (placement == ExpertPlacement.Gpu) Interlocked.Add(ref _residentRows, rows);
        else if (streamed) Interlocked.Add(ref _streamedRows, rows);
        else Interlocked.Add(ref _hostRows, rows);
    }

    /// <summary>Queues some of a layer's misses for upload, by the admission rule in the type remarks. Call after the layer's lease is
    /// released. An offload with no host runner admits before the layer runs instead (<see cref="AdmitNow"/>).</summary>
    public void AfterLayer(List<ExpertKey> misses)
    {
        ArgumentNullException.ThrowIfNull(misses);
        if (!PrefetchEnabled || misses.Count == 0) return;
        SelectAdmissions(misses, _admit);
        if (_admit.Count == 0) return;
        int started = CacheBase.Prefetch(CollectionsMarshal.AsSpan(_admit));
        Interlocked.Add(ref _admitted, started);
    }

    /// <summary>Uploads the misses the admission rule admits into the cache now, before the layer runs them, so an admitted expert is read
    /// once and then runs from its cached copy, rather than from a per-call copy and again for admission after the layer. For an offload
    /// with no host runner, whose every miss is uploaded anyway. The caller pins <paramref name="admitted"/> with a lease before running
    /// them; a key whose upload did not start stays a miss there.</summary>
    /// <returns>Uploads started.</returns>
    public int AdmitNow(List<ExpertKey> misses, List<ExpertKey> admitted)
    {
        ArgumentNullException.ThrowIfNull(misses);
        ArgumentNullException.ThrowIfNull(admitted);
        admitted.Clear();
        if (misses.Count == 0) return 0;
        SelectAdmissions(misses, admitted);
        if (admitted.Count == 0) return 0;
        int started = CacheBase.Prefetch(CollectionsMarshal.AsSpan(admitted));
        Interlocked.Add(ref _admitted, started);
        return started;
    }

    // The admission rule: whole experts that fit the free room first, then hot misses that may displace a resident expert.
    private void SelectAdmissions(List<ExpertKey> misses, List<ExpertKey> into)
    {
        into.Clear();
        // Free room is whole experts that fit without evicting anything; past that, only a hot miss may displace a resident one.
        long expertBytes = ExpertBytes(misses[0]);
        long free = CacheBase.BudgetBytes - CacheBase.ResidentBytes;
        int fills = expertBytes > 0 ? (int)Math.Min(MaxFillsPerLayer, Math.Max(0, free / expertBytes)) : 0;
        int swaps = MaxSwapsPerLayer;
        foreach (ExpertKey key in misses)
        {
            if (fills > 0)
            {
                into.Add(key);
                fills--;
            }
            else if (swaps > 0 && (_scores?.ScoreOf(key) ?? 0.0) >= AdmitMinScore)
            {
                into.Add(key);
                swaps--;
            }
            if (fills == 0 && swaps == 0) break;
        }
    }

    /// <summary>Bytes one expert of <paramref name="key"/>'s layer occupies; every expert of a layer has the same shape.</summary>
    private long ExpertBytes(ExpertKey key)
    {
        int layer = key.Layer;
        lock (_layers)
        {
            if (_expertBytes.TryGetValue(layer, out long cached)) return cached;
        }
        long bytes = Resolve(key).Bytes;
        lock (_layers) _expertBytes[layer] = bytes;
        return bytes;
    }

    /// <summary>Fills the empty cache at load: up to <paramref name="perLayer"/> experts of each layer, in expert order, until the budget
    /// is full. A seed only; admission reshapes it to what is actually routed.</summary>
    public void Seed(IReadOnlyList<(int Layer, int ExpertCount)> layers, int perLayer) =>
        Seed(layers, perLayer, CancellationToken.None);

    internal void Seed(IReadOnlyList<(int Layer, int ExpertCount)> layers, int perLayer, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(layers);
        cancel.ThrowIfCancellationRequested();
        if (!PrefetchEnabled || perLayer <= 0) return;
        List<ExpertKey> keys = [];
        foreach ((int layer, int count) in layers)
        {
            keys.Clear();
            for (int e = 0; e < Math.Min(perLayer, count); e++) keys.Add(new ExpertKey(layer, e));
            if (CacheBase.Prefetch(CollectionsMarshal.AsSpan(keys), cancel) < keys.Count) break;
        }
        cancel.ThrowIfCancellationRequested();
    }

    /// <summary>Disposes the cache, which drains its uploads and frees every resident expert, then whatever the caller handed over.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        CacheBase.Dispose();
        _owned?.Dispose();
    }
}
