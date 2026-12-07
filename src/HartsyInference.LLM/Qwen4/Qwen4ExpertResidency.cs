using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// Keeps routed-expert device copies resident between uses, within a byte budget, and releases the least recently used ones
/// beyond it. A backend uploads a weight on its first op and keeps it until <see cref="IBackend.FreeWeights"/>, so an expert
/// is resident once a call has used it; the cache decides only when it is released. Experts used by the MoE call in progress are
/// never released mid-call: the budget is enforced when that call ends. A budget of zero releases every expert after its layer,
/// which is the free-after-use behaviour. Not thread-safe.
/// </summary>
internal sealed class Qwen4ExpertResidency
{
    private readonly Func<long> _budgetBytes;
    private readonly Action<IReadOnlyList<Tensor>> _release;
    private readonly Dictionary<(int Layer, int Expert), LinkedListNode<Entry>> _index = new();
    private readonly LinkedList<Entry> _lru = new();   // most recently used first
    private long _scope, _hits, _misses, _evictions, _residentBytes;
    private long _scopeBudget = -1;                    // the provider's reading for the call in progress

    /// <summary>Residency counters.</summary>
    /// <param name="Hits">Lookups of an expert already resident.</param>
    /// <param name="Misses">Lookups that brought an expert in (its first op uploads it).</param>
    /// <param name="Evictions">Experts released to hold the budget.</param>
    /// <param name="ResidentBytes">Bytes of the weights the cache holds.</param>
    /// <param name="ResidentExperts">Experts the cache holds.</param>
    internal readonly record struct Counters(long Hits, long Misses, long Evictions, long ResidentBytes, int ResidentExperts);

    private sealed class Entry
    {
        internal Entry((int, int) key, Tensor[] weights, long bytes, long scope)
        {
            Key = key;
            Weights = weights;
            Bytes = bytes;
            Scope = scope;
        }

        internal (int Layer, int Expert) Key { get; }
        internal Tensor[] Weights { get; }
        internal long Bytes { get; }

        /// <summary>The MoE call that last used this expert.</summary>
        internal long Scope { get; set; }
    }

    /// <param name="backend">The backend whose <see cref="IBackend.FreeWeights"/> releases an expert.</param>
    /// <param name="budgetBytes">Device bytes the resident experts may hold between calls.</param>
    internal Qwen4ExpertResidency(IBackend backend, long budgetBytes)
        : this(budgetBytes, weights => backend.FreeWeights(weights))
    {
    }

    /// <param name="backend">The backend whose <see cref="IBackend.FreeWeights"/> releases an expert.</param>
    /// <param name="budgetBytes">Resolves the device bytes the resident experts may hold; read at the start and end of every MoE call,
    /// so a budget that follows free VRAM sees the weights uploaded since the last call.</param>
    internal Qwen4ExpertResidency(IBackend backend, Func<long> budgetBytes)
        : this(budgetBytes, weights => backend.FreeWeights(weights))
    {
    }

    /// <param name="budgetBytes">Bytes the resident experts may hold between calls.</param>
    /// <param name="release">Releases the given weights from the device.</param>
    internal Qwen4ExpertResidency(long budgetBytes, Action<IReadOnlyList<Tensor>> release)
        : this(() => budgetBytes, release)
    {
    }

    /// <param name="budgetBytes">Resolves the bytes the resident experts may hold between calls; read at the start and end of every
    /// MoE call, so a budget that follows free VRAM sees the weights uploaded since the last call.</param>
    /// <param name="release">Releases the given weights from the device.</param>
    internal Qwen4ExpertResidency(Func<long> budgetBytes, Action<IReadOnlyList<Tensor>> release)
    {
        ArgumentNullException.ThrowIfNull(budgetBytes);
        ArgumentNullException.ThrowIfNull(release);
        _budgetBytes = budgetBytes;
        _release = release;
    }

    /// <summary>The counters so far.</summary>
    internal Counters Stats => new(_hits, _misses, _evictions, _residentBytes, _index.Count);

    /// <summary>Device bytes one expert weight set holds: the packed bytes plus, for a quantized weight, the cached F16 cast the GEMM
    /// dequantizes into (about 2 bytes per element), which the host-side <see cref="Tensor.ComputeByteSize"/> does not count.</summary>
    internal static long DeviceBytes(Tensor weight) =>
        Tensor.ComputeByteSize(weight.Shape, weight.DType) + (weight.DType.IsQuantized ? weight.ElementCount * 2L : 0);

    /// <summary>Starts one MoE call. Experts used from here on are pinned until <see cref="EndLayer"/>; the budget is read once for the call.</summary>
    internal void BeginLayer()
    {
        _scope++;
        _scopeBudget = Math.Max(0, _budgetBytes());
    }

    /// <summary>Records a use of routed expert <paramref name="expert"/> of <paramref name="layer"/>, whose device weights are
    /// <paramref name="weights"/> (its gate, up and down projections). A resident expert is a hit, otherwise a miss.</summary>
    internal void Use(int layer, int expert, IReadOnlyList<Tensor> weights)
    {
        (int, int) key = (layer, expert);
        if (_index.TryGetValue(key, out LinkedListNode<Entry>? node))
        {
            _hits++;
            node.Value.Scope = _scope;
            _lru.Remove(node);
            _lru.AddFirst(node);
            return;
        }
        _misses++;
        long bytes = 0;
        Tensor[] owned = new Tensor[weights.Count];
        for (int i = 0; i < weights.Count; i++)
        {
            owned[i] = weights[i];
            bytes += DeviceBytes(weights[i]);
        }
        Entry entry = new(key, owned, bytes, _scope);
        _index[key] = _lru.AddFirst(entry);
        _residentBytes += bytes;
        if (_scopeBudget < 0) _scopeBudget = Math.Max(0, _budgetBytes());
        Trim(keepCurrentScope: true, _scopeBudget);
    }

    /// <summary>Ends the MoE call: experts it used are no longer pinned, and the budget — read again, since the call uploaded weights —
    /// is enforced.</summary>
    internal void EndLayer()
    {
        _scopeBudget = Math.Max(0, _budgetBytes());
        Trim(keepCurrentScope: false, _scopeBudget);
    }

    /// <summary>Releases every resident expert.</summary>
    internal void Clear()
    {
        foreach (Entry entry in _lru) _release(entry.Weights);
        _lru.Clear();
        _index.Clear();
        _residentBytes = 0;
    }

    /// <summary>Releases least recently used experts until <paramref name="budgetBytes"/> holds. With
    /// <paramref name="keepCurrentScope"/> the experts the current call used are skipped, so a call never loses an expert it still needs.</summary>
    private void Trim(bool keepCurrentScope, long budgetBytes)
    {
        LinkedListNode<Entry>? node = _lru.Last;
        while (node is not null && _residentBytes > budgetBytes)
        {
            LinkedListNode<Entry>? previous = node.Previous;
            if (!(keepCurrentScope && node.Value.Scope == _scope))
            {
                Entry victim = node.Value;
                _release(victim.Weights);
                _index.Remove(victim.Key);
                _lru.Remove(node);
                _residentBytes -= victim.Bytes;
                _evictions++;
            }
            node = previous;
        }
    }
}
