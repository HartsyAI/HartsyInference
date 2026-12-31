using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>One transformer's reusable expert placement. Owns the caches and borrows the host backend.
/// Only complete experts fitting the RAM budget enter a bank. Cold experts stay on disk.</summary>
internal sealed class Magi2Residency(IBackend host, long hostBytes, MoeExpertOffload? device = null, IBackend? accelerator = null) : IDisposable
{
    private const int Count = Magi2ExpertMatrix.ExpertsPerHead;
    internal const long ExpertBytes = 3L * Magi2ExpertMatrix.Intermediate * Magi2ExpertMatrix.HeadWidth * sizeof(ushort);
    private readonly HostExpertCache _ram = new(hostBytes);
    private readonly HashSet<int> _layers = [];
    private readonly List<Tensor> _owned = [];
    private readonly int[] _counts = new int[Count];
    private readonly bool[] _resident = new bool[Count];
    private readonly ExpertKey[] _keys = new ExpertKey[Count];
    private readonly ExpertAssignment[] _assignments = new ExpertAssignment[Count];
    private readonly List<ExpertKey> _misses = new(Count);
    private readonly List<ExpertKey> _scratch = new(Count);
    private readonly ExpertLease _admitted = new();
    private readonly ExpertLease _primary = new();
    private readonly ExpertLease _secondary = new();

    private readonly ExpertWeights?[] _weights = new ExpertWeights?[Count];
    private int _active;
    private ShardedSafeTensorSet? _source;
    private bool _disposed;

    internal ExpertCacheStats Stats => _ram.Stats;
    internal IBackend Host => host;

    /// <summary>Keys are local to a routing head. The offload registry indexes layers by integer.</summary>
    internal void Begin(int layer, int head, Magi2ExpertLayer experts, ReadOnlySpan<int> ids)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!ReferenceEquals(_source ??= experts.Source, experts.Source))
            throw new InvalidOperationException("Expert placement cannot span checkpoints.");
        int index = checked(layer * Magi2ExpertMatrix.HeadCount + head);
        if (_layers.Add(index))
        {
            ExpertBank bank = new(index, Count, key => experts.Load(key, head, _owned));
            _ram.RegisterBank(bank);
            device?.RegisterLayer(index, Count, key => bank.Get(key.Expert));
        }

        // ExpertBank retains resolved weights even after eviction. Never ask it to decode a replacement
        // once the host pool is full. Device eviction and re-admission remain under the shared policy.
        IResidencyAwareExpertCache cache = device?.Cache ?? _ram;
        _active = ExpertScheduler.Plan(cache, ids, index, 0, Count, ResidentFirstPolicy.Instance,
            _counts, _resident, _keys, _assignments, _misses, _primary);
        try
        {
            Span<ExpertKey> missing = CollectionsMarshal.AsSpan(_misses);
            int slots = (int)Math.Min(Count, (_ram.BudgetBytes - _ram.ResidentBytes) / ExpertBytes);
            if (slots > 0 && !missing.IsEmpty)
            {
                // Rank by routed rows, preserving expert order on ties. Do not strand RAM behind a per-head upload cap.
                missing.Sort(new Demand(_counts));
                if (device is not null)
                    slots = Math.Min(slots, device.MaxFillsPerLayer);
                _ram.LookupResident(missing, _resident);
                int add = 0;
                for (int i = 0; i < missing.Length && add < slots; i++)
                    if (!_resident[i])
                        _keys[add++] = missing[i];
                if (add > 0)
                    _ram.Prefetch(_keys.AsSpan(0, add));
            }
            _scratch.Clear();
            _ram.AcquireResident(missing, _scratch, _secondary);
            for (int i = 0; i < _primary.Count; i++)
                _weights[_primary[i].Key.Expert] = _primary[i];
            // Only RAM-backed misses can enter the device bank. Preserve their demand order.
            _misses.Clear();
            for (int i = 0; i < _secondary.Count; i++)
            {
                _weights[_secondary[i].Key.Expert] = _secondary[i];
                _misses.Add(_secondary[i].Key);
            }
            for (int i = 0; i < _active; i++)
                _resident[_assignments[i].Key.Expert] = device is not null && _assignments[i].Placement == ExpertPlacement.Gpu;

            // A full host pool skips the fill sort above. Rank only its eligible hits.
            if (device is not null && slots == 0 && _misses.Count > 1)
                CollectionsMarshal.AsSpan(_misses).Sort(new Demand(_counts));
            if (device is { PrefetchEnabled: true } && _misses.Count > 0 && _counts[_misses[0].Expert] >= device.StreamRowThreshold)
            {
                // Pin successful uploads before execution. A declined admission stays on the host.
                if (device.AdmitNow(_misses, _scratch) > 0)
                {
                    _misses.Clear();
                    cache.AcquireResident(CollectionsMarshal.AsSpan(_scratch), _misses, _admitted);
                    for (int i = 0; i < _admitted.Count; i++)
                        _resident[_admitted[i].Key.Expert] = true;
                }
                _misses.Clear();
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Null means stream this expert through the bounded checkpoint reader.</summary>
    internal ExpertWeights? Find(int expert) => _weights[expert];

    private readonly struct Demand(int[] counts) : IComparer<ExpertKey>
    {
        public int Compare(ExpertKey x, ExpertKey y)
        {
            int rows = counts[y.Expert].CompareTo(counts[x.Expert]);
            return rows != 0 ? rows : x.Expert.CompareTo(y.Expert);
        }
    }

    // A cold projection lives for one call. A RAM-resident tensor must only reach the device via admission.
    private bool Stream(int expert) => device is not null && _weights[expert] is null && _counts[expert] >= device.StreamRowThreshold;

    internal IBackend Runner(int expert, IBackend backend) =>
        _resident[expert] || Stream(expert) ? accelerator ?? backend : Host;

    internal void End(bool completed)
    {
        _admitted.Dispose();
        _secondary.Dispose();
        _primary.Dispose();
        if (device is not null && completed)
        {
            for (int i = 0; i < _active; i++)
            {
                ExpertAssignment assignment = _assignments[i];
                bool streamed = Stream(assignment.Key.Expert);
                device.Record(_resident[assignment.Key.Expert] ? ExpertPlacement.Gpu : ExpertPlacement.Cpu, streamed, assignment.Rows);
                if (streamed)
                    device.RecordStreamedExpertBytes(ExpertBytes);
            }
        }
        Array.Clear(_weights);
        if (device is null || !completed)
            return;
        device.AfterLayer(_misses);
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        End(false);
        device?.Dispose();
        _ram.Dispose();
        foreach (Tensor tensor in _owned)
            tensor.Dispose();
        _owned.Clear();
    }
}
