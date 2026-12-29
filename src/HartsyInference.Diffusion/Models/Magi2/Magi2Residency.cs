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
    private readonly List<ExpertKey> _cold = new(Count);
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
            ReadOnlySpan<ExpertKey> missing = CollectionsMarshal.AsSpan(_misses);
            int slots = (int)Math.Min(Count, (_ram.BudgetBytes - _ram.ResidentBytes) / ExpertBytes);
            if (slots > 0 && !missing.IsEmpty)
            {
                _ram.LookupResident(missing, _resident);
                int add = 0;
                for (int i = 0; i < missing.Length && add < slots; i++)
                    if (!_resident[i])
                        _keys[add++] = missing[i];
                if (add > 0)
                    _ram.Prefetch(_keys.AsSpan(0, add));
            }
            _cold.Clear();
            _ram.AcquireResident(missing, _cold, _secondary);
            for (int i = 0; i < _primary.Count; i++)
                _weights[_primary[i].Key.Expert] = _primary[i];
            for (int i = 0; i < _secondary.Count; i++)
                _weights[_secondary[i].Key.Expert] = _secondary[i];
            for (int i = 0; i < _active; i++)
                _resident[_assignments[i].Key.Expert] = device is not null && _assignments[i].Placement == ExpertPlacement.Gpu;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Null means stream this expert through the bounded checkpoint reader.</summary>
    internal ExpertWeights? Find(int expert) => _weights[expert];

    internal IBackend Runner(int expert, IBackend backend) => _resident[expert] ? accelerator ?? backend : Host;

    internal void End(bool completed)
    {
        Array.Clear(_weights);
        _secondary.Dispose();
        _primary.Dispose();
        if (device is null || !completed)
            return;
        for (int i = 0; i < _active; i++)
            device.Record(_assignments[i].Placement, false, _assignments[i].Rows);
        _misses.RemoveAll(_cold.Contains);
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
