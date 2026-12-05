using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Duo;

/// <summary>The committed history of a Duo denoise: one <see cref="KvSegmentStore"/> layer per block, with one segment per committed group.
/// Keys are post-QK-norm and post-RoPE; values are as the V projection produces them. A commit keeps only the reference, shared and clean
/// groups, as upstream <c>retain</c> does. Segments are device tensors, head-major <c>[1, heads, rows, head dim]</c>, token axis 2. Eviction
/// drops a whole group's segment from every layer, so reference and shared rows stay.</summary>
public sealed class DuoStreamCache : IDisposable
{
    private const int TokenAxis = 2;

    private readonly IBackend _backend;
    private readonly KvSegmentStore _store;
    private readonly List<DuoGroup> _groups = [];
    private int _length;
    private int _disposed;

    /// <param name="backend">Backend that owns the segments.</param>
    /// <param name="blocks">Transformer blocks, one store layer each.</param>
    /// <param name="width">Row width of each block's history: heads times head dimension.</param>
    /// <param name="capacityRows">Rows the history can hold. A commit beyond it throws.</param>
    public DuoStreamCache(IBackend backend, int blocks, int width, int capacityRows)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfNegative(blocks);
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(capacityRows);
        _backend = backend;
        _store = new KvSegmentStore(backend, Math.Max(blocks, 1), TokenAxis);
        Blocks = blocks;
        Width = width;
        CapacityRows = capacityRows;
    }

    /// <summary>Transformer blocks this cache serves.</summary>
    public int Blocks { get; }

    /// <summary>Row width of each block's history.</summary>
    public int Width { get; }

    /// <summary>Committed rows. Every block holds the same count.</summary>
    public int Length => _length;

    /// <summary>Rows the history can hold.</summary>
    public int CapacityRows { get; }

    /// <summary>The groups that own the committed rows, in cache coordinates.</summary>
    public IReadOnlyList<DuoGroup> Groups => _groups;

    /// <summary>The backend that owns the segments. A forward over this cache must run on this same instance.</summary>
    public IBackend Backend => _backend;

    /// <summary>The segments of every block; a forward reads them with <see cref="KvSegmentStore.Join"/>.</summary>
    internal KvSegmentStore Store => _store;

    /// <summary>Appends the groups of one forward. <paramref name="keys"/> and <paramref name="values"/> hold one head-major tensor per block,
    /// <c>[1, heads, rows, head dim]</c>, indexed by the forward's own rows; <paramref name="layoutGroups"/> name the rows to keep in those
    /// coordinates. Every slice is made before the store is touched, so a refused commit leaves the cache unchanged.</summary>
    internal void Commit(IReadOnlyList<Tensor> keys, IReadOnlyList<Tensor> values, IReadOnlyList<DuoGroup> layoutGroups)
    {
        ArgumentNullException.ThrowIfNull(keys);
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(layoutGroups);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (keys.Count != Blocks || values.Count != Blocks)
        {
            throw new ArgumentException($"A commit needs one key and one value tensor per block ({Blocks}); got {keys.Count} and {values.Count}.");
        }
        RequireRoom(layoutGroups);

        // Slice everything first; a failure here disposes the slices and leaves the cache as it was.
        List<(Tensor Keys, Tensor Values)>[] slices = new List<(Tensor Keys, Tensor Values)>[Blocks];
        try
        {
            for (int b = 0; b < Blocks; b++)
            {
                slices[b] = SliceGroups(keys[b], values[b], layoutGroups);
            }
        }
        catch
        {
            DisposeSlices(slices);
            throw;
        }
        CommitSliced(slices, layoutGroups);
    }

    /// <summary>The rows of <paramref name="layoutGroups"/> in one block's head-major keys and values, one pair per group, as new tensors the caller
    /// owns. A cached forward slices each block as it finishes and frees the block's full keys and values, so a commit holds one copy of the rows it
    /// keeps, never the full rows beside the slices. All or nothing: a failure frees the slices made so far.</summary>
    internal List<(Tensor Keys, Tensor Values)> SliceGroups(Tensor keys, Tensor values, IReadOnlyList<DuoGroup> layoutGroups)
    {
        ArgumentNullException.ThrowIfNull(keys);
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(layoutGroups);
        if (keys.Shape.Rank != 4 || values.Shape.Rank != 4)
        {
            throw new ArgumentException("A block needs head-major [1, heads, rows, head dim] tensors.");
        }
        foreach (DuoGroup g in layoutGroups)
        {
            RequireRows(g);
            if (g.End > keys.Shape[TokenAxis] || g.End > values.Shape[TokenAxis])
            {
                throw new ArgumentException($"Group [{g.Start}, {g.End}) lies outside the block's {keys.Shape[TokenAxis]} rows.", nameof(layoutGroups));
            }
        }
        List<(Tensor Keys, Tensor Values)> slices = [];
        try
        {
            foreach (DuoGroup g in layoutGroups)
            {
                Tensor sliceKeys = SliceRows(keys, g.Start, g.End - g.Start);
                try
                {
                    slices.Add((sliceKeys, SliceRows(values, g.Start, g.End - g.Start)));
                }
                catch
                {
                    // The value slice failed, so the key slice is not in the list the catch below frees: free it here.
                    sliceKeys.Dispose();
                    throw;
                }
            }
        }
        catch
        {
            DisposeSlices([slices]);
            throw;
        }
        return slices;
    }

    /// <summary>Appends slices made by <see cref="SliceGroups"/>, <paramref name="slices"/>[block][group], for the groups of one forward,
    /// all or nothing. Takes ownership of every slice, also when it throws.</summary>
    internal void CommitSliced(IReadOnlyList<List<(Tensor Keys, Tensor Values)>> slices, IReadOnlyList<DuoGroup> layoutGroups)
    {
        ArgumentNullException.ThrowIfNull(slices);
        ArgumentNullException.ThrowIfNull(layoutGroups);
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (slices.Count != Blocks || slices.Any(s => s is null || s.Count != layoutGroups.Count))
            {
                throw new ArgumentException($"A commit needs one slice per group ({layoutGroups.Count}) in each of the {Blocks} blocks.", nameof(slices));
            }
            RequireRoom(layoutGroups);
        }
        catch
        {
            DisposeSlices(slices);
            throw;
        }

        int cursor = Length;
        int[] prior = new int[Blocks];
        for (int b = 0; b < Blocks; b++)
        {
            prior[b] = _store.Count(b);
        }
        int group = 0, block = 0;
        try
        {
            for (group = 0; group < layoutGroups.Count; group++)
            {
                for (block = 0; block < Blocks; block++)
                {
                    _store.Append(block, slices[block][group].Keys, slices[block][group].Values);
                }
            }
        }
        catch
        {
            // The store takes ownership of a pair even when its write throws, so the failed pair is already its own. Drop the segments this
            // commit added, and free the slices after the failed one, which the store never saw.
            for (int b = 0; b < Blocks; b++)
            {
                while (_store.Count(b) > prior[b])
                {
                    _store.RemoveRange(b, _store.Count(b) - 1, 1);
                }
            }
            for (int g = group; g < layoutGroups.Count; g++)
            {
                for (int b = g == group ? block + 1 : 0; b < Blocks; b++)
                {
                    slices[b][g].Keys.Dispose();
                    slices[b][g].Values.Dispose();
                }
            }
            throw;
        }

        foreach (DuoGroup g in layoutGroups)
        {
            _groups.Add(g with { Start = cursor, End = cursor + (g.End - g.Start) });
            cursor += g.End - g.Start;
        }
        _length = cursor;
    }

    /// <summary>Drops the oldest committed clean block: every clean group of it (video and audio), and its segment in every layer. Reference and
    /// shared groups are never dropped. Returns the rows dropped. Throws, and drops nothing, when no clean block is held, when the block holds
    /// no rows, or when the segments and the groups disagree.</summary>
    public int EvictOldestClean()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int first = _groups.FindIndex(g => g.Kind == DuoGroupKind.Clean);
        if (first < 0)
        {
            throw new InvalidOperationException("No clean block is held to evict.");
        }
        // A clean block is two groups, video and audio, adjacent in commit order: evict every clean group of the oldest block.
        int block = _groups[first].Block;
        int count = 0, rows = 0;
        for (int i = first; i < _groups.Count && _groups[i].Kind == DuoGroupKind.Clean && _groups[i].Block == block; i++)
        {
            count++;
            rows += _groups[i].End - _groups[i].Start;
        }
        if (rows == 0)
        {
            throw new InvalidOperationException($"The oldest clean block (block {block}) holds no rows, so evicting it would free nothing.");
        }

        // Eviction removes segment `first` for group `first`, so every layer must hold exactly one segment per group.
        for (int b = 0; b < Blocks; b++)
        {
            if (_store.Count(b) != _groups.Count)
            {
                throw new InvalidOperationException(
                    $"Layer {b} holds {_store.Count(b)} segments for {_groups.Count} groups; eviction assumes one segment per group.");
            }
        }
        for (int b = 0; b < Blocks; b++)
        {
            _store.RemoveRange(b, first, count);
        }
        _groups.RemoveRange(first, count);
        for (int g = first; g < _groups.Count; g++)
        {
            DuoGroup later = _groups[g];
            _groups[g] = later with { Start = later.Start - rows, End = later.End - rows };
        }
        _length -= rows;
        return rows;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _store.Dispose();
    }

    /// <summary>Refuses groups that are empty or that would take the cache past its capacity.</summary>
    private void RequireRoom(IReadOnlyList<DuoGroup> layoutGroups)
    {
        int rows = 0;
        foreach (DuoGroup g in layoutGroups)
        {
            RequireRows(g);
            rows += g.End - g.Start;
        }
        if (rows > CapacityRows - Length)
        {
            throw new InvalidOperationException($"Committing {rows} rows to {Length} would exceed the {CapacityRows}-row capacity.");
        }
    }

    private static void RequireRows(DuoGroup g)
    {
        if (g.Start < 0 || g.End <= g.Start)
        {
            throw new ArgumentException($"Group [{g.Start}, {g.End}) is empty or negative.", "layoutGroups");
        }
    }

    /// <summary>Frees every slice held in <paramref name="slices"/>; a null entry is skipped.</summary>
    internal static void DisposeSlices(IEnumerable<List<(Tensor Keys, Tensor Values)>?> slices)
    {
        foreach (List<(Tensor Keys, Tensor Values)>? block in slices)
        {
            foreach ((Tensor k, Tensor v) in block ?? [])
            {
                k.Dispose();
                v.Dispose();
            }
        }
    }

    /// <summary>Copies rows <c>[start, start + length)</c> of a head-major tensor into a new tensor the caller owns.</summary>
    private Tensor SliceRows(Tensor input, int start, int length)
    {
        Span<long> dims = stackalloc long[input.Shape.Rank];
        input.Shape.CopyDimsTo(dims);
        dims[TokenAxis] = length;
        Tensor output = new(new TensorShape(dims), input.DType);
        try
        {
            StridedCopies.SliceAxis(_backend, output, input, TokenAxis, start, length);
        }
        catch
        {
            output.Dispose();
            throw;
        }
        return output;
    }
}
