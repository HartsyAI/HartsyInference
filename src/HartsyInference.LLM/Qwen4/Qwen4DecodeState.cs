using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// The per-sequence state a cached Qwen4 forward carries between calls: the ids held so far, and for each decoder layer whatever
/// that layer reads from its past rows. A new call processes only its new tokens against this state. Not thread-safe.
/// </summary>
internal sealed class Qwen4DecodeState : IDisposable
{
    private bool _disposed;

    internal Qwen4DecodeState(int layers)
    {
        Layers = new Qwen4LayerState[layers];
        for (int i = 0; i < layers; i++) Layers[i] = new Qwen4LayerState();
    }

    /// <summary>Every id processed so far, in order. The PLE n-gram hash reads back over it.</summary>
    internal List<int> Ids { get; } = [];

    /// <summary>The number of positions processed; the next token is at this absolute position.</summary>
    internal int Length => Ids.Count;

    /// <summary>What the next text token's rotary position is ahead of <see cref="Length"/>: zero for text, and after an image the
    /// difference its M-RoPE run left (the run is <c>T · H · W</c> rows but advances the position by <c>max(T, H, W)</c>).</summary>
    internal int PositionDelta { get; set; }

    /// <summary>Per-layer state, indexed by decoder layer.</summary>
    internal Qwen4LayerState[] Layers { get; }

    /// <summary>Set when a forward failed partway: the ids advanced but only some layers' state did, so the sequence can no
    /// longer be trusted. The caller must start a new state.</summary>
    internal bool Faulted { get; set; }

    /// <summary>Throws when the state was disposed.</summary>
    internal void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Qwen4LayerState layer in Layers) layer.Dispose();
    }
}

/// <summary>One decoder layer's carried state. Each member is set only for the layer kinds that read it.</summary>
internal sealed class Qwen4LayerState : IDisposable
{
    /// <summary>Gated DeltaNet: the last <c>kernel - 1</c> conv inputs, <c>[kernel - 1, conv dim]</c>, advanced in place by the conv op.</summary>
    internal Tensor? ConvHistory { get; set; }

    /// <summary>Gated DeltaNet: the recurrent state <c>[heads, value dim, key dim]</c>, advanced in place by the delta scan.</summary>
    internal Tensor? Recurrent { get; set; }

    /// <summary>Full attention: the key and value caches on the layer's backend and the sparse indexer.</summary>
    internal Qwen4AttentionCache? Attention { get; set; }

    /// <summary>PLE: the normalized, gated values of every position, <c>[tokens, hidden * hc]</c>, read back by the dilated conv.</summary>
    internal Qwen4Rows? PleGated { get; set; }

    /// <summary>PLE on a device stage: the normalized gated values of the last positions, <c>[history rows, hidden * hc]</c>, row
    /// <c>position % rows</c>, which the device step reads and writes
    /// (<see cref="HartsyInference.Core.Backends.IBackend.NgramGateConvStep"/>).</summary>
    internal Tensor? PleRing { get; set; }

    /// <summary>PLE on a device stage: the step's n-gram embedding row <c>[1, E]</c>, written in place before each step.</summary>
    internal Tensor? PleEmbedding { get; set; }

    /// <summary>The positions before this one have their gated values in <see cref="PleRing"/> (as far back as it holds); a device step
    /// advances it, and <see cref="PleGated"/> catches up from the ring before the host layer runs again.</summary>
    internal int PleRingThrough { get; set; }

    /// <inheritdoc/>
    public void Dispose()
    {
        ConvHistory?.Dispose();
        Recurrent?.Dispose();
        Attention?.Dispose();
        PleRing?.Dispose();
        PleEmbedding?.Dispose();
        PleRing = null;
        PleEmbedding = null;
        ConvHistory = null;
        Recurrent = null;
        Attention = null;
    }
}

/// <summary>A growable table of fixed-width F32 rows, appended in order and read back by row. With a retention it keeps only the last rows
/// a reader can still ask for (every row of the latest append and that many before it), so a history read over a fixed window stays a
/// fixed size whatever the sequence's length.</summary>
internal sealed class Qwen4Rows
{
    private readonly int _keep;
    private float[] _data;
    private int _first;   // the absolute index of the first row held

    /// <param name="keepRows">Rows kept before each append; 0 keeps every row.</param>
    internal Qwen4Rows(int width, int capacityRows = 16, int keepRows = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(keepRows);
        Width = width;
        _keep = keepRows;
        _data = new float[(long)width * Math.Max(1, capacityRows)];
    }

    /// <summary>Values per row.</summary>
    internal int Width { get; }

    /// <summary>Rows appended so far.</summary>
    internal int Count { get; private set; }

    /// <summary>The first row still held.</summary>
    internal int First => _first;

    /// <summary>Counts <paramref name="rows"/> more rows without holding them: a table with a retention whose reader will never ask for them.
    /// Every row held before is dropped with them.</summary>
    internal void Skip(int rows)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        if (_keep == 0) throw new InvalidOperationException("A table that keeps every row cannot skip rows.");
        Count += rows;
        _first = Count;
    }

    /// <summary>Row <paramref name="r"/>; only rows already appended, and still held, may be read.</summary>
    internal ReadOnlySpan<float> Row(int r)
    {
        if (r < _first || r >= Count) throw new ArgumentOutOfRangeException(nameof(r), $"Row {r} of {Count} appended rows; rows from {_first} are held.");
        return _data.AsSpan(checked((r - _first) * Width), Width);
    }

    /// <summary>The first <paramref name="rows"/> rows, contiguous; a table that dropped rows has no such span.</summary>
    internal ReadOnlySpan<float> Data(int rows)
    {
        if (_first != 0) throw new InvalidOperationException("The table no longer holds its first rows.");
        return _data.AsSpan(0, checked(rows * Width));
    }

    /// <summary>An independent copy: the same rows held, the same retention.</summary>
    internal Qwen4Rows Clone()
    {
        Qwen4Rows copy = new(Width, 1, _keep) { _first = _first, Count = Count };
        copy._data = (float[])_data.Clone();
        return copy;
    }

    /// <summary>Appends one row of <see cref="Width"/> values.</summary>
    internal void Add(ReadOnlySpan<float> row)
    {
        if (row.Length != Width) throw new ArgumentException($"A row has {Width} values, got {row.Length}.", nameof(row));
        AddRows(row);
    }

    /// <summary>Appends whole rows: <paramref name="rows"/> holds a multiple of <see cref="Width"/> values.</summary>
    internal void AddRows(ReadOnlySpan<float> rows)
    {
        if (rows.Length % Width != 0) throw new ArgumentException($"The rows hold {rows.Length} values, not a multiple of {Width}.", nameof(rows));
        int held = Count - _first;
        if (_keep > 0 && held > _keep)
        {
            int drop = held - _keep;
            Array.Copy(_data, (long)drop * Width, _data, 0, (long)_keep * Width);
            _first += drop;
            held = _keep;
        }
        long need = (long)(held + rows.Length / Width) * Width;
        if (need > _data.Length)
        {
            // Doubling, but never past the array limit: a table near it grows to the limit, not to twice its size.
            float[] grown = new float[Math.Max(need, Math.Min(_data.Length * 2L, Array.MaxLength))];
            Array.Copy(_data, grown, (long)held * Width);
            _data = grown;
        }
        rows.CopyTo(_data.AsSpan(checked(held * Width)));
        Count += rows.Length / Width;
    }

    /// <summary>Appends <paramref name="count"/> rows of which only the last ones are given (<paramref name="tail"/>, at least every row the
    /// retention keeps, or all <paramref name="count"/>): a table that keeps a window never reads the rows before it.</summary>
    internal void AddTail(int count, ReadOnlySpan<float> tail)
    {
        int given = tail.Length / Width;
        if (tail.Length % Width != 0 || given > count || given < count && (_keep == 0 || given < _keep))
            throw new ArgumentException($"A tail of {given} rows cannot stand for {count} appended rows (the table keeps {_keep}).", nameof(tail));
        if (given == count)
        {
            AddRows(tail);
            return;
        }
        // Every row held now falls out of the window: the table restarts at the first given row.
        _first = Count + count - given;
        Count = _first;
        if ((long)given * Width > _data.Length) _data = new float[(long)given * Width];
        tail.CopyTo(_data);
        Count += given;
    }
}
