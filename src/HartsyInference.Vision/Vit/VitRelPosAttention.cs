// The decomposed relative-position attention follows Meta's segment-anything (Apache-2.0) `add_decomposed_rel_pos` and `get_rel_pos`, as used
// by baidu/Unlimited-SVG deepencoder.py @ cc45db73 (MIT); the row-wise evaluation is this engine's own.
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Vit;

/// <summary>Multi-head self-attention over an <c>H×W</c> token grid with decomposed relative positions (MViTv2 / ViTDet / SAM):
/// the score of query <c>(qh, qw)</c> and key <c>(kh, kw)</c> gains <c>q·Rh[qh−kh] + q·Rw[qw−kw]</c> before the softmax.</summary>
/// <remarks>The bias is never held for the whole grid: a global 128×128 SAM block would need <c>heads·N²</c> floats. Queries run one
/// grid row at a time, so the bias is <c>[batch, heads, W, H·W]</c>, built from two small matmuls and a broadcast add, and each row goes
/// through the backend's additive-bias <c>ScaledDotProductAttention</c>. Keys and values stay whole. A windowed block passes its windows
/// as <c>batch</c>. Build one instance per (grid, tables) pair and reuse it for every call at that grid.</remarks>
public sealed class VitRelPosAttention : IDisposable
{
    private readonly int _gridH;
    private readonly int _gridW;
    private readonly int _heads;
    private readonly int _headDim;
    private readonly Tensor[] _heightTables;   // per query row: [headDim, gridH] with entry [c, kh] = Rh[qh - kh + gridH - 1][c]
    private readonly Tensor _widthTables;       // [gridW, headDim, gridW] with entry [qw, c, kw] = Rw[qw - kw + gridW - 1][c]
    private Tensor? _gatherIndex;
    private int _gatherRows;

    /// <summary>Resamples and indexes the two tables for a grid.</summary>
    /// <param name="gridH">Rows of the token grid (query and key grids are the same).</param>
    /// <param name="gridW">Columns of the token grid.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="headDim">Width of one head.</param>
    /// <param name="relPosH">F32 <c>[Lh, headDim]</c> height table.</param>
    /// <param name="relPosW">F32 <c>[Lw, headDim]</c> width table.</param>
    public VitRelPosAttention(int gridH, int gridW, int heads, int headDim, Tensor relPosH, Tensor relPosW)
    {
        ArgumentNullException.ThrowIfNull(relPosH);
        ArgumentNullException.ThrowIfNull(relPosW);
        if (gridH < 1 || gridW < 1 || heads < 1 || headDim < 1)
            throw new ArgumentOutOfRangeException(nameof(gridH), "Grid, heads and head width must be positive.");
        _gridH = gridH;
        _gridW = gridW;
        _heads = heads;
        _headDim = headDim;
        float[] heightIndexed = IndexRelativePositions(relPosH, gridH, headDim);   // [gridH, gridH, headDim]
        float[] widthIndexed = IndexRelativePositions(relPosW, gridW, headDim);    // [gridW, gridW, headDim]
        _heightTables = new Tensor[gridH];
        for (int qh = 0; qh < gridH; qh++)
            _heightTables[qh] = TransposedSlab(heightIndexed, qh, gridH, headDim);
        _widthTables = new Tensor(new TensorShape(gridW, headDim, gridW), DType.F32);
        for (int qw = 0; qw < gridW; qw++)
        {
            Span<float> dst = _widthTables.AsSpan<float>().Slice(qw * headDim * gridW, headDim * gridW);
            for (int c = 0; c < headDim; c++)
                for (int kw = 0; kw < gridW; kw++)
                    dst[c * gridW + kw] = widthIndexed[(qw * gridW + kw) * headDim + c];
        }
    }

    /// <summary>Attends within <paramref name="batch"/> independent grids.</summary>
    /// <param name="backend">Backend that runs the ops.</param>
    /// <param name="q">F32 queries <c>[batch·H·W, heads·headDim]</c>, grids one after another, tokens row-major inside each.</param>
    /// <param name="k">F32 keys, same layout.</param>
    /// <param name="v">F32 values, same layout.</param>
    /// <param name="batch">Number of grids (SAM windows; 1 for a global block).</param>
    /// <param name="output">F32 result <c>[batch·H·W, heads·headDim]</c>.</param>
    public void Run(IBackend backend, Tensor q, Tensor k, Tensor v, int batch, Tensor output)
    {
        ArgumentNullException.ThrowIfNull(backend);
        int n = _gridH * _gridW;
        int c = _heads * _headDim;
        long rows = (long)batch * n;
        foreach (Tensor t in new[] { q, k, v, output })
        {
            if (t.DType != DType.F32 || t.ElementCount != rows * c)
                throw new ArgumentException($"Relative-position attention expects F32 [{rows}, {c}]; got {t.DType} {t.Shape}.");
        }

        float scale = 1f / MathF.Sqrt(_headDim);
        // No Reshape of a device result anywhere below: a view reads the device copy back and, as an output, would own the result instead of the
        // tensor the caller holds. The permute ops count elements only, so they take the tensors as they are, and a tensor that two ops want in
        // different shapes changes shape through IntoShape, which moves the device buffer with it.
        using Tensor keyHeads = new(new TensorShape(batch, _heads, n, _headDim), DType.F32);
        using Tensor valueHeads = new(new TensorShape(batch, _heads, n, _headDim), DType.F32);
        backend.Permute0213(keyHeads, k, n, _heads, _headDim);
        backend.Permute0213(valueHeads, v, n, _heads, _headDim);

        // Grid rows outermost, so one query row of every grid is a contiguous block of [batch*W, C].
        using Tensor queryRows = new(new TensorShape((long)_gridH * batch * _gridW, c), DType.F32);
        backend.Permute0213(queryRows, q, batch, _gridH, _gridW * c);

        int rowQueries = batch * _heads * _gridW;
        EnsureGatherIndex(backend, rowQueries * _gridH, _gridH);
        using Tensor outputHeads = new(new TensorShape(1, batch * _heads, n, _headDim), DType.F32);
        for (int qh = 0; qh < _gridH; qh++)
        {
            using Tensor slice = new(new TensorShape(batch * _gridW, c), DType.F32);
            backend.SliceRows(slice, queryRows, qh * batch * _gridW);
            using Tensor queryHeads4 = new(new TensorShape(batch, _heads, _gridW, _headDim), DType.F32);
            backend.Permute0213(queryHeads4, slice, _gridW, _heads, _headDim);

            using Tensor relH = new(new TensorShape(rowQueries, _gridH), DType.F32);
            using Tensor queryFlat = queryHeads4.IntoShape(new TensorShape(rowQueries, _headDim));
            backend.MatMul(relH, queryFlat, _heightTables[qh]);
            using Tensor queryHeads = queryFlat.IntoShape(new TensorShape(batch, _heads, _gridW, _headDim));

            using Tensor byColumn = new(new TensorShape(_gridW, batch * _heads, _headDim), DType.F32);
            backend.Permute0213(byColumn, slice, batch, _gridW, c);
            using Tensor relWColumns = new(new TensorShape(_gridW, batch * _heads, _gridW), DType.F32);
            backend.BatchedMatMul(relWColumns, byColumn, _widthTables);
            using Tensor relWBatch = new(new TensorShape(batch, _gridW, _heads, _gridW), DType.F32);
            backend.Permute0213(relWBatch, relWColumns, _gridW, batch, _heads * _gridW);
            using Tensor relWHeads = new(new TensorShape(batch, _heads, _gridW, _gridW), DType.F32);
            backend.Permute0213(relWHeads, relWBatch, _gridW, _heads, _gridW);
            using Tensor relW = relWHeads.IntoShape(new TensorShape(rowQueries, _gridW));

            using Tensor bias2 = new(new TensorShape((long)rowQueries * _gridH, _gridW), DType.F32);
            backend.GatherRows(bias2, relW, _gatherIndex!);
            using Tensor relHFlat = relH.IntoShape(new TensorShape((long)rowQueries * _gridH));
            backend.BroadcastAdd(bias2, relHFlat, rowQueries * _gridH, _gridW);
            using Tensor bias = bias2.IntoShape(new TensorShape(batch, _heads, _gridW, n));

            using Tensor attended4 = new(new TensorShape(batch, _heads, _gridW, _headDim), DType.F32);
            backend.ScaledDotProductAttention(attended4, queryHeads, keyHeads, valueHeads, bias, scale);
            using Tensor attended = attended4.IntoShape(new TensorShape(1, batch * _heads, _gridW, _headDim));
            backend.ScatterSeqHeadMajor(outputHeads, attended, qh * _gridW);
        }

        backend.Permute0213(output, outputHeads, _heads, n, _headDim);
    }

    /// <summary>The tables and index the ops read, for a caller that frees a phase's device copies. The index exists after the first call.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _gatherIndex is null ? [.. _heightTables, _widthTables] : [.. _heightTables, _widthTables, _gatherIndex];

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (Tensor t in _heightTables) t.Dispose();
        _widthTables.Dispose();
        _gatherIndex?.Dispose();
    }

    private void EnsureGatherIndex(IBackend backend, int outputRows, int repeat)
    {
        if (_gatherIndex is not null && _gatherRows == outputRows) return;
        _gatherIndex?.Dispose();
        int[] index = new int[outputRows];
        for (int r = 0; r < outputRows; r++) index[r] = r / repeat;
        _gatherIndex = IndexTensor.Rows(index);
        _gatherRows = outputRows;
    }

    /// <summary>The table entries a grid of edge <paramref name="grid"/> reads, as <c>[q, k, headDim]</c>: entry <c>[q, k]</c> is table row
    /// <c>q − k + grid − 1</c> after the table is linearly resampled to <c>2·grid − 1</c> rows when its length differs (PyTorch
    /// <c>F.interpolate(mode="linear", align_corners=False)</c>, as SAM's <c>get_rel_pos</c> does).</summary>
    internal static float[] IndexRelativePositions(Tensor table, int grid, int headDim)
    {
        if (table.DType != DType.F32 || table.Shape.Rank != 2 || table.Shape[1] != headDim)
            throw new ArgumentException($"A relative-position table must be F32 [L, {headDim}]; got {table.DType} {table.Shape}.", nameof(table));
        int length = (int)table.Shape[0];
        int wanted = 2 * grid - 1;
        ReadOnlySpan<float> source = table.AsSpan<float>();
        float[] resized = new float[wanted * headDim];
        if (length == wanted)
        {
            source.CopyTo(resized);
        }
        else
        {
            double scale = (double)length / wanted;
            for (int i = 0; i < wanted; i++)
            {
                double at = Math.Max(scale * (i + 0.5) - 0.5, 0.0);
                int lo = Math.Min((int)at, length - 1);
                int hi = Math.Min(lo + 1, length - 1);
                float lambda = (float)(at - lo);
                for (int c = 0; c < headDim; c++)
                    resized[i * headDim + c] = (1f - lambda) * source[lo * headDim + c] + lambda * source[hi * headDim + c];
            }
        }

        float[] indexed = new float[grid * grid * headDim];
        for (int q = 0; q < grid; q++)
            for (int k = 0; k < grid; k++)
                Array.Copy(resized, (q - k + grid - 1) * headDim, indexed, (q * grid + k) * headDim, headDim);
        return indexed;
    }

    private static Tensor TransposedSlab(float[] indexed, int q, int grid, int headDim)
    {
        Tensor slab = new(new TensorShape(headDim, grid), DType.F32);
        Span<float> dst = slab.AsSpan<float>();
        for (int c = 0; c < headDim; c++)
            for (int k = 0; k < grid; k++)
                dst[c * grid + k] = indexed[(q * grid + k) * headDim + c];
        return slab;
    }
}
