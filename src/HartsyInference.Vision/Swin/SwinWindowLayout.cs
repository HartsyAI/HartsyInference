using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Swin;

/// <summary>Where every token of an <c>h × w</c> grid sits once the grid is zero-padded to whole windows, rolled back by the cyclic shift and cut into
/// <c>ws × ws</c> windows, as two row-index tables, with the shifted blocks' attention masks. Window slots are ordered window by window, row-major
/// inside each. Blocks of one stage share a layout: it depends on the grid, the window and the shift only.</summary>
internal sealed class SwinWindowLayout : IDisposable
{
    private const float ExcludedScore = -100f;

    private readonly int _ws, _windowsHigh, _windowsWide, _tokens;
    private readonly Tensor _toWindows;   // [windows · ws²]: the token of each slot, or the zero row after the last token
    private readonly Tensor _toTokens;    // [h · w]: the slot of each token
    private readonly Tensor? _right, _bottom, _corner;   // [ws², ws²] masks of the last column, the last row and the window in both

    public SwinWindowLayout(int h, int w, int ws, int shift)
    {
        _ws = ws;
        _tokens = h * w;
        _windowsHigh = (h + ws - 1) / ws;
        _windowsWide = (w + ws - 1) / ws;
        int hp = _windowsHigh * ws, wp = _windowsWide * ws;
        int[] toWindows = new int[hp * wp], toTokens = new int[_tokens];
        for (int slot = 0; slot < toWindows.Length; slot++)
        {
            int window = slot / (ws * ws), local = slot % (ws * ws);
            int y = (window / _windowsWide * ws + local / ws + shift) % hp, x = (window % _windowsWide * ws + local % ws + shift) % wp;
            bool inside = y < h && x < w;
            toWindows[slot] = inside ? y * w + x : _tokens;
            if (inside) toTokens[y * w + x] = slot;
        }
        _toWindows = IndexTensor.Rows(toWindows);
        _toTokens = IndexTensor.Rows(toTokens);
        if (shift == 0) return;
        _right = ShiftMask(ws, shift, rows: false, columns: true);
        _bottom = ShiftMask(ws, shift, rows: true, columns: false);
        _corner = ShiftMask(ws, shift, rows: true, columns: true);
    }

    /// <summary>Number of windows.</summary>
    public int Windows => _windowsHigh * _windowsWide;

    /// <summary>Token slots over all windows, padding included.</summary>
    public int Slots => Windows * _ws * _ws;

    /// <summary><c>[1, h·w, dim]</c> tokens as <c>[1, windows·ws², dim]</c> in window order; padded slots are zero.</summary>
    public Tensor ToWindows(IBackend backend, Tensor tokens, int dim)
    {
        Tensor windows = new(new TensorShape(1, Slots, dim), DType.F32);
        if (Slots == _tokens)
        {
            backend.GatherRows(windows, tokens, _toWindows);
            return windows;
        }
        using Tensor withZeroRow = new(new TensorShape(1, _tokens + 1, dim), DType.F32);
        StridedCopies.ScatterAxis(backend, withZeroRow, tokens, 1, 0);   // a fresh tensor is zero, so the last row stays zero
        backend.GatherRows(windows, withZeroRow, _toWindows);
        return windows;
    }

    /// <summary>The inverse of <see cref="ToWindows"/>: the padding is dropped.</summary>
    public Tensor ToTokens(IBackend backend, Tensor windows, int dim)
    {
        Tensor tokens = new(new TensorShape(1, _tokens, dim), DType.F32);
        backend.GatherRows(tokens, windows, _toTokens);
        return tokens;
    }

    /// <summary>The additive score mask <c>[windows, heads, ws², ws²]</c>: each head's relative-position bias from its <c>[(2·ws−1)², heads]</c> table, plus
    /// −100 between positions a cyclic shift brought together from different sides of the image.</summary>
    public Tensor AttentionMask(IBackend backend, Tensor biasTable, Tensor relativeIndex, int heads)
    {
        int area = _ws * _ws;
        using Tensor perPair = new(new TensorShape(area * area, heads), DType.F32);
        backend.GatherRows(perPair, biasTable, relativeIndex);
        Tensor mask = new(new TensorShape(Windows, heads, area, area), DType.F32);
        backend.CopyStrided(mask, perPair, StridedCopySpec.Gather(StridedView.Of([area, area, heads]).Permute([2, 0, 1]).Broadcast(0, Windows)));
        if (_right is null) return mask;
        StridedView grid = StridedView.Of([_windowsHigh, _windowsWide, heads, area, area]);
        int lastRow = _windowsHigh - 1, lastColumn = _windowsWide - 1;
        if (lastRow > 0) Exclude(backend, mask, grid.Slice(1, lastColumn, 1).Slice(0, 0, lastRow), _right);
        if (lastColumn > 0) Exclude(backend, mask, grid.Slice(0, lastRow, 1).Slice(1, 0, lastColumn), _bottom!);
        Exclude(backend, mask, grid.Slice(0, lastRow, 1).Slice(1, lastColumn, 1), _corner!);
        return mask;
    }

    public void Dispose()
    {
        _toWindows.Dispose();
        _toTokens.Dispose();
        _right?.Dispose();
        _bottom?.Dispose();
        _corner?.Dispose();
    }

    private static void Exclude(IBackend backend, Tensor mask, StridedView windows, Tensor pattern) =>
        backend.AccumulateStrided(mask, pattern, new StridedCopySpec(windows,
            StridedView.Of(pattern.Shape).Broadcast(0, windows[2]).Broadcast(0, windows[1]).Broadcast(0, windows[0])));

    /// <summary>The mask of a window the shift wraps across rows, columns or both: the last <paramref name="shift"/> positions of a wrapped axis come from
    /// the other side of the image.</summary>
    private static Tensor ShiftMask(int ws, int shift, bool rows, bool columns)
    {
        int area = ws * ws, edge = ws - shift;
        Tensor mask = new(new TensorShape(area, area), DType.F32);
        Span<float> values = mask.AsSpan<float>();
        for (int i = 0; i < area; i++)
            for (int j = 0; j < area; j++)
            {
                bool apart = rows && i / ws >= edge != j / ws >= edge || columns && i % ws >= edge != j % ws >= edge;
                values[i * area + j] = apart ? ExcludedScore : 0f;
            }
        return mask;
    }
}
