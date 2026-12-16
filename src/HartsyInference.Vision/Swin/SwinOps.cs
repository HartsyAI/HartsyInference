using System.Collections.Concurrent;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Swin;

/// <summary>Shared Swin-Transformer block math (Liu et al. 2021): shifted-window multi-head self-attention with
/// relative-position bias, the post-attention MLP, and the 2× patch merging between stages. Token grids are
/// <c>[1, H·W, C]</c> row-major; the window-attention core runs as one batched SDPA (windows = batch) with the
/// relative-position bias and the cyclic-shift region mask folded into an additive score mask. Every step is a backend
/// op, so on a device backend the tokens never pass through the host. Weight layouts and key names are owned by each
/// caller.</summary>
internal static class SwinOps
{
    private static readonly ConcurrentDictionary<int, Tensor> _relativeIndices = new();

    /// <summary>One Swin block's projections: the separate q/k/v layout (callers split fused qkv at load).</summary>
    internal sealed class BlockWeights
    {
        public Tensor? LnBeforeW, LnBeforeB, QW, QB, KW, KB, VW, VB, RelBiasTable, OW, OB, LnAfterW, LnAfterB, Fc1W, Fc1B, Fc2W, Fc2B;
    }

    /// <summary>One Swin block: pre-norm windowed attention with residual, then a post-norm MLP with residual. Input and output are
    /// <c>[1, h·w, dim]</c>; <paramref name="layout"/> is the stage's window layout, built with shift 0 for regular windows or ws/2 for shifted ones.</summary>
    public static Tensor Block(IBackend backend, Tensor input, int dim, int heads, int ws, SwinWindowLayout layout, float eps, BlockWeights blk)
    {
        int tokens = (int)input.Shape[1];
        Tensor normed = new(input.Shape, DType.F32);
        backend.LayerNorm(normed, input, blk.LnBeforeW!, blk.LnBeforeB!, eps);
        Tensor windows = layout.ToWindows(backend, normed, dim);
        normed.Dispose();
        Tensor context = WindowAttention(backend, windows, dim, heads, ws, layout, blk);
        windows.Dispose();
        Tensor attended = layout.ToTokens(backend, context, dim);
        context.Dispose();

        // o_proj + residual (fresh output tensor: backend.Add does not support aliasing an input)
        Tensor oProj = Project(backend, attended, blk.OW!, blk.OB!, tokens);
        attended.Dispose();
        Tensor attnRes = new(oProj.Shape, DType.F32);
        backend.Add(attnRes, oProj, input);
        oProj.Dispose();

        // MLP branch (post-norm residual)
        Tensor lnA = new(attnRes.Shape, DType.F32);
        backend.LayerNorm(lnA, attnRes, blk.LnAfterW!, blk.LnAfterB!, eps);
        Tensor fc1 = Project(backend, lnA, blk.Fc1W!, blk.Fc1B!, tokens);
        lnA.Dispose();
        backend.GeluErf(fc1, fc1);
        Tensor fc2 = Project(backend, fc1, blk.Fc2W!, blk.Fc2B!, tokens);
        fc1.Dispose();
        Tensor outT = new(fc2.Shape, DType.F32);
        backend.Add(outT, fc2, attnRes);
        fc2.Dispose();
        attnRes.Dispose();
        return outT;
    }

    /// <summary>Swin patch merging: 2×2 neighbour concat in the order (row0,col0),(row1,col0),(row0,col1),(row1,col1),
    /// then LayerNorm(4C) and a bias-free linear 4C→2C. Odd grids are zero-padded bottom/right first.</summary>
    public static Tensor PatchMerging(IBackend backend, Tensor x, int h, int w, int dim, Tensor normW, Tensor normB, Tensor reductionW, float eps)
    {
        int nh = (h + 1) / 2, nw = (w + 1) / 2;
        using Tensor merged = new(new TensorShape(1, (long)nh * nw, 4 * dim), DType.F32);
        StridedCopySpec neighbours = StridedCopySpec.Gather(StridedView.Of([nh, 2, nw, 2, dim]).Permute([0, 2, 3, 1, 4]));
        if (h % 2 == 0 && w % 2 == 0)
        {
            backend.CopyStrided(merged, x, neighbours);
        }
        else
        {
            using Tensor grid = new(new TensorShape(h, w, dim), DType.F32);
            backend.CopyStrided(grid, x, StridedCopySpec.Gather(StridedView.Of(grid.Shape)));
            using Tensor even = new(new TensorShape(2 * nh, 2 * nw, dim), DType.F32);
            backend.Pad(even, grid, new PadSpec(PadMode.Zero, [0, 0, 0], [h % 2, w % 2, 0]));
            backend.CopyStrided(merged, even, neighbours);
        }
        using Tensor normed = new(merged.Shape, DType.F32);
        backend.LayerNorm(normed, merged, normW, normB, eps);
        Tensor reduced = new(new TensorShape(1, (long)nh * nw, 2 * dim), DType.F32);
        backend.Linear(reduced, normed, reductionW, null);
        return reduced;
    }

    /// <summary>LayerNorm over the channel axis of a token grid, then the transpose to <c>[1, C, H, W]</c>.</summary>
    public static Tensor LayerNormToNchw(IBackend backend, Tensor tokens, int h, int w, int dim, Tensor normW, Tensor normB, float eps)
    {
        using Tensor normed = new(tokens.Shape, DType.F32);
        backend.LayerNorm(normed, tokens, normW, normB, eps);
        Tensor map = new(new TensorShape(1, dim, h, w), DType.F32);
        backend.Transpose2D(map, normed, h * w, dim);
        return map;
    }

    /// <summary>Transposes <c>[1, C, H, W]</c> to the token grid <c>[1, H·W, C]</c>.</summary>
    public static Tensor ChannelsToTokens(IBackend backend, Tensor chw, int c, int hw)
    {
        Tensor tokens = new(new TensorShape(1, hw, c), DType.F32);
        backend.Transpose2D(tokens, chw, c, hw);
        return tokens;
    }

    /// <summary>Zero-pads a <c>[1, C, H, W]</c> image bottom/right to multiples of <paramref name="ps"/>; returns the input itself when already aligned.</summary>
    public static Tensor PadToMultiple(IBackend backend, Tensor img, int ps, out int pH, out int pW)
    {
        int c = (int)img.Shape[1], h = (int)img.Shape[2], w = (int)img.Shape[3];
        int padB = (ps - h % ps) % ps, padR = (ps - w % ps) % ps;
        pH = h + padB; pW = w + padR;
        if (padB == 0 && padR == 0) return img;
        Tensor padded = new(new TensorShape(1, c, pH, pW), DType.F32);
        backend.Pad(padded, img, new PadSpec(PadMode.Zero, [0, 0, 0, 0], [0, 0, padB, padR]));
        return padded;
    }

    /// <summary>Flattened <c>(2·ws−1)²</c>-table index for every query/key pair of one window (row-major <c>[ws², ws²]</c>).</summary>
    public static int[] RelativePositionIndex(int ws)
    {
        int n = ws * ws;
        int[] coordsY = new int[n], coordsX = new int[n];
        for (int y = 0; y < ws; y++)
            for (int x = 0; x < ws; x++)
            {
                coordsY[y * ws + x] = y;
                coordsX[y * ws + x] = x;
            }
        int[] index = new int[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                int ry = coordsY[i] - coordsY[j] + ws - 1;
                int rx = coordsX[i] - coordsX[j] + ws - 1;
                index[i * n + j] = ry * (2 * ws - 1) + rx;
            }
        return index;
    }

    private static Tensor Project(IBackend backend, Tensor input, Tensor weight, Tensor? bias, int rows)
    {
        Tensor output = new(new TensorShape(1, rows, weight.Shape[0]), DType.F32);
        backend.Linear(output, input, weight, bias);
        return output;
    }

    /// <summary>Batched windowed multi-head self-attention over tokens already in window order, <c>[1, windows·ws², dim]</c> in and out: the windows
    /// are the SDPA batch, and the relative-position bias and the shift mask are one additive mask <c>[windows, heads, ws², ws²]</c>.</summary>
    private static Tensor WindowAttention(IBackend backend, Tensor windows, int dim, int heads, int ws, SwinWindowLayout layout, BlockWeights blk)
    {
        int hd = dim / heads, area = ws * ws, count = layout.Windows;
        Tensor q = HeadMajor(blk.QW!, blk.QB!), k = HeadMajor(blk.KW!, blk.KB!), v = HeadMajor(blk.VW!, blk.VB!);
        using Tensor mask = layout.AttentionMask(backend, blk.RelBiasTable!, RelativeIndexTensor(ws), heads);
        using Tensor attn = AttentionLayer.Shared(heads, hd, computeDType: DType.F32)
            .AttendHeadMajorOperands(backend, q, k, v, new AttentionCallContext { Bias = mask });
        Tensor context = new(new TensorShape(1, layout.Slots, dim), DType.F32);
        backend.Permute0213(context, attn, heads, area, hd);
        return context;

        Tensor HeadMajor(Tensor weight, Tensor bias)
        {
            using Tensor projected = Project(backend, windows, weight, bias, layout.Slots);
            Tensor split = new(new TensorShape(count, heads, area, hd), DType.F32);
            backend.Permute0213(split, projected, area, heads, hd);
            return split;
        }
    }

    /// <summary><see cref="RelativePositionIndex"/> as the index operand of a row gather, kept for the process: there is one per window size.</summary>
    private static Tensor RelativeIndexTensor(int ws) => _relativeIndices.GetOrAdd(ws, static size => IndexTensor.Rows(RelativePositionIndex(size)));
}
