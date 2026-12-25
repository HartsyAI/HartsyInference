using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>Comfy torus attention for one texture. A query rectangle sees a complete period of keys centered
/// on that rectangle. Change the rotary positions instead of duplicating keys or masking the outer edges.</summary>
internal sealed class QwenMaterialWindows(QwenImageRope rope, int height, int width, int text, int textStart, int block) : IJointAttentionWindows
{
    internal readonly record struct Window(int Start, int Length, int Shift);

    internal static IEnumerable<Window> Partition(int size, int layer)
    {
        int count = Math.Min(size, Math.Max(2, size / 16));
        int step = size / count;
        int phase = (int)(layer * 0.618034 * step) % step;
        for (int i = 0; i < count; i++)
        {
            int start = i * size / count + phase, end = (i + 1) * size / count + phase;
            yield return new Window(start, end - start, (start + end) / 2 - size / 2);
        }
    }

    internal static int Wrap(int position, int size, int shift) =>
        position < shift ? size : position >= shift + size ? -size : 0;

    public Tensor Attend(IBackend backend, AttentionLayer layer, Tensor q, Tensor k, Tensor v)
    {
        int total = text + height * width;
        if (q.Shape[0] != 1 || q.Shape[1] != total || !q.Shape.Equals(k.Shape) || !q.Shape.Equals(v.Shape))
            throw new ArgumentException("Expected one text prefix and one complete material grid.");
        int inner = (int)q.Shape[2];
        float[] positions = QwenImagePosEmbed.JointRows(height, width, text, textStart, true, [], 0, -1);
        Tensor result = new(q.Shape, q.DType);
        try
        {
            // Text queries see the ordinary joint sequence, with no shift.
            using (Tensor prefix = new(new TensorShape(1, text, inner), q.DType))
            {
                backend.SliceRows(prefix, q, 0);
                using Tensor output = Run(backend, layer, prefix, k, v, positions.AsSpan(0, text * 3), positions);
                backend.ScatterRowsGeneric(result, output, 0);
            }
            foreach (Window y in Partition(height, block))
            {
                foreach (Window x in Partition(width, block))
                {
                    float[] keys = (float[])positions.Clone();
                    for (int i = 0; i < total; i++)
                    {
                        keys[i * 3 + 1] += i < text ? y.Shift : Wrap((i - text) / width, height, y.Shift);
                        keys[i * 3 + 2] += i < text ? x.Shift : Wrap((i - text) % width, width, x.Shift);
                    }
                    int count = x.Length * y.Length;
                    float[] queries = new float[count * 3];
                    for (int i = 0; i < count; i++)
                    {
                        queries[i * 3 + 1] = y.Start + i / x.Length - (height - height / 2);
                        queries[i * 3 + 2] = x.Start + i % x.Length - (width - width / 2);
                    }
                    using Tensor part = new(new TensorShape(1, count, inner), q.DType);
                    Transfer(backend, q, part, y, x, gather: true);
                    using Tensor output = Run(backend, layer, part, k, v, queries, keys);
                    Transfer(backend, result, output, y, x, gather: false);
                }
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private Tensor Run(IBackend backend, AttentionLayer layer, Tensor query, Tensor k, Tensor v,
        ReadOnlySpan<float> queries, ReadOnlySpan<float> keys)
    {
        // AttendFlat consumes its operands and rotates keys in place. Always start with unrotated keys.
        using Tensor key = new(k.Shape, k.DType);
        using Tensor value = new(v.Shape, v.DType);
        backend.SliceRows(key, k, 0);
        backend.SliceRows(value, v, 0);
        (Tensor qc, Tensor qs) = rope.WindowTables(queries);
        using (qc)
        using (qs)
        {
            (Tensor kc, Tensor ks) = rope.WindowTables(keys);
            using (kc)
            using (ks)
            {
                AttentionCallContext context = new()
                {
                    QueryRotation = new(QkRotationKind.InterleavedPairs, qc, qs, queries.Length / 3),
                    KeyRotation = new(QkRotationKind.InterleavedPairs, kc, ks, keys.Length / 3)
                };
                return layer.AttendFlat(backend, query, key, value, query.Shape, context);
            }
        }
    }

    // At most four device copies, including a rectangle that crosses both seams.
    private void Transfer(IBackend backend, Tensor full, Tensor part, Window y, Window x, bool gather)
    {
        long inner = full.Shape[2];
        for (int row = 0, rows; row < y.Length; row += rows)
        {
            int top = (y.Start + row) % height;
            rows = Math.Min(y.Length - row, height - top);
            for (int col = 0, cols; col < x.Length; col += cols)
            {
                int left = (x.Start + col) % width;
                cols = Math.Min(x.Length - col, width - left);
                StridedView grid = new([rows, cols * inner], [width * inner, 1], (text + top * width + left) * inner);
                StridedView tile = new([rows, cols * inner], [x.Length * inner, 1], (row * x.Length + col) * inner);
                if (gather) backend.CopyStrided(part, full, new StridedCopySpec(tile, grid));
                else backend.CopyStrided(full, part, new StridedCopySpec(grid, tile));
            }
        }
    }
}
