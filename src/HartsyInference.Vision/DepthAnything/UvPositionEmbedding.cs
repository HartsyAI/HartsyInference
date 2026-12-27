using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.DepthAnything;

/// <summary>The UV sine-cosine position embedding the DPT heads of Depth Anything 3 and of other multi-view networks add to their feature maps (upstream <c>create_uv_grid</c> and <c>position_grid_to_embed</c>,
/// omega₀ = 100, scaled by 0.1). One instance caches the tables of the last few shapes it was asked for; it is not thread-safe.</summary>
internal sealed class UvPositionEmbedding
{
    private const float Ratio = 0.1f;
    private const int MaxCached = 16;

    private readonly Dictionary<(int, int, int, int, int), float[]> _tables = [];

    internal void Clear() => _tables.Clear();

    /// <summary><paramref name="x"/> <c>[views, C, h, w]</c> += 0.1 · the embedding of its grid, for an image of the given size (upstream <c>_add_pos_embed</c>). In place.</summary>
    public void Add(IBackend backend, Tensor x, int imageHeight, int imageWidth)
    {
        int views = (int)x.Shape[0], channels = (int)x.Shape[1], height = (int)x.Shape[2], width = (int)x.Shape[3];
        (int, int, int, int, int) key = (channels, height, width, imageHeight, imageWidth);
        if (!_tables.TryGetValue(key, out float[]? embedding))
        {
            if (_tables.Count >= MaxCached) _tables.Clear();   // a run uses a handful of shapes; a long-lived service must not keep every size it saw
            _tables[key] = embedding = Build(channels, width, height, imageWidth, imageHeight);
        }
        using Tensor table = new(x.Shape, DType.F32);
        Span<float> dst = table.AsSpan<float>();
        for (int v = 0; v < views; v++) embedding.CopyTo(dst.Slice(v * embedding.Length, embedding.Length));
        backend.Add(x, x, table);
    }

    /// <summary>The embedding <c>[channels, height, width]</c>, already scaled by 0.1: the grid spans the image's aspect ratio normalised by its diagonal; the first half of the
    /// channels embed the horizontal coordinate, the second half the vertical, each as <c>[sin | cos]</c> of coordinate / 100^(k / (channels/4)).</summary>
    public static float[] Build(int channels, int width, int height, int imageWidth, int imageHeight)
    {
        if (channels % 4 != 0) throw new ArgumentException($"The position embedding needs a multiple of 4 channels; got {channels}.", nameof(channels));
        double aspect = (double)imageWidth / imageHeight, diagonal = Math.Sqrt(aspect * aspect + 1.0);
        double spanX = aspect / diagonal, spanY = 1.0 / diagonal;
        double[] xs = Linspace(-spanX * (width - 1) / width, spanX * (width - 1) / width, width);
        double[] ys = Linspace(-spanY * (height - 1) / height, spanY * (height - 1) / height, height);

        int half = channels / 2, quarter = channels / 4;
        float[] frequency = new float[quarter];
        for (int k = 0; k < quarter; k++) frequency[k] = 1f / MathF.Pow(100f, k / (float)quarter);
        float[] embedding = new float[channels * height * width];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int k = 0; k < quarter; k++)
                {
                    float u = (float)xs[x] * frequency[k], v = (float)ys[y] * frequency[k];
                    long at = (long)y * width + x, plane = (long)height * width;
                    embedding[k * plane + at] = MathF.Sin(u) * Ratio;
                    embedding[(quarter + k) * plane + at] = MathF.Cos(u) * Ratio;
                    embedding[(half + k) * plane + at] = MathF.Sin(v) * Ratio;
                    embedding[(half + quarter + k) * plane + at] = MathF.Cos(v) * Ratio;
                }
            }
        }
        return embedding;
    }

    private static double[] Linspace(double start, double end, int count)
    {
        double[] values = new double[count];
        for (int i = 0; i < count; i++) values[i] = count == 1 ? start : start + (end - start) * i / (count - 1);
        return values;
    }
}
