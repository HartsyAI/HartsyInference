using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.DepthAnything;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>What the dual head predicts, as host arrays: depth and its confidence at the image size, and the ray map (direction and origin, 6 channels) and its confidence
/// at 8× the patch grid.</summary>
public sealed record Da3HeadOutput(int Views, int Height, int Width, float[] Depth, float[] DepthConfidence,
    int RayHeight, int RayWidth, float[] Ray, float[] RayConfidence);

/// <summary>Depth Anything 3's <c>DualDPT</c>: a <see cref="DptHead"/> (norm, reassemble, fusion, output convs) for the depth branch, and a second fusion chain with its own
/// convolutions for the ray branch. Both read the same four taps. A UV sine-cosine position embedding (ratio 0.1) is added after each projection, before the depth output
/// convs, and before the ray output convs. Depth is <c>exp</c> of channel 0 and its confidence <c>exp + 1</c> of channel 1; the ray map is channels 0 to 5 as they are and its
/// confidence <c>exp + 1</c> of channel 6. Only the last of the ray branch's four pyramid levels is used, as upstream does.</summary>
internal sealed class Da3DualHead
{
    private const float PositionRatio = 0.1f;
    private const float NormEps = 1e-5f;   // torch's LayerNorm default
    private const int MaxCachedPositions = 16;

    private readonly int _features;
    private readonly DptHead _main;
    private readonly DptHead.FusionBlock[] _aux = [new(), new(), new(), new()];
    private readonly Tensor?[] _auxConv1W = new Tensor?[5], _auxConv1B = new Tensor?[5];
    private Tensor? _normW, _normB, _auxConv2W, _auxConv2B, _auxLnW, _auxLnB, _auxOutW, _auxOutB;
    private readonly Dictionary<(int, int, int, int, int), float[]> _positions = [];

    public Da3DualHead(Da3Preset preset)
    {
        _features = preset.Features;
        _main = new DptHead(preset.HeadWidth, preset.Features, preset.OutChannels);
    }

    /// <summary>Loads the head from <paramref name="prefix"/> (<c>model.head</c>). The ray branch's LayerNorm is stored once, for the first pyramid level, and shared with the
    /// others; the last level reads it from there when it has no tensor of its own.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        string p = prefix + ".";
        _main.LoadWeights(w, prefix, coarsestHasSkipUnit: false);
        _normW = Dinov2VisionEncoder.F32(w[p + "norm.weight"]);
        _normB = Dinov2VisionEncoder.F32(w[p + "norm.bias"]);
        for (int i = 0; i < 4; i++) _aux[i].LoadWeights(w, $"{p}scratch.refinenet{i + 1}_aux", hasSkipUnit: i < 3);
        for (int j = 0; j < 5; j++)
        {
            _auxConv1W[j] = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv1_aux.3.{j}.weight"]);
            _auxConv1B[j] = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv1_aux.3.{j}.bias"]);
        }
        _auxConv2W = Dinov2VisionEncoder.F32(w[p + "scratch.output_conv2_aux.3.0.weight"]);
        _auxConv2B = Dinov2VisionEncoder.F32(w[p + "scratch.output_conv2_aux.3.0.bias"]);
        string ln = w.ContainsKey(p + "scratch.output_conv2_aux.3.2.weight") ? "3" : "0";
        _auxLnW = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv2_aux.{ln}.2.weight"]);
        _auxLnB = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv2_aux.{ln}.2.bias"]);
        _auxOutW = Dinov2VisionEncoder.F32(w[p + "scratch.output_conv2_aux.3.5.weight"]);
        _auxOutB = Dinov2VisionEncoder.F32(w[p + "scratch.output_conv2_aux.3.5.bias"]);
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _main.EnumerateWeights()) yield return t;
        foreach (DptHead.FusionBlock f in _aux) foreach (Tensor t in f.EnumerateWeights()) yield return t;
        Tensor?[] rest = [_normW, _normB, _auxConv2W, _auxConv2B, _auxLnW, _auxLnB, _auxOutW, _auxOutB, .. _auxConv1W, .. _auxConv1B];
        foreach (Tensor? t in rest) if (t is not null) yield return t;
    }

    /// <summary>Decodes the backbone's four taps (<c>[views, gridH·gridW, 2C]</c>) for an image of <paramref name="imageHeight"/>×<paramref name="imageWidth"/>.
    /// <paramref name="tap"/> receives named intermediates for the parity harness.</summary>
    public Da3HeadOutput Forward(IBackend backend, Tensor[] patchFeatures, int gridH, int gridW, int imageHeight, int imageWidth, Action<string, Tensor>? tap = null)
    {
        int views = (int)patchFeatures[0].Shape[0];
        Tensor[] normed = new Tensor[4];
        try
        {
            for (int i = 0; i < 4; i++)
            {
                normed[i] = new Tensor(patchFeatures[i].Shape, DType.F32);
                backend.LayerNorm(normed[i], patchFeatures[i], _normW!, _normB!, NormEps);
            }
            Tensor[] layers = _main.Reassemble(backend, normed, gridH, gridW, x => AddPosition(backend, x, imageHeight, imageWidth), tap);
            Tensor[] rn = _main.Unify(backend, layers, tap);

            // Both chains read the same four features; the depth chain takes them over.
            Tensor aux = DptHead.Fuse(backend, rn, _aux, _features, tap, "_aux", ownsRn: false);
            Tensor path = DptHead.Fuse(backend, rn, _main.Refinenets, _features, tap);
            using Tensor logits = _main.OutputConvs(backend, path, gridH * 14, gridW * 14, up => AddPosition(backend, up, imageHeight, imageWidth));
            tap?.Invoke("depth_logits", logits);
            using Tensor rayLogits = RayBranch(backend, aux, imageHeight, imageWidth, tap);
            tap?.Invoke("ray_logits", rayLogits);
            return Read(logits, rayLogits, views);
        }
        finally
        {
            foreach (Tensor? t in normed) t?.Dispose();
        }
    }

    // The ray branch after its fusion chain: five plain 3×3 convs, position embedding, 3×3 → 32, LayerNorm over channels, ReLU, 1×1 → 7.
    private Tensor RayBranch(IBackend backend, Tensor fused, int imageHeight, int imageWidth, Action<string, Tensor>? tap)
    {
        Tensor x = fused;
        for (int j = 0; j < 5; j++)
        {
            Tensor w = _auxConv1W[j]!;
            Tensor next = new(new TensorShape(x.Shape[0], w.Shape[0], x.Shape[2], x.Shape[3]), DType.F32);
            backend.Conv2D(next, x, w, _auxConv1B[j]!, 1, 1, 1, 1);
            x.Dispose();
            x = next;
        }
        tap?.Invoke("aux_out1", x);
        AddPosition(backend, x, imageHeight, imageWidth);

        int views = (int)x.Shape[0], height = (int)x.Shape[2], width = (int)x.Shape[3], hidden = (int)_auxConv2W!.Shape[0];
        Tensor conv = new(new TensorShape(views, hidden, height, width), DType.F32);
        backend.Conv2D(conv, x, _auxConv2W!, _auxConv2B!, 1, 1, 1, 1);
        x.Dispose();

        // LayerNorm over the channels of each pixel: channels last, normalise, channels first.
        int pixels = height * width;
        using Tensor rows = new(new TensorShape(views, pixels, hidden), DType.F32);
        backend.Transpose2D(rows, conv.Reshape(new TensorShape(views, hidden, pixels)), hidden, pixels);
        conv.Dispose();
        using Tensor normedRows = new(rows.Shape, DType.F32);
        backend.LayerNorm(normedRows, rows, _auxLnW!, _auxLnB!, NormEps);
        Tensor channelFirst = new(new TensorShape(views, hidden, pixels), DType.F32);
        backend.Transpose2D(channelFirst, normedRows, pixels, hidden);
        Tensor activated = new(channelFirst.Shape, DType.F32);
        backend.LeakyRelu(activated, channelFirst, 0f);
        channelFirst.Dispose();
        using Tensor grid = activated.IntoShape(new TensorShape(views, hidden, height, width));
        Tensor logits = new(new TensorShape(views, _auxOutW!.Shape[0], height, width), DType.F32);
        backend.Conv2D(logits, grid, _auxOutW!, _auxOutB!, 1, 1, 0, 0);
        return logits;
    }

    private static unsafe Da3HeadOutput Read(Tensor logits, Tensor rayLogits, int views)
    {
        int height = (int)logits.Shape[2], width = (int)logits.Shape[3], plane = height * width;
        float[] depth = new float[views * plane], confidence = new float[views * plane];
        float* l = (float*)logits.DataPointer;
        for (int v = 0; v < views; v++)
        {
            for (int p = 0; p < plane; p++)
            {
                depth[v * plane + p] = MathF.Exp(l[((long)v * 2) * plane + p]);
                confidence[v * plane + p] = MathF.Exp(l[((long)v * 2 + 1) * plane + p]) + 1f;
            }
        }

        int rayHeight = (int)rayLogits.Shape[2], rayWidth = (int)rayLogits.Shape[3], rayPlane = rayHeight * rayWidth;
        float[] ray = new float[views * rayPlane * 6], rayConfidence = new float[views * rayPlane];
        float* r = (float*)rayLogits.DataPointer;
        for (int v = 0; v < views; v++)
        {
            for (int p = 0; p < rayPlane; p++)
            {
                for (int c = 0; c < 6; c++) ray[((long)v * rayPlane + p) * 6 + c] = r[((long)v * 7 + c) * rayPlane + p];
                rayConfidence[v * rayPlane + p] = MathF.Exp(r[((long)v * 7 + 6) * rayPlane + p]) + 1f;
            }
        }
        return new Da3HeadOutput(views, height, width, depth, confidence, rayHeight, rayWidth, ray, rayConfidence);
    }

    // x [views, C, h, w] += 0.1 · the UV sine-cosine embedding of its grid, for an image of the given size (upstream _add_pos_embed). In place.
    private void AddPosition(IBackend backend, Tensor x, int imageHeight, int imageWidth)
    {
        int views = (int)x.Shape[0], channels = (int)x.Shape[1], height = (int)x.Shape[2], width = (int)x.Shape[3];
        (int, int, int, int, int) key = (channels, height, width, imageHeight, imageWidth);
        if (!_positions.TryGetValue(key, out float[]? embedding))
        {
            if (_positions.Count >= MaxCachedPositions) _positions.Clear();   // a run uses a handful of shapes; a long-lived service must not keep every size it saw
            _positions[key] = embedding = PositionEmbedding(channels, width, height, imageWidth, imageHeight);
        }
        using Tensor table = new(x.Shape, DType.F32);
        Span<float> dst = table.AsSpan<float>();
        for (int v = 0; v < views; v++) embedding.CopyTo(dst.Slice(v * embedding.Length, embedding.Length));
        backend.Add(x, x, table);
    }

    /// <summary>The UV position embedding <c>[channels, height, width]</c>, already scaled by 0.1 (upstream <c>create_uv_grid</c> and <c>position_grid_to_embed</c>, omega₀ = 100):
    /// the grid spans the image's aspect ratio normalised by its diagonal; the first half of the channels embed the horizontal coordinate, the second half the vertical, each
    /// as <c>[sin | cos]</c> of coordinate / 100^(k / (channels/4)).</summary>
    internal static float[] PositionEmbedding(int channels, int width, int height, int imageWidth, int imageHeight)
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
                    embedding[k * plane + at] = MathF.Sin(u) * PositionRatio;
                    embedding[(quarter + k) * plane + at] = MathF.Cos(u) * PositionRatio;
                    embedding[(half + k) * plane + at] = MathF.Sin(v) * PositionRatio;
                    embedding[(half + quarter + k) * plane + at] = MathF.Cos(v) * PositionRatio;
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
