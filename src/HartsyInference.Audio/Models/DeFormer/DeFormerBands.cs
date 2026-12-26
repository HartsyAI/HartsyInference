using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.DeFormer;

internal sealed partial class DeFormerNetwork
{
    // Skip activations use [frequency, time, channels]. The first input and last readout use [channels, frequency, time].
    private sealed record Level(int[] Original, int[] Reduced, float[] Skip)
    {
        internal int Bins => Reduced.Sum();
    }

    private static int Stride(int band) => 1 << (2 * band);

    private Level Encode(float[] input, int level, int channels, int width, int bins, out float[] latent, CancellationToken cancel)
    {
        int low = (int)Math.Ceiling(bins * 0.175);
        int mid = (int)Math.Ceiling(bins * (0.175 + 0.392));
        int[] original = [low, mid - low, bins - mid];
        int[] reduced = new int[3];
        for (int b = 0; b < 3; b++) reduced[b] = (original[b] + Stride(b) - 1) / Stride(b);
        int total = reduced.Sum();
        using Tensor skip = new(new TensorShape(1, width, total, Time), DType.F32);
        int src = 0;
        int dst = 0;
        for (int band = 0; band < 3; band++)
        {
            cancel.ThrowIfCancellationRequested();
            int n = original[band];
            int size = reduced[band];
            int stride = Stride(band);
            int padded = band == 0 ? n + 2 : size * stride;
            using Tensor part = new(new TensorShape(1, channels, padded, Time), DType.F32);
            Span<float> values = part.AsSpan<float>();
            values.Clear();
            int before = (padded - n) / 2;
            for (int c = 0; c < channels; c++)
            {
                int offset = (c * padded + before) * Time;
                if (level == 0) input.AsSpan((c * bins + src) * Time, n * Time).CopyTo(values[offset..]);
                else
                {
                    for (int j = 0; j < n * Time; j++)
                        values[offset + j] = input[(src * Time + j) * channels + c];
                }
            }
            string prefix = $"encoder.{level}.band_convs.{band}";
            using Tensor convolved = new(new TensorShape(1, width, size, Time), DType.F32);
            _backend.Conv2D(convolved, part, _weights[prefix + ".weight"], _weights[prefix + ".bias"], stride, 1, 0, 0);
            using Tensor rows = new(new TensorShape(size, width, Time), DType.F32);
            _backend.Permute0213(rows, convolved, width, size, Time);
            for (int i = 0; i < 3 - band; i++)
            {
                cancel.ThrowIfCancellationRequested();
                Mix(rows, $"encoder.{level}.band_mixers.{band}.layers.{i}", size, width);
            }
            using Tensor activated = new(rows.Shape, DType.F32);
            _backend.GeluErf(activated, rows);
            using Tensor ordered = new(convolved.Shape, DType.F32);
            _backend.Permute0213(ordered, activated, size, width, Time);
            ReadOnlySpan<float> data = ordered.AsReadOnlySpan<float>();
            Span<float> joined = skip.AsSpan<float>();
            for (int c = 0; c < width; c++)
                data.Slice(c * size * Time, size * Time).CopyTo(joined[((c * total + dst) * Time)..]);
            src += n;
            dst += size;
        }
        string merge = $"encoder.{level}.merge";
        using Tensor output = new(skip.Shape, DType.F32);
        _backend.Conv2D(output, skip, _weights[merge + ".weight"], _weights[merge + ".bias"], 1, 1, 1, 1);
        latent = ToRows(output, width, total);
        return new Level(original, reduced, ToRows(skip, width, total));
    }

    private float[] ToRows(Tensor input, int width, int bins)
    {
        using Tensor rows = new(new TensorShape(bins * Time, width), DType.F32);
        _backend.Transpose2D(rows, input, width, bins * Time);
        return rows.AsReadOnlySpan<float>().ToArray();
    }

    private void Mix(Tensor input, string name, int batch, int width)
    {
        int hidden = width / 4;
        using Tensor norm = new(input.Shape, DType.F32);
        _backend.GroupNorm(norm, input, _weights[name + ".norm_in.weight"], _weights[name + ".norm_in.bias"], 1, 1e-5f);
        using Tensor expanded = new(new TensorShape(batch, 2 * hidden, Time), DType.F32);
        Convolve("expand", expanded, norm, 1, 1);
        using Tensor first = new(new TensorShape(batch, hidden, Time), DType.F32);
        using Tensor second = new(first.Shape, DType.F32);
        _backend.Split([first, second], expanded, 1);
        using Tensor gate = new(first.Shape, DType.F32);
        _backend.Sigmoid(gate, second);
        using Tensor gated = new(first.Shape, DType.F32);
        _backend.Mul(gated, first, gate);
        using Tensor depth = new(first.Shape, DType.F32);
        Convolve("depthwise", depth, gated, 1, hidden);
        using Tensor activated = new(first.Shape, DType.F32);
        _backend.GroupNormSilu(activated, depth, _weights[name + ".norm_hidden.weight"], _weights[name + ".norm_hidden.bias"], 1, 1e-5f);
        using Tensor residual = new(input.Shape, DType.F32);
        Convolve("project", residual, activated, 0, 1);
        _backend.Add(input, input, residual);

        void Convolve(string layer, Tensor output, Tensor source, int pad, int groups) =>
            _backend.Conv1d(output, source, _weights[$"{name}.{layer}.weight"], _weights[$"{name}.{layer}.bias"], 1, pad, pad, 1, groups);
    }

    private float[] Fuse(float[] source, Level level, int index, int width, Positions positions, CancellationToken cancel)
    {
        int size = Math.Max(1, BatchRows / (2 * Time));
        string name = $"fusions.{index}";
        int line = width * Time;
        float[] fused = new float[source.Length];
        for (int start = 0; start < level.Bins; start += size)
        {
            cancel.ThrowIfCancellationRequested();
            int count = Math.Min(size, level.Bins - start);
            using Tensor pair = new(new TensorShape(count * 2 * Time, width), DType.F32);
            Span<float> packed = pair.AsSpan<float>();
            for (int i = 0; i < count; i++)
            {
                source.AsSpan((start + i) * line, line).CopyTo(packed[(2 * i * line)..]);
                level.Skip.AsSpan((start + i) * line, line).CopyTo(packed[((2 * i + 1) * line)..]);
            }
            Attention(name + ".attn", pair, positions);
            FeedForward(name + ".mlp", pair);
            using Tensor channels = new(new TensorShape(count * Time, 2 * width), DType.F32);
            _backend.Permute0213(channels, pair, 2, Time, width);
            using Tensor projected = new(new TensorShape(count * Time, width), DType.F32);
            Project(name + ".proj", projected, channels);
            projected.AsReadOnlySpan<float>().CopyTo(fused.AsSpan(start * line));
        }
        return fused;
    }

    private float[] Upsample(string prefix, float[] input, Level level, int channels, int width, CancellationToken cancel)
    {
        int total = level.Original.Sum();
        using Tensor joined = new(new TensorShape(1, width, total, Time), DType.F32);
        int src = 0;
        int dst = 0;
        for (int b = 0; b < 3; b++)
        {
            cancel.ThrowIfCancellationRequested();
            int n = level.Reduced[b];
            int target = level.Original[b];
            int stride = Stride(b);
            int trim = b == 0 ? 1 : (n * stride - target) / 2;
            using Tensor rows = new(new TensorShape(n * Time, channels), DType.F32);
            input.AsSpan(src * Time * channels, n * Time * channels).CopyTo(rows.AsSpan<float>());
            using Tensor band = new(new TensorShape(1, channels, n, Time), DType.F32);
            _backend.Transpose2D(band, rows, n * Time, channels);
            using Tensor result = new(new TensorShape(1, width, target, Time), DType.F32);
            string conv = $"{prefix}.band_convs.{b}";
            _backend.ConvTranspose2d(result, band, _weights[conv + ".weight"], _weights[conv + ".bias"], stride, 1, trim, 0);
            ReadOnlySpan<float> data = result.AsReadOnlySpan<float>();
            Span<float> values = joined.AsSpan<float>();
            for (int c = 0; c < width; c++)
                data.Slice(c * target * Time, target * Time).CopyTo(values[((c * total + dst) * Time)..]);
            src += n;
            dst += target;
        }
        return width == 4 ? joined.AsReadOnlySpan<float>().ToArray() : ToRows(joined, width, total);
    }
}
