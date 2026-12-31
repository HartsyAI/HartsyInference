using System.Buffers;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Inkling's block residuals attend to normalized values as well as normalized keys.</summary>
internal static class Inkling2Ops
{
    internal static Tensor Weight(IReadOnlyDictionary<string, Tensor> weights, string key, int rows, int width = 0)
    {
        if (!weights.TryGetValue(key, out Tensor? tensor))
            throw new InvalidDataException($"Inkling 2 is missing {key}.");
        if (width == 0 ? tensor.Shape.Rank != 1 || tensor.Shape[0] != rows :
            tensor.Shape.Rank != 2 || tensor.Shape[0] != rows || tensor.Shape[1] != width)
            throw new InvalidDataException($"Inkling 2 {key} has shape {tensor.Shape}, expected {rows} rows of width {Math.Max(1, width)}.");
        return tensor;
    }

    internal static Tensor Linear(IBackend backend, Tensor x, Tensor weight)
    {
        Tensor result = new(new TensorShape(x.Shape[0], weight.Shape[0]), DType.F32);
        try
        {
            backend.Linear(result, x, weight, null);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    internal static void Normalize(ReadOnlySpan<float> x, Span<float> result, float eps = 1e-6f)
    {
        float scale = 1f / MathF.Sqrt(HostMath.Dot(x, x) / x.Length + eps);
        for (int i = 0; i < x.Length; i++) result[i] = x[i] * scale;
    }

    internal static Tensor Normalize(Tensor input)
    {
        Tensor result = new(input.Shape, DType.F32);
        int h = (int)input.Shape[1];
        ReadOnlySpan<float> x = input.AsReadOnlySpan<float>();
        Span<float> y = result.AsSpan<float>();
        for (int offset = 0; offset < x.Length; offset += h)
            Normalize(x.Slice(offset, h), y.Slice(offset, h));
        return result;
    }

    /// <summary>All sources have already passed through unweighted RMS normalization.</summary>
    internal static void Mix(Tensor output, ReadOnlySpan<Tensor> blocks, Tensor current, Tensor queries, int index)
    {
        int h = (int)output.Shape[1], count = blocks.Length + 1;
        float factor = 1f / MathF.Sqrt(h);
        ReadOnlySpan<float> query = queries.AsReadOnlySpan<float>().Slice(index * h, h);
        Span<float> target = output.AsSpan<float>();
        float[]? rented = count > 64 ? ArrayPool<float>.Shared.Rent(count) : null;
        Span<float> scores = rented is null ? stackalloc float[count] : rented.AsSpan(0, count);
        try
        {
            for (int offset = 0; offset < target.Length; offset += h)
            {
                float max = float.NegativeInfinity;
                for (int j = 0; j < count; j++)
                {
                    Tensor source = j == blocks.Length ? current : blocks[j];
                    scores[j] = HostMath.Dot(source.AsReadOnlySpan<float>().Slice(offset, h), query) * factor;
                    max = MathF.Max(scores[j], max);
                }
                float total = 0;
                for (int j = 0; j < count; j++) total += scores[j] = MathF.Exp(scores[j] - max);
                Span<float> row = target.Slice(offset, h);
                row.Clear();
                for (int j = 0; j < count; j++)
                {
                    Tensor source = j == blocks.Length ? current : blocks[j];
                    ReadOnlySpan<float> x = source.AsReadOnlySpan<float>().Slice(offset, h);
                    float prob = scores[j] / total;
                    for (int i = 0; i < h; i++) row[i] += prob * x[i];
                }
            }
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }
}
