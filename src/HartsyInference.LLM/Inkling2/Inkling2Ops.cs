using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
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
        ScaleChannels(x, result, scale);
    }

    /// <summary>Scale channels after the norm reduction, including an optional in-place destination.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ScaleChannels(ReadOnlySpan<float> x, Span<float> result, float scale)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && x.Length >= Vector<float>.Count)
        {
            Span<Vector<float>> target = MemoryMarshal.Cast<float, Vector<float>>(result);
            ReadOnlySpan<Vector<float>> source = MemoryMarshal.Cast<float, Vector<float>>(x);
            Vector<float> factor = new(scale);
            for (int block = 0; block < source.Length; block++) target[block] = source[block] * factor;
            i = source.Length * Vector<float>.Count;
        }
        for (; i < x.Length; i++) result[i] = x[i] * scale;
    }

    /// <summary>Vectorize across channels so each channel still sums values in the original order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void AccumulateValue(Span<float> result, ReadOnlySpan<float> value, float probability)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && result.Length >= Vector<float>.Count)
        {
            Span<Vector<float>> target = MemoryMarshal.Cast<float, Vector<float>>(result);
            ReadOnlySpan<Vector<float>> source = MemoryMarshal.Cast<float, Vector<float>>(value);
            Vector<float> scale = new(probability);
            for (int block = 0; block < target.Length; block++) target[block] += scale * source[block];
            i = target.Length * Vector<float>.Count;
        }
        for (; i < result.Length; i++) result[i] += probability * value[i];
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
                    AccumulateValue(row, x, scores[j] / total);
                }
            }
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>Apply the loop controller's independent gain and forget gates to whole rows.</summary>
    internal static void ApplyController(Tensor current, Tensor message, Tensor gain, Tensor forget)
    {
        int rows = (int)current.Shape[0], h = (int)current.Shape[1];
        // Resolve device callbacks on the calling thread before sharing read-only projections.
        Span<float> x = current.AsSpan<float>();
        ReadOnlySpan<float> m = message.AsReadOnlySpan<float>(), g = gain.AsReadOnlySpan<float>(), f = forget.AsReadOnlySpan<float>();
        if (rows < 16 || x.Length < CpuParallel.MinWorkForParallel || CpuParallel.MaxThreads == 1)
        {
            Apply(x, m, g, f);
            return;
        }
        CpuParallel.ForRanges(rows, Math.Max(1, 8192 / h), h, (current, message, gain, forget, h), static (start, count, job) =>
        {
            int offset = (int)start * job.h, length = (int)count * job.h;
            Apply(job.current.AsSpan<float>().Slice(offset, length), job.message.AsReadOnlySpan<float>().Slice(offset, length),
                job.gain.AsReadOnlySpan<float>().Slice(offset, length), job.forget.AsReadOnlySpan<float>().Slice(offset, length));
        });

        static void Apply(Span<float> values, ReadOnlySpan<float> mixed, ReadOnlySpan<float> gains, ReadOnlySpan<float> forgets)
        {
            for (int i = 0; i < values.Length; i++)
                values[i] = values[i] * (1 - MathF.Tanh(forgets[i])) + mixed[i] * MathF.Tanh(gains[i]);
        }
    }
}
