using System.Runtime.InteropServices;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Inkling2;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Compare all four in-place convolutions to an out-of-place scalar computation over the raw token stream.</summary>
public sealed class Inkling2ConvolutionParityTests
{
    [Theory]
    [InlineData(true, 8, 128, 2304, 4)]
    [InlineData(false, 8, 128, 2304, 4)]
    [InlineData(true, 3, 19, 37, 5)]
    [InlineData(false, 3, 19, 37, 5)]
    [InlineData(false, 2, 3, 5, 2)]
    public void PrefillDecodeAndRewindPreserveEveryBit(bool local, int heads, int headDim, int hidden, int size)
    {
        const int capacity = 48;
        Inkling2Config config = new()
        {
            KvHeads = heads, HeadDim = headDim, HiddenSize = hidden, ConvSize = size, Window = 16
        };
        using Inkling2Sequence.Visit visit = new(config, local, capacity);
        Random random = new(197);
        int kv = config.KvWidth;
        Signal[] signals =
        [
            Create(0, kv, headDim, !local), Create(kv, kv, headDim, !local),
            Create(2 * kv, hidden, hidden, false), Create(2 * kv + hidden, hidden, hidden, false)
        ];

        int start = 0;
        Chunk(11);
        Chunk(1);
        Chunk(4);
        visit.Rewind(3);
        start -= 3;
        Chunk(9);
        Chunk(2);
        Chunk(17);

        void Chunk(int rows)
        {
            foreach (Signal signal in signals)
            {
                int channels = signal.Channels, stride = channels / signal.HeadDim * size;
                using Tensor input = new(new TensorShape(rows, channels), DType.F32);
                using Tensor kernel = new(new TensorShape(channels, size), DType.F32);
                using Tensor? taps = signal.Dynamic is null ? null : new Tensor(new TensorShape(rows, stride), DType.F32);
                signal.Input.AsSpan(start * channels, rows * channels).CopyTo(input.AsSpan<float>());
                signal.Kernel.AsSpan().CopyTo(kernel.AsSpan<float>());
                if (taps is not null)
                    signal.Dynamic!.AsSpan(start * stride, rows * stride).CopyTo(taps.AsSpan<float>());
                visit.Convolve(input, kernel, taps, start, signal.Offset, signal.HeadDim);
                ReadOnlySpan<float> expected = signal.Expected.AsSpan(start * channels, rows * channels);
                Assert.True(MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(input.AsReadOnlySpan<float>())),
                    $"Convolution at channel {signal.Offset}, start {start}, length {rows} differed from the scalar result.");
            }
            visit.Advance();
            start += rows;
        }

        Signal Create(int offset, int channels, int group, bool projected)
        {
            float[] input = Values(capacity * channels), kernel = Values(channels * size);
            int groups = channels / group;
            float[]? taps = projected ? Values(capacity * groups * size) : null;
            float scale = 1f / MathF.Sqrt((projected ? 2 : 1) * size + 1);
            float[] expected = new float[input.Length];
            for (int t = 0; t < capacity; t++)
            {
                for (int c = 0; c < channels; c++)
                {
                    float sum = input[t * channels + c];
                    for (int lag = 0; lag < size && lag <= t; lag++)
                    {
                        float tap = kernel[(c + 1) * size - lag - 1];
                        if (taps is not null) tap += taps[(t * groups + c / group) * size + lag];
                        sum += input[(t - lag) * channels + c] * tap;
                    }
                    expected[t * channels + c] = sum * scale;
                }
            }
            return new Signal(offset, channels, group, input, kernel, taps, expected);
        }

        float[] Values(int count)
        {
            float[] values = new float[count];
            for (int i = 0; i < count; i++) values[i] = 2f * random.NextSingle() - 1f;
            return values;
        }
    }

    private sealed record Signal(int Offset, int Channels, int HeadDim, float[] Input, float[] Kernel, float[]? Dynamic, float[] Expected);
}
