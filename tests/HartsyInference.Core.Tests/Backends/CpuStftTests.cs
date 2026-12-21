using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class CpuStftTests
{
    [Fact]
    public void RejectsPartialRadixTwoStageBeforeWriting()
    {
        using CpuBackend cpu = new();
        using Tensor signal = new(new TensorShape(6), DType.F32);
        using Tensor window = new(new TensorShape(6), DType.F32);
        // Extra space catches the last butterfly touching bins six and seven.
        using Tensor output = new(new TensorShape(16), DType.F32);
        signal.AsSpan<float>().Fill(1);
        window.AsSpan<float>().Fill(1);
        output.AsSpan<float>().Fill(-42);

        Exception? error = Record.Exception(() => cpu.Stft(output, signal, 6, 2, window));
        Assert.All(output.AsReadOnlySpan<float>()[12..].ToArray(), value => Assert.Equal(-42f, value));
        Assert.IsType<ArgumentOutOfRangeException>(error);
    }

    [Theory]
    [InlineData(0, 1, 8, 64)]
    [InlineData(8, 0, 8, 64)]
    [InlineData(8, -1, 8, 64)]
    [InlineData(8, 2, 7, 64)]
    [InlineData(8, 2, 8, 63)]
    [InlineData(16, 1, 16, 32)]
    public void RejectsInvalidSizes(int fftSize, int hop, int windowSize, int outputSize)
    {
        using CpuBackend cpu = new();
        using Tensor signal = new(new TensorShape(14), DType.F32);
        using Tensor window = new(new TensorShape(windowSize), DType.F32);
        using Tensor output = new(new TensorShape(outputSize), DType.F32);
        Assert.ThrowsAny<ArgumentException>(() => cpu.Stft(output, signal, fftSize, hop, window));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(8)]
    [InlineData(32)]
    public void OverlappingFramesMatchComplexDft(int fftSize)
    {
        const int hop = 3, frames = 4;
        using CpuBackend cpu = new();
        using Tensor signal = new(new TensorShape(fftSize + (frames - 1) * hop), DType.F32);
        using Tensor window = new(new TensorShape(fftSize), DType.F32);
        using Tensor output = new(new TensorShape(frames, 2 * fftSize), DType.F32);
        Span<float> x = signal.AsSpan<float>();
        Span<float> w = window.AsSpan<float>();
        for (int i = 0; i < x.Length; i++) x[i] = (i % 7 - 3) / 4f;
        for (int i = 0; i < w.Length; i++) w[i] = (i + 1f) / fftSize;

        cpu.Stft(output, signal, fftSize, hop, window);

        ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>();
        for (int frame = 0; frame < frames; frame++)
        {
            for (int bin = 0; bin < fftSize; bin++)
            {
                double real = 0, imaginary = 0;
                for (int i = 0; i < fftSize; i++)
                {
                    double angle = -2 * Math.PI * bin * i / fftSize;
                    double value = x[frame * hop + i] * w[i];
                    real += value * Math.Cos(angle);
                    imaginary += value * Math.Sin(angle);
                }
                int index = 2 * (frame * fftSize + bin);
                Assert.InRange(Math.Abs(real - actual[index]), 0, 5e-6);
                Assert.InRange(Math.Abs(imaginary - actual[index + 1]), 0, 5e-6);
            }
        }
    }
}
