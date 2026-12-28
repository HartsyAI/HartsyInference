using HartsyInference.Audio.Models.Rvc;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Rvc;

/// <summary>RMVPE time padding, bidirectional alignment and posterior bounds without a checkpoint.</summary>
[Trait("Category", "Unit")]
public sealed class RvcRmvpeTests
{
    [Theory]
    [InlineData(1, 32)]
    [InlineData(31, 32)]
    [InlineData(32, 32)]
    [InlineData(33, 64)]
    [InlineData(64, 64)]
    [InlineData(75, 96)]
    public void PrepareInput_TransposesAllMelValuesAndOnlyPadsTheRightEdge(int frames, int padded)
    {
        const int bins = 128;
        using Tensor mel = new(new TensorShape(1, bins, frames), DType.F32);
        Span<float> source = mel.AsSpan<float>();
        for (int i = 0; i < source.Length; i++)
        {
            source[i] = -1f - i;
        }

        using Tensor input = RvcRmvpe.PrepareInput(mel, bins, frames);
        Assert.Equal(new TensorShape(1, 1, padded, bins), input.Shape);
        ReadOnlySpan<float> values = input.AsReadOnlySpan<float>();
        for (int t = 0; t < padded; t++)
        {
            for (int m = 0; m < bins; m++)
            {
                Assert.Equal(t < frames ? source[m * frames + t] : 0f, values[t * bins + m]);
            }
        }
    }

    [Theory]
    [InlineData(64, 64)]
    [InlineData(75, 96)]
    public void JoinDirections_ReversesOverThePaddedLengthBeforeTrimming(int frames, int padded)
    {
        const int width = 256;
        using Tensor forward = new(new TensorShape(1, padded, width), DType.F32);
        using Tensor reverse = new(forward.Shape, DType.F32);
        Span<float> left = forward.AsSpan<float>();
        Span<float> right = reverse.AsSpan<float>();
        for (int i = 0; i < left.Length; i++)
        {
            left[i] = i + 1f;
            right[i] = -left[i];
        }

        using Tensor output = RvcRmvpe.JoinDirections(forward, reverse, frames);
        Assert.Equal(new TensorShape(1, frames, width * 2), output.Shape);
        ReadOnlySpan<float> joined = output.AsReadOnlySpan<float>();
        for (int t = 0; t < frames; t++)
        {
            ReadOnlySpan<float> row = joined.Slice(t * 2 * width, 2 * width);
            Assert.True(row[..width].SequenceEqual(left.Slice(t * width, width)));
            Assert.True(row[width..].SequenceEqual(right.Slice((padded - 1 - t) * width, width)));
        }
    }

    [Theory]
    [InlineData(64)]
    [InlineData(75)]
    public void DecodeF0_PreservesTheLastVoicedFrameAndUnvoicedInterior(int frames)
    {
        using RvcRmvpe model = new(RvcRmvpeConfig.Default);
        int bins = model.Config.NumBins;
        using Tensor posterior = new(new TensorShape(1, frames, bins), DType.F32);
        Span<float> values = posterior.AsSpan<float>();
        values[0] = 1f;
        values[(frames - 1) * bins + 120] = 1f;

        float[] f0 = model.DecodeF0(posterior, frames);
        Assert.Equal(frames, f0.Length);
        Assert.Equal(31.7f, f0[0], 4);
        Assert.Equal(126.8f, f0[^1], 4);
        Assert.All(f0[1..^1], value => Assert.Equal(0f, value));
    }

    [Fact]
    public void TruncatedNetworkOutput_IsRejectedBeforeReadingAnyMissingRows()
    {
        using RvcRmvpe model = new(RvcRmvpeConfig.Default);
        using Tensor direction = new(new TensorShape(1, 64, 256), DType.F32);
        using Tensor posterior = new(new TensorShape(1, 64, model.Config.NumBins), DType.F32);
        Assert.Throws<ArgumentException>(() => RvcRmvpe.JoinDirections(direction, direction, 75));
        Assert.Throws<ArgumentException>(() => model.DecodeF0(posterior, 75));
    }
}
