using HartsyInference.Audio.Models.ControlFoley;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

public sealed class GroovaMusicDecoderTests : IDisposable
{
    private readonly Dictionary<string, Tensor> _weights = [];

    [Theory]
    [Trait("Category", "SyntheticSmoke")]
    [InlineData(1)]
    [InlineData(750)]
    [InlineData(751)]
    [InlineData(1301)]
    public void StereoPreservesTheFrameSequenceAcrossWindowBoundaries(int frames)
    {
        using CpuBackend backend = new();
        using GroovaMusicDecoder decoder = TinyDecoder();
        using Tensor latents = new(new TensorShape(frames, 64), DType.F32);
        Span<float> source = latents.AsSpan<float>();
        source.Clear();
        for (int i = 0; i < frames; i++) source[i * 64 + 5] = (i % 19 + 1) / 64f;

        (float[] left, float[] right) = decoder.Decode(backend, latents, default);
        Assert.Equal(frames * 5, left.Length);
        Assert.Equal(left.Length, right.Length);
        for (int i = 0; i < left.Length; i++)
        {
            float x = i % 5 == 2 ? source[i / 5 * 64 + 5] : 0f;
            float expected = x + MathF.Sin(x) * MathF.Sin(x);
            Assert.Equal(expected, left[i], 6);
            Assert.Equal(-expected, right[i], 6);
        }
    }

    [Fact]
    public void RejectsInvalidLatentsAndHonorsCancellation()
    {
        using CpuBackend backend = new();
        using GroovaMusicDecoder decoder = TinyDecoder();
        using Tensor transposed = new(new TensorShape(64, 4), DType.F32);
        using Tensor valid = new(new TensorShape(4, 64), DType.F32);
        Assert.Throws<ArgumentException>(() => decoder.Decode(backend, transposed, default));
        Assert.Throws<OperationCanceledException>(() => decoder.Decode(backend, valid, new CancellationToken(true)));
    }

    // Route channel 5 through a single stride-5 stage, then mirror the waveform with opposite signs.
    private GroovaMusicDecoder TinyDecoder()
    {
        ControlFoleyBigVganConfig config = new()
        {
            NumMels = 64, OutputChannels = 2, UpsampleInitialChannel = 2,
            UpsampleRates = [5], UpsampleKernelSizes = [9], ResblockKernelSizes = [3], ResblockDilations = [[1]],
        };
        Weight("conv_pre", 2, 64, 7)[5 * 7 + 3] = 1;
        Add("conv_pre.bias", 2);
        Weight("ups.0.0", 2, 1, 9)[4] = 1;
        Add("ups.0.0.bias", 1);
        for (int i = 0; i < 2; i++)
        {
            Weight($"resblocks.0.convs{i + 1}.0", 1, 1, 3);
            Add($"resblocks.0.convs{i + 1}.0.bias", 1);
            Activation($"resblocks.0.activations.{i}");
        }
        Activation("activation_post");
        Span<float> output = Weight("conv_post", 2, 1, 7);
        output[3] = 1;
        output[10] = -1;
        return new GroovaMusicDecoder(_weights, config);
    }

    private void Activation(string prefix)
    {
        Add($"{prefix}.act.alpha", 1);
        Add($"{prefix}.act.beta", 1);
        Add($"{prefix}.upsample.filter", 1, 1, 12)[5] = 0.5f;
        Add($"{prefix}.downsample.lowpass.filter", 1, 1, 12)[5] = 1f;
    }

    private Span<float> Weight(string prefix, int rows, int columns, int width)
    {
        Add($"{prefix}.parametrizations.weight.original0", rows, 1, 1).Fill(1f);
        return Add($"{prefix}.parametrizations.weight.original1", rows, columns, width);
    }

    private Span<float> Add(string name, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        _weights.Add($"decoder.{name}", tensor);
        tensor.AsSpan<float>().Clear();
        return tensor.AsSpan<float>();
    }

    public void Dispose()
    {
        foreach (Tensor tensor in _weights.Values) tensor.Dispose();
    }
}
