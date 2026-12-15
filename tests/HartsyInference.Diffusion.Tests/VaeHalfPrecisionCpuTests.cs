using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Utilities;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>An autoencoder with 16-bit weights on the CPU. Its tiled entry points match the activations to the weights' dtype, which the CPU
/// kernels cannot compute in: they must stay F32 there. Tiny random weights.</summary>
public sealed class VaeHalfPrecisionCpuTests : IDisposable
{
    private static readonly VaeConfig Tiny = new() { BlockOutChannels = [4, 8], LayersPerBlock = 1, NormNumGroups = 2, SampleSize = 16 };

    private readonly CpuBackend _backend = new();
    private readonly Dictionary<string, Tensor> _f16 = [], _f32 = [];

    public VaeHalfPrecisionCpuTests()
    {
        Conv("post_quant_conv", 4, 4, 1);
        Conv("decoder.conv_in", 8, 4, 3);
        Mid("decoder");
        Res("decoder.up_blocks.0.resnets.0", 8, 8);
        Res("decoder.up_blocks.0.resnets.1", 8, 8);
        Conv("decoder.up_blocks.0.upsamplers.0.conv", 8, 8, 3);
        Res("decoder.up_blocks.1.resnets.0", 8, 4);
        Res("decoder.up_blocks.1.resnets.1", 4, 4);
        Norm("decoder.conv_norm_out", 4);
        Conv("decoder.conv_out", 3, 4, 3);

        Conv("encoder.conv_in", 4, 3, 3);
        Res("encoder.down_blocks.0.resnets.0", 4, 4);
        Conv("encoder.down_blocks.0.downsamplers.0.conv", 4, 4, 3);
        Res("encoder.down_blocks.1.resnets.0", 4, 8);
        Mid("encoder");
        Norm("encoder.conv_norm_out", 8);
        Conv("encoder.conv_out", 8, 8, 3);
        Conv("quant_conv", 8, 8, 1);
    }

    [Fact]
    public void TheTiledDecodeOfF16WeightsEqualsThatOfTheirF32Copies() => Assert.Equal(Decode(_f32), Decode(_f16));

    [Fact]
    public void TheTiledEncodeOfF16WeightsEqualsThatOfTheirF32Copies() => Assert.Equal(Encode(_f32), Encode(_f16));

    [Fact]
    public void ActivationsAreF32BesideHalfPrecisionWeightsOnTheCpuOnly()
    {
        IBackend gpu = DispatchProxy.Create<IBackend, OnlyADevice>();
        foreach (DType half in new[] { DType.F16, DType.BF16 })
        {
            Assert.Equal(DType.F32, DtypeCastHelper.ActivationDtype(_backend, half));
            Assert.Equal(half, DtypeCastHelper.ActivationDtype(gpu, half));
        }
        Assert.Equal(DType.F32, DtypeCastHelper.ActivationDtype(_backend, DType.F32));
        Assert.Equal(DType.F32, DtypeCastHelper.ActivationDtype(gpu, []));
        Assert.Equal(DType.F16, DtypeCastHelper.ActivationDtype(gpu, _f16.Values));
    }

    private float[] Decode(Dictionary<string, Tensor> weights)
    {
        VaeDecoder decoder = new(Tiny);
        decoder.LoadWeights(weights);
        using Tensor latent = Random(1, 1, 4, 6, 6);
        using Tensor image = decoder.DecodeTiled(_backend, latent);
        Assert.Equal(DType.F32, image.DType);
        return image.AsReadOnlySpan<float>().ToArray();
    }

    private float[] Encode(Dictionary<string, Tensor> weights)
    {
        VaeEncoder encoder = new(Tiny);
        encoder.LoadWeights(weights);
        using Tensor image = Random(2, 1, 3, 12, 12);
        using Tensor latent = new VaeTiledEncoder(encoder).Encode(_backend, image);
        Assert.Equal(DType.F32, latent.DType);
        return latent.AsReadOnlySpan<float>().ToArray();
    }

    private void Mid(string half)
    {
        Res($"{half}.mid_block.resnets.0", 8, 8);
        Norm($"{half}.mid_block.attentions.0.group_norm", 8);
        foreach (string projection in new[] { "to_q", "to_k", "to_v", "to_out.0" })
        {
            Add($"{half}.mid_block.attentions.0.{projection}.weight", 8, 8);
            Add($"{half}.mid_block.attentions.0.{projection}.bias", 8);
        }
        Res($"{half}.mid_block.resnets.1", 8, 8);
    }

    private void Res(string name, int channelsIn, int channelsOut)
    {
        Norm($"{name}.norm1", channelsIn);
        Conv($"{name}.conv1", channelsOut, channelsIn, 3);
        Norm($"{name}.norm2", channelsOut);
        Conv($"{name}.conv2", channelsOut, channelsOut, 3);
        if (channelsIn != channelsOut) Conv($"{name}.conv_shortcut", channelsOut, channelsIn, 1);
    }

    private void Conv(string name, int channelsOut, int channelsIn, int kernel)
    {
        Add($"{name}.weight", channelsOut, channelsIn, kernel, kernel);
        Add($"{name}.bias", channelsOut);
    }

    private void Norm(string name, int channels)
    {
        Add($"{name}.weight", channels);
        Add($"{name}.bias", channels);
    }

    private void Add(string name, params long[] shape)
    {
        using Tensor values = Random(_f16.Count + 10, shape);
        _f16[name] = values.CastTo(DType.F16);
        _f32[name] = _f16[name].CastTo(DType.F32);
    }

    private static Tensor Random(int seed, params long[] shape)
    {
        Random random = new(seed);
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        foreach (ref float value in tensor.AsSpan<float>()) value = (float)(random.NextDouble() - 0.5);
        return tensor;
    }

    public void Dispose()
    {
        foreach (Tensor tensor in _f16.Values) tensor.Dispose();
        foreach (Tensor tensor in _f32.Values) tensor.Dispose();
        _backend.Dispose();
    }

    /// <summary>A backend that only names its device.</summary>
    public class OnlyADevice : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? method, object?[]? args) =>
            method?.Name == $"get_{nameof(IBackend.Device)}" ? DeviceKind.Cuda() : throw new NotSupportedException(method?.Name);
    }
}
