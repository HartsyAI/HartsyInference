using System.Reflection;
using HartsyInference.Audio.Models.ControlFoley;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class ControlFoleyCheckpointTests
{
    [Theory]
    [InlineData("F32")]
    [InlineData("BF16")]
    [InlineData("F16")]
    public void LatentStatisticsAreWidenedBeforeHostNormalization(string dtypeName)
    {
        DType dtype = dtypeName == "BF16" ? DType.BF16 : dtypeName == "F16" ? DType.F16 : DType.F32;
        using Tensor mean = new(new TensorShape(1, 1, 40), dtype);
        using Tensor std = new(new TensorShape(1, 1, 40), dtype);
        for (int i = 0; i < 40; i++)
        {
            float m = i % 2 == 0 ? 1f : -2f;
            float s = i % 2 == 0 ? 2f : 4f;
            if (dtype == DType.F32) { mean.AsSpan<float>()[i] = m; std.AsSpan<float>()[i] = s; }
            else if (dtype == DType.F16) { mean.AsSpan<Half>()[i] = (Half)m; std.AsSpan<Half>()[i] = (Half)s; }
            else { mean.AsSpan<ushort>()[i] = (ushort)(BitConverter.SingleToUInt32Bits(m) >> 16); std.AsSpan<ushort>()[i] = (ushort)(BitConverter.SingleToUInt32Bits(s) >> 16); }
        }
        using ControlFoleyNetwork network = new(ControlFoleyNetworkConfig.Large44k);
        network.BindLatentStatistics(mean, std);
        using Tensor latent = new(new TensorShape(1, 2, 40), DType.F32);
        latent.AsSpan<float>().Fill(3f);
        network.Unnormalize(latent);
        for (int i = 0; i < 80; i++) Assert.Equal(i % 2 == 0 ? 7f : 10f, latent.AsSpan<float>()[i]);
        network.Normalize(latent);
        for (int i = 0; i < 80; i++) Assert.Equal(3f, latent.AsSpan<float>()[i]);
    }

    [Fact]
    public void IncorrectLatentStatisticSizeIsRejected()
    {
        using Tensor wrong = new(new TensorShape(39), DType.BF16);
        using Tensor valid = new(new TensorShape(40), DType.BF16);
        using ControlFoleyNetwork network = new(ControlFoleyNetworkConfig.Large44k);
        Assert.Throws<ArgumentException>(() => network.BindLatentStatistics(wrong, valid));
    }

    [Fact]
    public void HostFeaturesRetainLayoutAndWidenBfloatValues()
    {
        using Tensor source = new(new TensorShape(1, 2, 3), DType.BF16);
        for (int i = 0; i < 6; i++) source.AsSpan<ushort>()[i] = (ushort)(BitConverter.SingleToUInt32Bits(i + 1f) >> 16);
        using ControlFoleyNetwork network = new(ControlFoleyNetworkConfig.Large44k);
        Tensor prepared = network.PrepareHostWeight(source);
        Assert.Equal(source.Shape, prepared.Shape);
        Assert.Equal(DType.F32, prepared.DType);
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, prepared.AsReadOnlySpan<float>().ToArray());
    }

    [Theory]
    [InlineData(".pth")]
    [InlineData(".pt")]
    [InlineData(".safetensors")]
    public void ConvertedWeightsLoadAtTheirNativeCachePath(string extension)
    {
        string path = Path.Combine(Path.GetTempPath(), $"controlfoley-{Guid.NewGuid():N}{extension}");
        try
        {
            using Tensor source = new(new TensorShape(2), DType.F32);
            source.AsSpan<float>()[0] = 1.25f;
            source.AsSpan<float>()[1] = -2.5f;
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["weight"] = source });
            using ControlFoleyAudioDecoder decoder = new();
            MethodInfo open = typeof(ControlFoleyAudioDecoder).GetMethod("Open", BindingFlags.Instance | BindingFlags.NonPublic)!;
            Dictionary<string, Tensor> weights = (Dictionary<string, Tensor>)open.Invoke(decoder, [path])!;
            Assert.Equal(new float[] { 1.25f, -2.5f }, weights["weight"].AsSpan<float>().ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}
