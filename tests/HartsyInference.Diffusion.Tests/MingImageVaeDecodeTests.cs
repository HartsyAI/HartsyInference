using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Qwen-Image-family VAE decoder with Ming-Image's 4-channel RGBA head, on the real bf16 VAE header-matched file.
/// Skipped unless HARTSY_MING_IMAGE_VAE names the file. The tiled check uses a single tile covering the whole latent, so it
/// must match the full decode exactly (the tent blend is 1 everywhere with one tile).</summary>
public sealed class MingImageVaeDecodeTests
{
    // GetTensor borrows the mapped file, so the loader must outlive every tensor it returned: callers keep it in a using.
    private static SafeTensorsLoader OpenVae(string path)
    {
        SafeTensorsLoader loader = new();
        loader.Load(path);
        return loader;
    }

    private static Dictionary<string, Tensor> Tensors(SafeTensorsLoader loader)
    {
        Dictionary<string, Tensor> weights = new();
        foreach (string name in loader.Descriptors.Keys)
            weights[name] = loader.GetTensor(name);
        return weights;
    }

    [RealWeightsFact("HARTSY_MING_IMAGE_VAE")]
    public void FourChannelHead_DecodesToRgba_AndTiledSingleTileMatchesFull()
    {
        string path = Environment.GetEnvironmentVariable("HARTSY_MING_IMAGE_VAE")!;
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = OpenVae(path);
        using QwenImageVaeDecoder decoder = new(VaeConfig.MingImage);
        decoder.LoadWeights(Tensors(loader));
        Assert.Equal(4, decoder.OutChannels);

        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 4, 4), seed: 71, scale: 1f);

        Tensor full = decoder.Decode(cpu, latent);
        Assert.Equal(4, full.Shape[1]);
        Assert.Equal(32, full.Shape[2]);
        Assert.Equal(32, full.Shape[3]);

        Tensor tiled = decoder.DecodeTiled(cpu, latent, tileLatentSize: 4, overlapLatent: 1);
        Assert.Equal(4, tiled.Shape[1]);
        Assert.Equal(ZImageTinyFixture.Digest(full), ZImageTinyFixture.Digest(tiled));
    }

    [RealWeightsFact("HARTSY_MING_IMAGE_VAE")]
    public void MultiTileDecode_KeepsFourChannelsAndFiniteValues()
    {
        string path = Environment.GetEnvironmentVariable("HARTSY_MING_IMAGE_VAE")!;
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = OpenVae(path);
        using QwenImageVaeDecoder decoder = new(VaeConfig.MingImage);
        decoder.LoadWeights(Tensors(loader));

        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 6, 6), seed: 73, scale: 1f);
        Tensor tiled = decoder.DecodeTiled(cpu, latent, tileLatentSize: 4, overlapLatent: 1);

        Assert.Equal(4, tiled.Shape[1]);
        Assert.Equal(48, tiled.Shape[2]);
        Assert.Equal(48, tiled.Shape[3]);
        foreach (float v in tiled.AsSpan<float>())
            Assert.True(float.IsFinite(v));
    }

    [Fact]
    public void MingImagePreset_IsScalarRescaleWithoutPerChannelStatistics()
    {
        VaeConfig config = VaeConfig.MingImage;
        Assert.Equal(16, config.LatentChannels);
        Assert.Equal(8.0064f, config.ScalingFactor);
        Assert.Equal(0.0f, config.ShiftFactor);
        Assert.Null(config.LatentsMean);
        Assert.Null(config.LatentsStd);
    }
}
