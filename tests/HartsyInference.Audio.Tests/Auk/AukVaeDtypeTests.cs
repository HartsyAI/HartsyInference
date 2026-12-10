using HartsyInference.Audio.Models.Auk;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Auk;

/// <summary>A half-precision AuK VAE file gives the same audio and latents as its F32 copy on the CPU, whose convolutions take F32 only.</summary>
public sealed class AukVaeDtypeTests : IDisposable
{
    private static readonly AukVaeConfig Tiny = new()
    {
        UpsampleRates = [2], InitialChannels = 8, ResblockKernelSizes = [3], ResblockDilations = [1], LatentDim = 4,
        DownsampleRates = [2], DownsampleChannels = [4, 6], EncoderStackLayers = 1,
    };

    private readonly CpuBackend _backend = new();
    private readonly Dictionary<string, Tensor> _f32 = [];
    private readonly Dictionary<string, Tensor> _bf16 = [];

    public AukVaeDtypeTests()
    {
        Conv("conv_pre", 8, 4, 7);
        Conv("ups.0.0", 8, 4, 4, biasChannels: 4);
        Conv("resblocks.0.convs1.0", 4, 4, 3);
        Conv("resblocks.0.convs2.0", 4, 4, 3);
        Snake("resblocks.0.activations.0");
        Snake("resblocks.0.activations.1");
        Snake("activation_post");
        Conv("conv_post", 1, 4, 7);
        const string g = "audio_encoder.generator";
        Conv($"{g}.0.layer", 4, 1, 3);
        Conv($"{g}.2.layer", 6, 4, 4);
        Conv($"{g}.3.layers.0.1", 6, 6, 3);
        Conv($"{g}.3.layers.0.3", 6, 6, 3);
        Conv($"{g}.5.layer", 8, 6, 3);
        Add("global_mean", 4);
        Add("global_log_std", 4);
    }

    [Fact]
    public void TheDecoderWidensEveryWeight() => Assert.Equal(Decode(_f32), Decode(_bf16));

    [Fact]
    public void TheEncoderWidensEveryWeight() => Assert.Equal(Encode(_f32), Encode(_bf16));

    private float[] Decode(Dictionary<string, Tensor> weights)
    {
        using AukVae vae = new(Tiny);
        vae.LoadWeights(weights);
        Assert.All(vae.EnumerateWeights(), t => Assert.Equal(DType.F32, t.DType));
        using Tensor latent = Values(0, 1, 4, 5);
        using Tensor pcm = vae.Decode(_backend, latent);
        return pcm.AsSpan<float>().ToArray();
    }

    private float[] Encode(Dictionary<string, Tensor> weights)
    {
        using AukVaeStats stats = AukVaeStats.Load(weights);
        using AukVaeEncoder encoder = new(Tiny, stats);
        encoder.LoadWeights(weights);
        Assert.All(encoder.EnumerateWeights(), t => Assert.Equal(DType.F32, t.DType));
        using Tensor pcm = Values(0, 1, 1, 16);
        using Tensor noise = Values(3, 1, 4, AukVaeEncoder.OutputFrames(Tiny, 16));
        using Tensor latents = encoder.Encode(_backend, pcm, noise);
        return latents.AsSpan<float>().ToArray();
    }

    private void Conv(string name, int outChannels, int inChannels, int kernel, int? biasChannels = null)
    {
        Add($"{name}.weight_g", outChannels, 1, 1);
        Add($"{name}.weight_v", outChannels, inChannels, kernel);
        Add($"{name}.bias", biasChannels ?? outChannels);
    }

    private void Snake(string name)
    {
        Add($"{name}.act.alpha", 4);
        Add($"{name}.act.beta", 4);
        Add($"{name}.upsample.filter", 1, 1, 12);
        Add($"{name}.downsample.lowpass.filter", 1, 1, 12);
    }

    private void Add(string name, params long[] shape)
    {
        Tensor t = Values(_f32.Count, shape);
        _f32[name] = t;
        _bf16[name] = t.CastTo(DType.BF16);
    }

    // Positive multiples of 1/64, exact in BF16.
    private static Tensor Values(int seed, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        Span<float> values = t.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = ((i + seed) * 7 % 13 + 1) / 64f;
        return t;
    }

    public void Dispose()
    {
        foreach (Tensor t in _f32.Values) t.Dispose();
        foreach (Tensor t in _bf16.Values) t.Dispose();
        _backend.Dispose();
    }
}
