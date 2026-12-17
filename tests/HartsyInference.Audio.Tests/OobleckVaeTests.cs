using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>The Oobleck waveform VAE on a tiny synthetic decoder: tiled decode against whole decode, decoded length with an odd stride, and a decode-only checkpoint.</summary>
public sealed unsafe class OobleckVaeTests
{
    /// <summary>Tiny config: hop 8, latent dim 2, stereo.</summary>
    private static OobleckConfig TinyConfig => new()
    {
        EncoderHiddenSize = 4,
        DownsamplingRatios = [2, 4],
        ChannelMultiples = [1, 2],
        DecoderChannels = 4,
        DecoderInputChannels = 2,
        AudioChannels = 2,
        SamplingRate = 48,
    };

    /// <summary>An odd stride, as YuE2 has, so a decode comes out short of frames times hop.</summary>
    private static OobleckConfig OddStrideConfig => TinyConfig with { DownsamplingRatios = [2, 5] };

    [Fact]
    public void DecodeOnlyCheckpoint_EncodeThrows()
    {
        CpuBackend backend = new();
        OobleckVae vae = new(TinyConfig);
        vae.LoadWeights(BuildDecoderWeights(TinyConfig));
        Assert.False(vae.HasEncoder);

        using Tensor pcm = Rand([1, 2, 48], seed: 3);
        Assert.Throws<InvalidOperationException>(() => vae.EncodeMode(backend, pcm));
    }

    /// <summary>Tiling is a memory decision only, so a tiled decode must equal the whole decode sample for sample; a halo that is too small shows up at the tile boundaries.</summary>
    [Theory]
    [InlineData(200, 16, OobleckVae.DefaultHaloFrames, false)]
    [InlineData(2100, OobleckVae.DefaultCoreFrames, OobleckVae.DefaultHaloFrames, true)]
    public void DecodeTiled_MatchesWholeSongDecode(int frames, int coreFrames, int haloFrames, bool oddStride)
    {
        OobleckConfig config = oddStride ? OddStrideConfig : TinyConfig;
        CpuBackend backend = new();
        OobleckVae vae = new(config);
        vae.LoadWeights(BuildDecoderWeights(config));

        using Tensor latent = Rand([1, 2, frames], seed: 17);
        using Tensor whole = vae.Decode(backend, latent);
        using Tensor tiled = vae.DecodeTiled(backend, latent, coreFrames, haloFrames);

        Assert.Equal(whole.Shape.ToString(), tiled.Shape.ToString());
        float* a = (float*)whole.DataPointer;
        float* b = (float*)tiled.DataPointer;
        float scale = 0f;
        float worst = 0f;
        long worstAt = -1;
        for (long i = 0; i < whole.Shape.ElementCount; i++)
        {
            scale = MathF.Max(scale, MathF.Abs(a[i]));
            float diff = MathF.Abs(a[i] - b[i]);
            if (diff > worst)
            {
                worst = diff;
                worstAt = i;
            }
        }
        Assert.True(worst <= 1e-4f * MathF.Max(1f, scale),
            $"tiled decode diverged at sample {worstAt}: {worst:E3} against a peak of {scale:E3} (frames={frames}, core={coreFrames}, halo={haloFrames}, odd={oddStride})");
    }

    /// <summary>A decode is frames times hop only when every stride is even; tiling has to budget for the samples an odd stride costs.</summary>
    [Fact]
    public void DecodedLength_AccountsForOddStrides()
    {
        Assert.Equal(15_296L, OobleckConfig.Yue2.DecodedLength(8));
        Assert.Equal(800L * 1920 - 64, OobleckConfig.Yue2.DecodedLength(800));

        Assert.Equal(200L * TinyConfig.HopLength, TinyConfig.DecodedLength(200));
        Assert.Equal(200L * OobleckConfig.StableAudioOpen.HopLength, OobleckConfig.StableAudioOpen.DecodedLength(200));
        Assert.Equal(200L * OobleckConfig.AceStep15.HopLength, OobleckConfig.AceStep15.DecodedLength(200));
        Assert.Equal(200L * OddStrideConfig.HopLength - 2, OddStrideConfig.DecodedLength(200));
    }

    /// <summary>A diffusers-layout decoder: a stem conv, one block per stride (snake, transposed conv, three residual units), a final snake and an output conv.</summary>
    private static Dictionary<string, Tensor> BuildDecoderWeights(OobleckConfig cfg)
    {
        Dictionary<string, Tensor> w = new();
        Random rng = new(42);
        int n = cfg.DownsamplingRatios.Length;
        int[] mults = new int[cfg.ChannelMultiples.Length + 1];
        mults[0] = 1;
        cfg.ChannelMultiples.CopyTo(mults, 1);

        int[] decDims = new int[n + 1];
        for (int i = 0; i <= n; i++) decDims[i] = cfg.DecoderChannels * mults[n - i];
        AddConv(w, rng, "decoder.layers.0", decDims[0], cfg.DecoderInputChannels, 7, bias: true);
        for (int i = 0; i < n; i++)
        {
            string blk = $"decoder.layers.{i + 1}";
            int stride = cfg.DownsamplingRatios[n - 1 - i];
            AddSnake(w, $"{blk}.layers.0", decDims[i]);
            AddConvT(w, rng, $"{blk}.layers.1", decDims[i], decDims[i + 1], 2 * stride);
            for (int j = 0; j < 3; j++) AddResUnit(w, rng, $"{blk}.layers.{j + 2}", decDims[i + 1]);
        }
        AddSnake(w, $"decoder.layers.{n + 1}", decDims[^1]);
        AddConv(w, rng, $"decoder.layers.{n + 2}", cfg.AudioChannels, decDims[^1], 7, bias: false);
        return w;
    }

    private static void AddResUnit(Dictionary<string, Tensor> w, Random rng, string unit, int dim)
    {
        AddSnake(w, $"{unit}.layers.0", dim);
        AddConv(w, rng, $"{unit}.layers.1", dim, dim, 7, bias: true);
        AddSnake(w, $"{unit}.layers.2", dim);
        AddConv(w, rng, $"{unit}.layers.3", dim, dim, 1, bias: true);
    }

    private static void AddConv(Dictionary<string, Tensor> w, Random rng, string prefix, int oc, int ic, int k, bool bias)
    {
        w[$"{prefix}.weight_g"] = Rand([oc, 1, 1], rng);
        w[$"{prefix}.weight_v"] = Rand([oc, ic, k], rng);
        if (bias) w[$"{prefix}.bias"] = Rand([oc], rng);
    }

    /// <summary>Transposed-conv weights are laid out [in, out, k], with weight norm per input channel.</summary>
    private static void AddConvT(Dictionary<string, Tensor> w, Random rng, string prefix, int ic, int oc, int k)
    {
        w[$"{prefix}.weight_g"] = Rand([ic, 1, 1], rng);
        w[$"{prefix}.weight_v"] = Rand([ic, oc, k], rng);
        w[$"{prefix}.bias"] = Rand([oc], rng);
    }

    private static void AddSnake(Dictionary<string, Tensor> w, string prefix, int dim)
    {
        w[$"{prefix}.alpha"] = Zeros([1, dim, 1]);
        w[$"{prefix}.beta"] = Zeros([1, dim, 1]);
    }

    private static Tensor Rand(long[] shape, Random rng)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        float* p = (float*)t.DataPointer;
        for (long i = 0; i < t.Shape.ElementCount; i++) p[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        return t;
    }

    private static Tensor Rand(long[] shape, int seed) => Rand(shape, new Random(seed));

    private static Tensor Zeros(long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        float* p = (float*)t.DataPointer;
        for (long i = 0; i < t.Shape.ElementCount; i++) p[i] = 0f;
        return t;
    }
}
