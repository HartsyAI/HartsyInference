using HartsyInference.Audio.Models.Codecs.Dac;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Dac;

/// <summary>The decoder of Semantic-DACVAE keeps its residual units, final Snake and output convolution under other state-dict keys than descript's DAC does
/// (a watermark branch sits in between). <see cref="DacVae"/> reads both layouts through <see cref="DacConfig"/>; these tests build one tiny random network, store it
/// under each layout, and require the same bytes out of both, with the leftover watermark tensors present and ignored. Without the key options the
/// DACVAE layout does not load at all.</summary>
public sealed class DacVaeLayoutTests
{
    private static readonly int[] UnitBlocks = [4, 5, 8];

    private static DacConfig Tiny() => new()
    {
        SampleRate = 1_600,
        EncoderDim = 4,
        DecoderDim = 16,
        EncoderRates = [2, 2],
        DecoderRates = [2, 2],
        CodebookDim = 3,
        TransposeWeightNormDim0 = true,
    };

    [Fact]
    public void DacvaeLayout_GivesTheSameAudioAsTheDescriptLayout()
    {
        DacConfig descript = Tiny();
        DacConfig dacvae = descript with
        {
            DecoderUnitBlockIndices = UnitBlocks,
            DecoderFinalKeys = new DacDecoderFinalKeys("wm_model.encoder_block.pre.0", "wm_model.encoder_block.pre.1"),
        };

        Dictionary<string, Tensor> standard = TinyDacWeights.Weights(seed: 7);
        Dictionary<string, Tensor> renamed = ToDacvaeLayout(standard);

        DacVae a = new(descript);
        a.LoadWeights(standard);
        DacVae b = new(dacvae);
        b.LoadWeights(renamed);

        float[] pcm = TinyDacWeights.Wave(4 * 24);
        using CpuBackend backend = new();
        float[] latentA = a.Encode(backend, pcm, out int framesA);
        float[] latentB = b.Encode(backend, pcm, out int framesB);
        Assert.Equal(24, framesA);
        Assert.Equal(framesA, framesB);
        Assert.Equal(latentA, latentB);
        Assert.Equal(3 * 24, latentA.Length);

        float[] audioA = a.Decode(backend, latentA, framesA);
        float[] audioB = b.Decode(backend, latentB, framesB);
        Assert.Equal(4 * 24, audioA.Length);
        Assert.Equal(audioA, audioB);
        Assert.Contains(audioA, v => MathF.Abs(v) > 1e-4f);
        Assert.All(audioA, v => Assert.InRange(v, -1f, 1f));
    }

    [Fact]
    public void DacvaeLayout_WithoutTheKeyOptions_IsMissingItsKeys()
    {
        Dictionary<string, Tensor> renamed = ToDacvaeLayout(TinyDacWeights.Weights(seed: 7));
        DacVae plain = new(Tiny());
        Assert.Throws<KeyNotFoundException>(() => plain.LoadWeights(renamed));
    }

    [Fact]
    public void Encode_PadsAClipThatIsNotWholeFramesByReflection()
    {
        DacVae codec = new(Tiny());
        codec.LoadWeights(TinyDacWeights.Weights(seed: 3));
        using CpuBackend backend = new();

        // Four samples per frame; 4 * 10 - 1 = 39 samples pad to 40 by one reflected sample, so that clip encodes as the 40-sample clip whose last
        // sample is the 38th (index n-2), the way torch's reflect pad reads it.
        float[] clip = TinyDacWeights.Wave(39);
        float[] explicitPad = [.. clip, clip[^2]];
        float[] a = codec.Encode(backend, clip, out int framesA);
        float[] b = codec.Encode(backend, explicitPad, out int framesB);
        Assert.Equal(10, framesA);
        Assert.Equal(framesA, framesB);
        Assert.Equal(b, a);
        Assert.Equal(40, codec.PaddedLength(39));
        Assert.Equal(40, codec.PaddedLength(40));
    }

    [Fact]
    public void Encode_RefusesAClipTooShortToReflect()
    {
        DacVae codec = new(Tiny());
        codec.LoadWeights(TinyDacWeights.Weights(seed: 3));
        using CpuBackend backend = new();
        Assert.Throws<ArgumentException>(() => codec.Encode(backend, new float[1], out _));
        Assert.Throws<ArgumentException>(() => codec.Encode(backend, ReadOnlySpan<float>.Empty, out _));
    }

    /// <summary>The same tensors under Semantic-DACVAE's decoder keys, plus the watermark-branch tensors that sit beside them in a real checkpoint.</summary>
    private static Dictionary<string, Tensor> ToDacvaeLayout(Dictionary<string, Tensor> standard)
    {
        Dictionary<string, Tensor> renamed = [];
        foreach ((string key, Tensor value) in standard)
        {
            string name = key;
            for (int stage = 1; stage <= 2 && name == key; stage++)
            {
                for (int j = 0; j < 3; j++)
                {
                    string from = $"decoder.model.{stage}.block.{j + 2}.";
                    if (key.StartsWith(from, StringComparison.Ordinal))
                        name = $"decoder.model.{stage}.block.{UnitBlocks[j]}." + key[from.Length..];
                }
            }
            if (key.StartsWith("decoder.model.3.", StringComparison.Ordinal))
                name = "decoder.wm_model.encoder_block.pre.0." + key["decoder.model.3.".Length..];
            else if (key.StartsWith("decoder.model.4.", StringComparison.Ordinal))
                name = "decoder.wm_model.encoder_block.pre.1." + key["decoder.model.4.".Length..];
            renamed[name] = value;
        }

        Random rng = new(99);
        // What a real checkpoint holds between the units: the watermark upsampling path and the encoder's second convolution.
        renamed["decoder.model.1.block.3.weight"] = TinyDacWeights.Filled(rng, [8, 4, 4], -1f, 1f);
        renamed["decoder.model.1.block.3.bias"] = TinyDacWeights.Filled(rng, [4], -1f, 1f);
        renamed["decoder.model.1.block.6.block.1.weight"] = TinyDacWeights.Filled(rng, [2, 4, 3], -1f, 1f);
        renamed["decoder.model.1.block.11.weight"] = TinyDacWeights.Filled(rng, [8, 4, 4], -1f, 1f);
        renamed["decoder.wm_model.encoder_block.pre.3.weight"] = TinyDacWeights.Filled(rng, [2, 1, 7], -1f, 1f);
        return renamed;
    }
}
