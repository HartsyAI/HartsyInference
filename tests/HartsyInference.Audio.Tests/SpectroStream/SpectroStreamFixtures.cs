using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.SpectroStream;

/// <summary>The SpectroStream decoder fixtures, written by <c>tools/magenta/dump_spectrostream_decoder.py</c> from upstream's
/// JAX decoder (magenta-realtime @ 2adbefaa) in the <c>hartsy-ref:magenta</c> image: a tiny random-weight BF16 codec with
/// its reference, and the real decoder's output for silent and random tokens.</summary>
internal static class SpectroStreamFixtures
{
    /// <summary>The real codec resources.</summary>
    public const string Directory = @"E:\Models\magenta-realtime-3\resources\spectrostream";

    /// <summary>The real decoder and quantizer weights.</summary>
    public const string DecoderProbe = Directory + @"\decoder.safetensors";

    /// <summary>The generation state template, read header-only.</summary>
    public const string StateProbe = @"E:\Models\magenta-realtime-3\models\mrt3_base\mrt3_base_state.safetensors";

    /// <summary>The tiny codec's weights.</summary>
    public static string TinyWeights => Fixture("spectrostream_tiny.safetensors");

    /// <summary>The tiny codec upstream's dumper builds: every decoder feature of the real one (both transposed kernel
    /// shapes, a 3x6 kernel, the group split, the lookahead) at 48-sample frames.</summary>
    public static SpectroStreamConfig Tiny { get; } = new()
    {
        SampleRate = 2400,
        StftFrameLength = 48,
        StftFrameStep = 24,
        FftLength = 48,
        NumBins = 24,
        NumChannels = 4,
        Ratios = [(1, 2), (1, 3), (2, 2), (2, 1)],
        Mults = [2, 1, 2, 1],
        DecoderBaseDepth = 4,
        DecoderBaseKernel = 7,
        DecoderLookahead = 1,
        ChannelSplits = 2,
        ChannelRecomboBlock = -2,
        NumFeatures = 8,
        NumQuantizers = 4,
        CodebookSize = 16,
        RvqTruncation = 3,
        OutputPcm16Gain = 0.5f,
    };

    /// <summary>A path beside the test assembly.</summary>
    public static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Magenta", name);

    /// <summary>One reference case: frame-major codes, the streamed waveform (interleaved stereo) and its int16 grid.</summary>
    internal sealed record Case(int[] Codes, int Levels, float[] Wave, float[] Pcm);

    /// <summary>Reads case <paramref name="name"/> of a reference file.</summary>
    public static Case Load(string file, string name)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Fixture(file));
        using Tensor codes = loader.GetTensor($"{name}.codes");
        using Tensor wave = loader.GetTensor($"{name}.wave_step");
        using Tensor pcm = loader.GetTensor($"{name}.pcm");
        return new Case(codes.AsSpan<int>().ToArray(), (int)codes.Shape[1], wave.AsSpan<float>().ToArray(),
            pcm.AsSpan<float>().ToArray());
    }

    /// <summary>Decodes <paramref name="codes"/> on a fresh stream, <paramref name="chunk"/> token frames per call.</summary>
    public static float[] Decode(IBackend backend, SpectroStreamDecoder decoder, int[] codes, int levels, int chunk, bool raw)
    {
        int frames = codes.Length / levels;
        int perFrame = decoder.Config.SamplesPerFrame * decoder.Config.AudioChannels;
        float[] output = new float[frames * perFrame];
        using SpectroStreamDecoderStream stream = decoder.CreateStream(backend);
        for (int start = 0; start < frames; start += chunk)
        {
            int count = Math.Min(chunk, frames - start);
            int written = decoder.Decode(backend, stream, codes.AsSpan(start * levels, count * levels), levels,
                output.AsSpan(start * perFrame, count * perFrame), raw);
            Assert.Equal(count * perFrame, written);
        }
        return output;
    }

    /// <summary>The largest absolute difference, logged.</summary>
    public static double MaxAbs(float[] actual, float[] expected, string label, ITestOutputHelper output)
    {
        Assert.Equal(expected.Length, actual.Length);
        double max = 0;
        int at = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double d = Math.Abs((double)actual[i] - expected[i]);
            if (d > max || double.IsNaN(d))
            {
                max = d;
                at = i;
            }
        }
        output.WriteLine($"{label}: max |diff| {max:E3} at sample {at / 2} channel {at % 2}; "
            + $"reference peak {expected.Max(v => Math.Abs(v)):F4}");
        return max;
    }
}
