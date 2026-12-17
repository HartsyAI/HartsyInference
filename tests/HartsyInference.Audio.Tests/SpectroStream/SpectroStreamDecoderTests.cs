using System.Text.Json;
using HartsyInference.Audio.Io;
using HartsyInference.Audio.Models.Codecs;
using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Preprocessing;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.SpectroStream;

/// <summary>The streaming SpectroStream decoder on the CPU with the tiny random-weight codec: any split of a stream gives
/// the same bits, the lookahead frame is silent, the carried state has upstream's shapes, and the shared pieces it adds
/// (stacked RVQ decode, the compensated synthesis window, the 16-bit grid) do what they say.</summary>
public sealed class SpectroStreamDecoderTests
{
    [Fact]
    public void Streaming_AnySplit_EqualsWholeSequenceBitForBit()
    {
        CpuBackend backend = new();
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny, SpectroStreamFixtures.TinyWeights);
        SpectroStreamFixtures.Case reference = SpectroStreamFixtures.Load("spectrostream_tiny_reference.safetensors", "tiny");
        int frames = reference.Codes.Length / reference.Levels;

        float[] whole = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, frames, raw: true);
        foreach (int chunk in new[] { 1, 2, 3 })
        {
            float[] split = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, chunk, raw: true);
            for (int i = 0; i < whole.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(split[i]) != BitConverter.SingleToInt32Bits(whole[i]))
                    Assert.Fail($"Chunks of {chunk}: sample {i} is {split[i]:R}, the whole sequence gives {whole[i]:R}.");
            }
        }
        Assert.Contains(whole, v => v != 0f);
    }

    [Fact]
    public void Lookahead_FirstFrameIsSilent_ThenAudioStarts()
    {
        CpuBackend backend = new();
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny, SpectroStreamFixtures.TinyWeights);
        SpectroStreamFixtures.Case reference = SpectroStreamFixtures.Load("spectrostream_tiny_reference.safetensors", "tiny");

        float[] wave = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 1, raw: true);

        int delay = SpectroStreamFixtures.Tiny.SamplesPerFrame * SpectroStreamFixtures.Tiny.AudioChannels;
        Assert.All(wave[..delay], v => Assert.Equal(0f, v));
        Assert.Contains(wave[delay..], v => v != 0f);
    }

    [Fact]
    public void StateShapes_MatchUpstreamGenerationStateEntries()
    {
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(SpectroStreamFixtures.Fixture("spectrostream_decoder_state.json")));
        List<(string Key, string DType, int[] Shape)> upstream = [.. fixture.RootElement.GetProperty("entries").EnumerateArray()
            .Select(e => (e.GetProperty("key").GetString()!, e.GetProperty("dtype").GetString()!,
                e.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()).ToArray()))];

        AssertStateMatches(SpectroStreamDecoder.DescribeState(SpectroStreamConfig.MagentaRt3), upstream);
    }

    [Fact]
    public void CreateStream_AllocatesTheDescribedState()
    {
        CpuBackend backend = new();
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny, SpectroStreamFixtures.TinyWeights);
        using SpectroStreamDecoderStream stream = decoder.CreateStream(backend);
        int history = 0, tail = 0;

        foreach ((string name, int[] shape) in SpectroStreamDecoder.DescribeState(SpectroStreamFixtures.Tiny))
        {
            Tensor? buffer = name.EndsWith("history", StringComparison.Ordinal) ? stream.Histories[history++]
                : name.EndsWith("tail", StringComparison.Ordinal) ? stream.Tails[tail++]
                : null;
            if (buffer is null)
                continue;
            // Engine layout [frames · lanes, channels, 1, width] against upstream's [lanes, frames, width, channels].
            Assert.Equal(new TensorShape((long)shape[0] * shape[1], shape[3], 1, shape[2]), buffer.Shape);
        }
        Assert.Equal(stream.Histories.Length, history);
        Assert.Equal(stream.Tails.Length, tail);
        Assert.Equal(SpectroStreamFixtures.Tiny.TimeStride, stream.LookaheadRemaining);
    }

    /// <summary>Upstream keeps a <c>[lanes, frames]</c> BOOL validity mask after every convolution history, which the engine
    /// needs no copy of: a semicausal step mask is the current frame's, so only the lookahead ever masks, and that is
    /// the countdown. Everything else must line up entry for entry, upstream's <c>[lanes, frames, width, channels]</c>.</summary>
    internal static void AssertStateMatches(IReadOnlyList<(string Name, int[] Shape)> engine,
        IReadOnlyList<(string Key, string DType, int[] Shape)> upstream)
    {
        int e = 0;
        for (int u = 0; u < upstream.Count; u++)
        {
            (string key, string dtype, int[] shape) = upstream[u];
            if (dtype == "BOOL")
            {
                Assert.True(u > 0 && upstream[u - 1].DType == "F32", $"{key}: a mask must follow a history.");
                int[] history = upstream[u - 1].Shape;
                Assert.Equal(new[] { history[0], history[1] }, shape);
                Assert.EndsWith("history", engine[e - 1].Name);
                continue;
            }
            Assert.True(e < engine.Count, $"{key} {dtype} [{string.Join(',', shape)}] has no engine counterpart.");
            Assert.True(shape.SequenceEqual(engine[e].Shape),
                $"{key}: upstream [{string.Join(',', shape)}], engine {engine[e].Name} [{string.Join(',', engine[e].Shape)}].");
            e++;
        }
        Assert.Equal(engine.Count, e);
    }

    [Fact]
    public void Pcm16Grid_RoundsLikeTheInt16Export()
    {
        float[] samples = [2f, -2f, 0f, 1f / 65535f, 0.25f];
        Pcm16Grid.Apply(samples, 0.5f);

        Assert.Equal(32767f / 32768f, samples[0]);
        Assert.Equal(-1f, samples[1]);
        // round_half_even(-0.5) is -0: the grid has no offset at silence.
        Assert.Equal(0, BitConverter.SingleToInt32Bits(samples[2]));
        Assert.Equal(0, BitConverter.SingleToInt32Bits(samples[3]));
        Assert.Equal(MathF.Round(32767.5f * 0.125f - 0.5f, MidpointRounding.ToEven) / 32768f, samples[4]);
    }

    [Fact]
    public void OverlapCompensatedWindow_ReconstructsAtUnityGain()
    {
        const int Frame = 48, Hop = 24;
        float[] analysis = HannWindow.Get(Frame);
        float[] synthesis = StreamingIstft.OverlapCompensatedWindow(analysis, Hop);

        for (int i = 0; i < Hop; i++)
        {
            double sum = 0;
            for (int k = i; k < Frame; k += Hop) sum += analysis[k] * synthesis[k];
            Assert.Equal(1d, sum, 5);
        }
    }

    [Fact]
    public void Rvq_StackedLoad_SumsTheChosenLevelsInOrder()
    {
        using Tensor table = new(new TensorShape(3, 4, 2), DType.F32);
        Span<float> values = table.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = i;
        using ResidualVectorQuantizer quantizer = new(2, 4, 2);
        quantizer.LoadStacked(table);

        float[] output = new float[4];
        quantizer.DecodeFrameMajor([1, 3, 0, 2], frames: 2, levels: 2, output);

        // Frame 0: level 0 code 1 (2, 3) + level 1 code 3 (14, 15); frame 1: level 0 code 0 (0, 1) + level 1 code 2 (12, 13).
        Assert.Equal(new[] { 16f, 18f, 12f, 14f }, output);
    }
}
