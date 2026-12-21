using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Audio.Io;
using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Tests.SpectroStream;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Parity;

/// <summary>The streaming SpectroStream decoder on the CPU against upstream's JAX decoder stepped one token frame at a time
/// (<c>codes_to_waveform_layer</c>), the waveform before and after the 16-bit grid.</summary>
public sealed class SpectroStreamDecoderParityTests
{
    // F32 against F32 over a BF16-valued codec; the decoder's sums differ only in order.
    private const double WaveTolerance = 1e-3;

    // Rounding can land one 16-bit step apart where the float sits on a boundary.
    private const double PcmTolerance = 1.01 / 32768;

    private readonly ITestOutputHelper _output;

    public SpectroStreamDecoderParityTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void TinyCodec_MatchesUpstreamStreamedOutput()
    {
        CpuBackend backend = new();
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny, SpectroStreamFixtures.TinyWeights);
        SpectroStreamFixtures.Case reference = SpectroStreamFixtures.Load("spectrostream_tiny_reference.safetensors", "tiny");

        float[] wave = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 1, raw: true);
        float[] pcm = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 1, raw: false);

        Assert.True(SpectroStreamFixtures.MaxAbs(wave, reference.Wave, "tiny wave", _output) < WaveTolerance);
        Assert.True(SpectroStreamFixtures.MaxAbs(pcm, reference.Pcm, "tiny pcm", _output) <= PcmTolerance);
    }

    [Trait("Category", "Integration")]
    [PresentFileFact(SpectroStreamFixtures.DecoderProbe)]
    public void RealDecoder_SilentAndRandomTokens_MatchUpstream()
    {
        CpuBackend backend = new();
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamConfig.MagentaRt3, SpectroStreamFixtures.DecoderProbe);
        foreach (string name in new[] { "silent", "random" })
        {
            SpectroStreamFixtures.Case reference = SpectroStreamFixtures.Load("spectrostream_real_reference.safetensors", name);
            int frames = reference.Codes.Length / reference.Levels;
            Stopwatch clock = Stopwatch.StartNew();
            float[] wave = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 1, raw: true);
            _output.WriteLine($"{name}: {clock.Elapsed.TotalSeconds / frames:F2} s per token frame, one frame per call");
            float[] chunked = SpectroStreamFixtures.Decode(backend, decoder, reference.Codes, reference.Levels, 3, raw: true);
            float[] pcm = (float[])wave.Clone();
            Pcm16Grid.Apply(pcm, SpectroStreamConfig.MagentaRt3.OutputPcm16Gain!.Value);

            Assert.True(wave.AsSpan().SequenceEqual(chunked), $"{name}: chunks of 3 differ from single frames.");
            Assert.True(SpectroStreamFixtures.MaxAbs(wave, reference.Wave, $"{name} wave", _output) < WaveTolerance);
            Assert.True(SpectroStreamFixtures.MaxAbs(pcm, reference.Pcm, $"{name} pcm", _output) <= PcmTolerance);
            _output.WriteLine($"{name}: pcm samples that differ: {pcm.Zip(reference.Pcm).Count(p => p.First != p.Second)}");
        }
    }

    [Trait("Category", "Integration")]
    [PresentFileFact(SpectroStreamFixtures.StateProbe)]
    public void StateFixture_MatchesTheGenerationStateHeader()
    {
        using FileStream file = File.OpenRead(SpectroStreamFixtures.StateProbe);
        byte[] size = new byte[8];
        file.ReadExactly(size);
        byte[] json = new byte[BitConverter.ToInt64(size)];
        file.ReadExactly(json);
        using JsonDocument header = JsonDocument.Parse(json);
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(SpectroStreamFixtures.Fixture("spectrostream_decoder_state.json")));

        foreach (JsonElement entry in fixture.RootElement.GetProperty("entries").EnumerateArray())
        {
            JsonElement actual = header.RootElement.GetProperty(entry.GetProperty("key").GetString()!);
            Assert.Equal(entry.GetProperty("dtype").GetString(), actual.GetProperty("dtype").GetString());
            Assert.Equal(entry.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()),
                actual.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()));
        }
    }
}
