using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>The pieces under Cohere Transcribe's front end that other models can use too, each against torch: the generator behind the dither, the
/// symmetric Hann window, the STFT/mel with its zero-padded edges, and the quietest-window chunk planner. The expected values are in
/// <c>Fixtures/CohereAsr/frontend.safetensors</c>, written by <c>tests/python-reference/cohere-asr/make_frontend.py</c> (torch 2.6, CPU).</summary>
public sealed class CohereAsrFrontEndTests(ITestOutputHelper output)
{
    private static Dictionary<string, float[]> LoadFixture(out float[] clip)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "frontend.safetensors"));
        Dictionary<string, float[]> tensors = loader.GetAllTensors().ToDictionary(static e => e.Key, static e => e.Value.AsReadOnlySpan<float>().ToArray());
        clip = tensors["clip"];
        return tensors;
    }

    [Theory]
    [InlineData("randn_16_seed16", 16, 16)]
    [InlineData("randn_20_seed20", 20, 20)]
    [InlineData("randn_37_seed12345", 37, 12345)]
    [InlineData("randn_12800_seed12800", 12800, 12800)]
    public void TorchCompatibleNoise_Fill_ReproducesTorchRandn(string key, int count, int seed)
    {
        Dictionary<string, float[]> fixture = LoadFixture(out _);
        float[] actual = new float[count];
        new TorchCompatibleNoise.Stream(seed).Fill(actual);
        float worst = 0f;
        for (int i = 0; i < count; i++)
        {
            worst = MathF.Max(worst, MathF.Abs(actual[i] - fixture[key][i]));
        }
        output.WriteLine($"{key}: max abs difference {worst:E3}");
        Assert.True(worst <= 3e-6f, $"{key}: {worst}");
    }

    [Fact]
    public void TorchCompatibleNoise_RandnAndStreamFill_DrawTheSameNumbers_AsTorch()
    {
        // The one owner serves both callers: diffusion samplers take tensors (Randn), the speech dither fills a span. Same seed, same bits, and both equal torch.
        Dictionary<string, float[]> fixture = LoadFixture(out _);
        using Tensor viaRandn = TorchCompatibleNoise.Randn(new TensorShape(37), 12345);
        float[] viaFill = new float[37];
        new TorchCompatibleNoise.Stream(12345).Fill(viaFill);
        Assert.Equal(viaFill, viaRandn.AsReadOnlySpan<float>().ToArray());
        float[] expected = fixture["randn_37_seed12345"];
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(MathF.Abs(expected[i] - viaFill[i]) <= 3e-6f);
        }
    }

    [Fact]
    public void TorchCompatibleNoise_FillContinuesTheStream_AsTwoTorchDrawsDo()
    {
        // Two Fill calls on one stream are the two halves of one longer draw only when the first count is a multiple of 16 (torch fills in blocks of 16).
        float[] whole = new float[64];
        new TorchCompatibleNoise.Stream(7).Fill(whole);
        TorchCompatibleNoise.Stream stream = new(7);
        float[] first = new float[32];
        float[] second = new float[32];
        stream.Fill(first);
        stream.Fill(second);
        Assert.Equal(whole[..32], first);
        Assert.Equal(whole[32..], second);
    }

    [Fact]
    public void TorchCompatibleNoise_RefusesCountsTorchDrawsByAnotherPath() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new TorchCompatibleNoise.Stream(5).Fill(new float[5]));

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(400)]
    public void HannWindow_GetSymmetric_MatchesTorch(int width)
    {
        Dictionary<string, float[]> fixture = LoadFixture(out _);
        float[] expected = fixture[$"hann_symmetric_{width}"];
        float[] actual = HannWindow.GetSymmetric(width);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < width; i++)
        {
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= 1e-6f, $"sample {i}: {actual[i]} vs {expected[i]}");
        }
        // The periodic window the other models use is a different function; the two must not be confused.
        if (width > 2)
        {
            Assert.NotEqual(actual[1], HannWindow.Get(width)[1]);
        }
    }

    [Theory]
    [InlineData("mel_dithered", 1e-5f)]
    [InlineData("mel_plain", 0f)]
    public void FeatureExtractor_MatchesTorchFeatures(string key, float dither)
    {
        Dictionary<string, float[]> fixture = LoadFixture(out float[] clip);
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "tiny")) with { Dither = dither };
        CohereAsrFeatureExtractor extractor = new(config);
        using Tensor features = extractor.Compute(clip);
        float[] actual = features.AsReadOnlySpan<float>().ToArray();
        float[] expected = fixture[key];
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, norm = 0;
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            difference += d * d;
            norm += (double)expected[i] * expected[i];
            worst = MathF.Max(worst, MathF.Abs((float)d));
        }
        double relative = Math.Sqrt(difference / norm);
        output.WriteLine($"{key}: {features.Shape[0]} frames, relative L2 {relative:E3}, max abs {worst:E3}");
        Assert.True(relative <= 1e-5, $"{key}: relative {relative}");
    }

    [Fact]
    public void MelSpectrogramExtractor_PresetsLeaveTheCohereSwitchesOff()
    {
        // The two switches the Cohere front end turns on default to off, so every other model's features are what they were.
        foreach (MelSpectrogramExtractor.Config config in new[]
        {
            MelSpectrogramExtractor.WhisperConfig(), MelSpectrogramExtractor.WhisperConfig(128), MelSpectrogramExtractor.Kokoro24kConfig(),
            MelSpectrogramExtractor.IndexTts2RefMelConfig(),
        })
        {
            Assert.False(config.SymmetricWindow);
            Assert.False(config.ZeroPadEdges);
        }
    }

    [Fact]
    public void EnergyChunkPlanner_ShortClipIsOneChunk()
    {
        float[] audio = new float[1000];
        Assert.Equal([(0, 1000)], EnergyChunkPlanner.Plan(audio, 1000, 100, 10));
        Assert.Empty(EnergyChunkPlanner.Plan([], 1000, 100, 10));
    }

    [Fact]
    public void EnergyChunkPlanner_CutsAtTheQuietestWindowOfTheLastStretch_AndCoversTheClipExactly()
    {
        // Ones, with a silent window at 70..80 inside the first search stretch (50..100) and a partly silent one at 120..124 inside the second (120..170).
        float[] audio = new float[230];
        Array.Fill(audio, 1f);
        Array.Clear(audio, 70, 10);
        Array.Clear(audio, 120, 4);
        IReadOnlyList<(int Start, int End)> chunks = EnergyChunkPlanner.Plan(audio, chunkSamples: 100, boundaryContextSamples: 50, energyWindowSamples: 10);
        output.WriteLine(string.Join(" ", chunks));
        Assert.Equal((0, 70), chunks[0]);
        Assert.Equal(0, chunks[0].Start);
        Assert.Equal(audio.Length, chunks[^1].End);
        for (int i = 1; i < chunks.Count; i++)
        {
            Assert.Equal(chunks[i - 1].End, chunks[i].Start);
            Assert.True(chunks[i].End - chunks[i].Start <= 100);
        }
    }

    [Fact]
    public void EnergyChunkPlanner_FirstOfEqualWindowsWins_AndTheStretchsLastWindowIsNeverACandidate()
    {
        float[] audio = new float[300];
        Array.Fill(audio, 1f);
        // Silence at 60..70 and 80..90 ties; the first wins. The final window 90..100 is also silent and cannot be chosen.
        Array.Clear(audio, 60, 10);
        Array.Clear(audio, 80, 10);
        Array.Clear(audio, 90, 10);
        IReadOnlyList<(int Start, int End)> chunks = EnergyChunkPlanner.Plan(audio, 100, 50, 10);
        Assert.Equal(60, chunks[0].End);
    }

    [Fact]
    public void EnergyChunkPlanner_StretchNoWiderThanOneWindowCutsAtItsMiddle()
    {
        float[] audio = new float[250];
        Array.Fill(audio, 1f);
        IReadOnlyList<(int Start, int End)> chunks = EnergyChunkPlanner.Plan(audio, 100, 10, 10);
        Assert.Equal(95, chunks[0].End);
    }
}
