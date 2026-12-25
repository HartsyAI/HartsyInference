using HartsyInference.Audio.Dsp;
using HartsyInference.Audio.Models.FishAudio;
using Xunit;

namespace HartsyInference.Audio.Tests.Sampling;

public sealed class Drama3NucleusBoundaryTests
{
    private static readonly float[] CrossingLogits = [MathF.Log(0.92f), MathF.Log(0.08f)];

    [Fact]
    public void RepetitionRedrawCanSelectEndTokenAtTheCrossing()
    {
        FishAudioDrama3Config config = Config();
        int ended = 0;
        for (int seed = 0; seed < 1024; seed++)
        {
            FishAudioDrama3Sampler sampler = new(config, seed, temperature: 1, topP: 0.9f, topK: 2);
            sampler.Prime([0]);
            int token = sampler.SampleMain(CrossingLogits, [0, 8]);
            Assert.True(token is 0 or 8);
            if (token == 8) ended++;
        }
        Assert.True(ended > 0, "The EOS crossing token was never selected during repetition-aware redraw.");
    }

    [Fact]
    public void MainDrawKeepsTheCrossingTokenButHonorsTopK()
    {
        int ended = 0;
        for (int seed = 0; seed < 1024; seed++)
        {
            FishAudioDrama3Sampler sampler = new(Config(), seed, temperature: 1, topP: 0.95f, topK: 2);
            if (sampler.SampleMain(CrossingLogits, [0, 8]) == 8) ended++;
            FishAudioDrama3Sampler limited = new(Config(), seed, temperature: 1, topP: 0.95f, topK: 1);
            Assert.Equal(0, limited.SampleMain(CrossingLogits, [0, 8]));
        }
        Assert.True(ended > 0, "The main-token draw never selected the crossing token.");
    }

    [Fact]
    public void TopTokenAlreadyAboveTopPDoesNotAdmitAnotherToken()
    {
        float[] logits = [MathF.Log(0.99f), MathF.Log(0.01f)];
        FishAudioSampling.Scratch scratch = new(2);
        for (int seed = 0; seed < 1024; seed++)
        {
            uint rng = DeterministicRng.Seed(seed);
            Assert.Equal(0, FishAudioSampling.Sample(logits, 1, 0.95f, 2, ref rng, scratch,
                temperatureFirst: true, retainCrossing: true));
        }
    }

    [Fact]
    public void AcousticAndLegacyDrawsKeepTheirExistingCutoff()
    {
        FishAudioSampling.Scratch scratch = new(2);
        for (int seed = 0; seed < 1024; seed++)
        {
            uint rng = DeterministicRng.Seed(seed);
            Assert.Equal(0, FishAudioSampling.Sample(CrossingLogits, 1, 0.95f, 2, ref rng, scratch, temperatureFirst: true));
            FishAudioDrama3Sampler sampler = new(Config(), seed, temperature: 1, topP: 0.95f, topK: 2);
            Assert.Equal(0, sampler.SampleCode(CrossingLogits));
        }
    }

    private static FishAudioDrama3Config Config() => new()
    {
        Backbone = null!,
        Tower = new FishAudioDrama3TowerConfig
        {
            Dim = 8, IntermediateSize = 16, NumHeads = 1, NumKvHeads = 1, HeadDim = 8,
            NormEps = 1e-5f, RopeBase = 10_000, RotaryPercent = 1, VocabSize = 8,
            NumCodebooks = 2, SharedLayers = 1, BackboneCodebooks = 1,
        },
        SemanticStartId = 0, SemanticEndId = 7, EosId = 8,
    };
}
