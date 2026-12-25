using HartsyInference.Audio.Models.FishAudio;
using Xunit;

namespace HartsyInference.Audio.Tests.Sampling;

public sealed class Drama3SamplingDefaultsTests
{
    [Fact]
    public void SamplerUsesServingDefaultsButHonorsExplicitRequestSettings()
    {
        FishAudioDrama3Config config = new()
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

        FishAudioDrama3Sampler defaults = new(config, seed: 42);
        Assert.Equal(1.0f, defaults.Temperature);
        Assert.Equal(0.9f, defaults.TopP);
        Assert.Equal(30, defaults.TopK);

        FishAudioDrama3Sampler explicitRequest = new(config, seed: 42, temperature: 0.7f, topP: 0.7f, topK: 12);
        Assert.Equal(0.7f, explicitRequest.Temperature);
        Assert.Equal(0.7f, explicitRequest.TopP);
        Assert.Equal(12, explicitRequest.TopK);
    }
}
