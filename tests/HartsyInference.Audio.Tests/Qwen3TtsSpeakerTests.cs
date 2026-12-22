using HartsyInference.Audio.Models.QwenTts;
using HartsyInference.Audio.Pipelines;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class Qwen3TtsSpeakerTests
{
    [Theory]
    [InlineData(true, 1024)]
    [InlineData(false, 2048)]
    public void BaseSpeakerVectorMatchesTheTalker(bool small, int width)
    {
        Qwen3TtsConfig cfg = small ? Qwen3TtsConfig.Default_0_6B : Qwen3TtsConfig.Default_1_7B;
        using Qwen3TtsPipeline pipeline = new(cfg);
        Assert.Equal(width, pipeline.Ecapa.EmbeddingDim);
        Assert.Equal(cfg.Talker.HiddenSize, pipeline.Ecapa.EmbeddingDim);
    }
}
