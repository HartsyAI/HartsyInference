using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Audio.Pipelines;
using Xunit;

namespace HartsyInference.Audio.Tests.Whisper;

public sealed class DistilWhisperConfigTests
{
    // distil-whisper/distil-small.en at 9e4a67ca: config.json and decoder.layers.0 through .3.
    [Fact]
    public void SmallEnglish_LoadsAllFourDecoderBlocks()
    {
        WhisperConfig config = WhisperPipeline.InferConfig("distil-whisper/distil-small.en");

        Assert.Equal(12, config.EncoderLayers);
        Assert.Equal(4, config.DecoderLayers);
        Assert.Equal(51_864, config.VocabSize);
        Assert.Equal(50_257, config.StartOfTranscriptTokenId);
        Assert.False(config.IsMultilingual);
    }
}
