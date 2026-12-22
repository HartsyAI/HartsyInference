using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>Checks the S2 Pro prompt and the limits of its contiguous semantic code range.</summary>
public sealed class FishAudioS2TokenizerTests
{
    [Fact]
    public void OnlyTheOfficialRepoUsesTheEmbeddedTokenizer()
    {
        Assert.True(FishAudioS2Model.UsesEmbeddedTokenizer(FishAudioS2Model.Descriptor.ResolveRepo("s2-pro")));
        Assert.False(FishAudioS2Model.UsesEmbeddedTokenizer(FishAudioS2Model.Descriptor.ResolveRepo("other/s2-pro")));
    }

    [Fact]
    public void TaggedSpeechMatchesThePublisherTokenizer()
    {
        GgufTokenizer tokenizer = HfTokenizerJson.LoadFishAudioS2();
        const string turn = "<|im_start|>user\n[happy] Hello!<|im_end|>\n<|im_start|>assistant\n<|voice|><|semantic:0|><|semantic:4095|>";
        int[] expected = [151644, 872, 198, 34477, 11144, 60, 21927, 0, 151645, 198, 151644, 77091, 198, 151673, 151678, 155773];
        Assert.Equal(expected, tokenizer.Encode(turn, addSpecial: true));
        Assert.Equal(151654, tokenizer.SpecialId("<|vision_pad|>"));
        Assert.Null(tokenizer.SpecialId("<|semantic:4096|>"));
    }
}
