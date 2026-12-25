using HartsyInference.Audio.Frontends;
using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>Checks the official Music3 prompt layout against the publisher's tokenizer.</summary>
public sealed class MiniMaxMusic3TokenizerTests
{
    [Fact]
    public void OfficialCheckpointUsesTheEmbeddedVocabularyButCustomReposKeepTheirOwn()
    {
        Assert.True(MiniMaxMusic3MusicModel.UsesEmbeddedTokenizer("MiniMaxAI/MiniMax-Music3"));
        Assert.False(MiniMaxMusic3MusicModel.UsesEmbeddedTokenizer("another/MiniMax-Music3"));
    }

    [Fact]
    public void MusicControlsMatchTheCheckpointWithoutChangingOrdinaryQwen()
    {
        GgufTokenizer music = HfTokenizerJson.LoadMiniMaxMusic3();
        using Stream json = EmbeddedTokenizerResources.OpenQwen3TokenizerJson();
        GgufTokenizer qwen = HfTokenizerJson.LoadByteLevelBpe(json);
        Assert.Equal(151654, qwen.SpecialId("<|vision_pad|>"));
        Assert.Null(qwen.SpecialId("<|audio_cfg|>"));
        Assert.Null(music.SpecialId("<|vision_pad|>"));
        Assert.Equal(151670, music.SpecialId("<|audio_end|>"));

        (int[] prompt, int[] guidance) = MiniMaxMusic3Prompt.Tokenize(music,
            "Acoustic guitar, soft drums, warm vocals", "[verse]\nGolden morning along the shore\nListen to the waves once more\n");
        int[] expected =
        [
            151644, 151671, 11654, 34315, 16986, 11, 8413, 46289, 11, 8205, 46096, 151672, 151673, 28463,
            921, 58, 4450, 921, 59790, 6556, 3156, 279, 30184, 198, 38714, 311, 279, 16876, 3055, 803,
            198, 151674, 151645, 151669,
        ];
        Assert.Equal(expected, prompt);
        Array.Fill(expected, 151654, 1, expected.Length - 3);
        Assert.Equal(expected, guidance);
    }
}
