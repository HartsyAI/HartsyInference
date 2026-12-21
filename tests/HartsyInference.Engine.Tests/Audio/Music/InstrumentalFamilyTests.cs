using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The families that make an instrumental song with one line of their own mapping: they declare the input, and send their own instrumental tag as the lyrics.</summary>
public sealed class InstrumentalFamilyTests
{
    [Theory]
    [InlineData("acestep")]
    [InlineData("acemusicflash")]
    [InlineData("minimaxmusic3")]
    [InlineData("yue2")]
    public void TheFamilyDeclaresTheInput_AndTheOthersRefuseIt(string family)
    {
        MusicConstraints constraints = MusicRecipeRegistry.Resolve(family)!.Constraints;
        MusicRequest request = new() { Prompt = "la", Instrumental = true };

        Assert.DoesNotContain(nameof(MusicRequest.Instrumental), MusicRequestValidator.CheckInputs(family, constraints, request));
    }

    [Theory]
    [InlineData("musicgen")]
    [InlineData("heartmula")]
    public void AFamilyWithoutItRefusesByName(string family)
    {
        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.CheckInputs(family, MusicRecipeRegistry.Resolve(family)!.Constraints, new MusicRequest { Prompt = "la", Instrumental = true }));

        Assert.Contains(nameof(MusicRequest.Instrumental), error.Message);
    }

    [Fact]
    public void TheAceFamiliesSendTheirInstrumentalTagInPlaceOfTheWords()
    {
        MusicRequest sung = new() { Prompt = "[verse]\nla la" };
        MusicRequest instrumental = sung with { Instrumental = true };

        Assert.Equal("[verse]\nla la", AceStepMusicModel.LyricsOf(sung));
        Assert.Equal("[Instrumental]", AceStepMusicModel.LyricsOf(instrumental));
        Assert.Equal("[verse]\nla la", MiniMaxMusic3MusicModel.LyricsOf(sung));
        Assert.Equal("[instrumental]", MiniMaxMusic3MusicModel.LyricsOf(instrumental));
        Assert.Equal("[verse]\nla la", AceFlashMusicModel.BuildRequest(sung with { Genre = "folk" }).Lyrics);
        Assert.Equal("[Instrumental]", AceFlashMusicModel.BuildRequest(instrumental with { Genre = "folk" }).Lyrics);
    }

    /// <summary>ACE-Step v1 accepts the flag, so it must send the instrumental tag in place of the words. Without it the words are sung and the
    /// result reports them dropped. An empty prompt stays empty, as before.</summary>
    [Fact]
    public void TheAceStepV1SendsTheInstrumentalTagInPlaceOfTheWords()
    {
        MusicRequest sung = new() { Prompt = "[verse]\nla la" };

        Assert.Equal("[verse]\nla la", AceStepMusicModel.V1LyricsOf(sung));
        Assert.Equal("[Instrumental]", AceStepMusicModel.V1LyricsOf(sung with { Instrumental = true }));

        Assert.Equal(string.Empty, AceStepMusicModel.V1LyricsOf(new MusicRequest { Prompt = "", Genre = "folk" }));
    }
}
