using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The YuE2 request mapping the recipe checks before a load and the loader runs with.</summary>
public sealed class Yue2RequestMappingTests
{
    private static MusicRequest Filled() => new() { Prompt = "la", Duration = 30, InferSteps = 32 };

    [Fact]
    public void ZeroKeepsTheModelDefaultAndANegativeIsRefused()
    {
        Yue2RequestMapping.Validate(Filled() with { TopK = 0, Yue2AbcTopK = 0, Yue2AbcMaxTokens = 0 });
        Assert.Equal(100, Yue2RequestMapping.Build(Filled() with { TopK = 0 }).SemanticSampling.TopK);

        foreach (MusicRequest bad in new[]
        {
            Filled() with { TopK = -1 }, Filled() with { Yue2AbcTopK = -1 }, Filled() with { Yue2AbcMaxTokens = -1 },
            Filled() with { TopP = 0 }, Filled() with { RepetitionPenalty = -1 }, Filled() with { Yue2MinTokens = -1 },
        })
        {
            Assert.ThrowsAny<ArgumentException>(() => Yue2RequestMapping.Validate(bad));
        }
    }

    [Theory]
    [InlineData(nameof(MusicRequest.TopK), -1)]
    [InlineData(nameof(MusicRequest.Yue2AbcTopK), -1)]
    [InlineData(nameof(MusicRequest.Yue2AbcMaxTokens), -1)]
    [InlineData(nameof(MusicRequest.Yue2MinTokens), -1)]
    [InlineData(nameof(MusicRequest.Yue2PenaltyWindow), 0)]
    [InlineData(nameof(MusicRequest.Yue2AbcPenaltyWindow), 101)]
    public void ASamplerErrorNamesTheRequestFieldTheCallerSet(string field, int value)
    {
        MusicRequest request = field switch
        {
            nameof(MusicRequest.TopK) => Filled() with { TopK = value },
            nameof(MusicRequest.Yue2AbcTopK) => Filled() with { Yue2AbcTopK = value },
            nameof(MusicRequest.Yue2AbcMaxTokens) => Filled() with { Yue2AbcMaxTokens = value },
            nameof(MusicRequest.Yue2MinTokens) => Filled() with { Yue2MinTokens = value },
            nameof(MusicRequest.Yue2PenaltyWindow) => Filled() with { Yue2PenaltyWindow = value },
            _ => Filled() with { Yue2AbcPenaltyWindow = value },
        };

        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() => Yue2RequestMapping.Validate(request));

        Assert.Equal(field, error.ParamName);
        Assert.Contains(field, error.Message);
    }

    [Fact]
    public void AMinimumTokenCountPastTheBudgetPrintsTheNumberAndNamesNoInternalSetting()
    {
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(
            () => Yue2RequestMapping.Validate(Filled() with { Yue2MinTokens = 9_999_999 }));

        Assert.Equal(nameof(MusicRequest.Yue2MinTokens), error.ParamName);
        Assert.DoesNotContain("MaxTokens", error.Message);
        Assert.Contains("token budget", error.Message);
        Assert.Contains("9999999", error.Message);
    }

    [Fact]
    public void TheRecipeHookRunsTheSameCheck()
    {
        IMusicRecipe recipe = MusicRecipeRegistry.Resolve("yue2")!;

        recipe.ValidateRequest(Filled(), string.Empty);
        Assert.Throws<ArgumentException>(() => recipe.ValidateRequest(Filled() with { Yue2Cot = "x" }, string.Empty));
    }

    [Theory]
    [InlineData("", "Full")]
    [InlineData(" FULL ", "Full")]
    [InlineData("melody", "Melody")]
    [InlineData("none", "Off")]
    public void ThePlanningModeIsParsedCaseInsensitively(string value, string expected) =>
        Assert.Equal(expected, Yue2RequestMapping.ParseCot(value).ToString());
}
