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

    [Fact]
    public void TheRecipeHookRunsTheSameCheck()
    {
        IMusicRecipe recipe = MusicRecipeRegistry.Resolve("yue2")!;

        recipe.ValidateRequest(Filled());
        Assert.Throws<ArgumentException>(() => recipe.ValidateRequest(Filled() with { Yue2Cot = "x" }));
    }

    [Theory]
    [InlineData("", "Full")]
    [InlineData(" FULL ", "Full")]
    [InlineData("melody", "Melody")]
    [InlineData("none", "Off")]
    public void ThePlanningModeIsParsedCaseInsensitively(string value, string expected) =>
        Assert.Equal(expected, Yue2RequestMapping.ParseCot(value).ToString());
}
