using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>A video recipe's negative prompt when the caller gives none: the family's upstream default, with a blank one treated as
/// not given (SwarmUI sends an unset negative as an empty string).</summary>
public sealed class RecipeNegativePromptTests
{
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public void NoNegative_GivesTheUpstreamDefault(string? requested)
    {
        Assert.Equal("upstream", RecipeNegativePrompt.OrDefault(requested, "upstream"));
    }

    [Fact]
    public void ATypedNegative_IsKept()
    {
        Assert.Equal("grain", RecipeNegativePrompt.OrDefault("grain", "upstream"));
    }

    [Fact]
    public void FamilyDefaults_AreUpstreamTexts()
    {
        // Wan2.2 wan/configs/shared_config.py sample_neg_prompt: 137 characters, 27 full-width commas.
        Assert.Equal(137, WanVideoRecipe.DefaultNegativePrompt.Length);
        Assert.Equal(27, WanVideoRecipe.DefaultNegativePrompt.Count(c => c == '\uFF0C'));
        Assert.Equal("worst quality, inconsistent motion, blurry, jittery, distorted", LtxVideoRecipe.DefaultNegativePrompt);
        Assert.StartsWith("has_subtitles, has_blurbox, ", LtxVideo2Recipe.DefaultNegativePrompt);
        Assert.EndsWith("stylized filters, or AI artifacts.", LtxVideo2Recipe.DefaultNegativePrompt);
        Assert.StartsWith("Static, 2D cartoon, ", Kandinsky5VideoRecipe.DefaultNegativePrompt);
    }
}
