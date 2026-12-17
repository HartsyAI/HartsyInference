using System.Security.Cryptography;
using System.Text;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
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
        // The whole LTX-2 text, not only its ends: length and SHA-256 of the UTF-8 bytes of upstream's string.
        Assert.Equal(1171, LtxVideo2Recipe.DefaultNegativePrompt.Length);
        Assert.Equal("5d3fc170ddbab647fd3baf4694dfcca44dd817fe489bc3ab0684e12505472be4",
            Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(LtxVideo2Recipe.DefaultNegativePrompt))));
        Assert.StartsWith("Static, 2D cartoon, ", Kandinsky5VideoRecipe.DefaultNegativePrompt);
    }

    /// <summary>Each pipeline's own resolver, the one its Generate encodes, per family default.</summary>
    public static TheoryData<string, Func<VideoRequest, string>, string> Pipelines => new()
    {
        { "Wan T2V/I2V", WanVideoRecipePipeline.ResolveNegativePrompt, WanVideoRecipe.DefaultNegativePrompt },
        { "Wan VACE", WanVaceRecipePipeline.ResolveNegativePrompt, WanVideoRecipe.DefaultNegativePrompt },
        { "Wan S2V", WanS2VRecipePipeline.ResolveNegativePrompt, WanVideoRecipe.DefaultNegativePrompt },
        { "Wan Animate", WanAnimateRecipePipeline.ResolveNegativePrompt, WanVideoRecipe.DefaultNegativePrompt },
        { "Wan Animate 2", WanAnimate2RecipePipeline.ResolveNegativePrompt, WanVideoRecipe.DefaultNegativePrompt },
        { "LTX-Video", LtxVideoRecipePipeline.ResolveNegativePrompt, LtxVideoRecipe.DefaultNegativePrompt },
        { "LTX-2", LtxVideo2RecipePipeline.ResolveNegativePrompt, LtxVideo2Recipe.DefaultNegativePrompt },
        { "Kandinsky 5", Kandinsky5VideoRecipePipeline.ResolveNegativePrompt, Kandinsky5VideoRecipe.DefaultNegativePrompt },
    };

    [Theory]
    [MemberData(nameof(Pipelines))]
    public void Pipeline_UnsetNegative_EncodesTheFamilyDefault(string family, Func<VideoRequest, string> resolve,
        string expected)
    {
        // A revert to `?? ""` gives "" for null and keeps "" and blank as they are; all three must give the default.
        Assert.Equal(expected, resolve(new VideoRequest { Prompt = "p", NegativePrompt = null }));
        Assert.Equal(expected, resolve(new VideoRequest { Prompt = "p", NegativePrompt = "" }));
        Assert.Equal(expected, resolve(new VideoRequest { Prompt = "p", NegativePrompt = "  " }));
        Assert.False(string.IsNullOrWhiteSpace(expected), family);
    }

    [Theory]
    [MemberData(nameof(Pipelines))]
    public void Pipeline_TypedNegative_IsEncodedAsTyped(string family, Func<VideoRequest, string> resolve, string expected)
    {
        Assert.NotEqual("grain", expected);
        Assert.Equal("grain", resolve(new VideoRequest { Prompt = "p", NegativePrompt = "grain" }));
        Assert.NotNull(family);
    }
}
