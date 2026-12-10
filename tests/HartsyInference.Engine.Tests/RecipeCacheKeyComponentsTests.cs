using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The pipeline cache key must separate every component slot. Two requests that differ only in one encoder must not share a
/// cached pipeline, or the second silently runs the first one's encoder.</summary>
public sealed class RecipeCacheKeyComponentsTests
{
    [Fact]
    public void LingEncoderDistinguishesCachedPipelines()
    {
        string first = RecipeCacheKey.Describe(new ImageRequest { Prompt = "a", Components = new ComponentOverrides { Ling = @"C:\enc\a.safetensors" } });
        string second = RecipeCacheKey.Describe(new ImageRequest { Prompt = "a", Components = new ComponentOverrides { Ling = @"C:\enc\b.safetensors" } });

        Assert.NotEqual(first, second);
    }

    [Fact]
    public void LingAndQwenSlotsAreNotInterchangeable()
    {
        string ling = RecipeCacheKey.Describe(new ImageRequest { Prompt = "a", Components = new ComponentOverrides { Ling = "enc.safetensors" } });
        string qwen = RecipeCacheKey.Describe(new ImageRequest { Prompt = "a", Components = new ComponentOverrides { Qwen = "enc.safetensors" } });

        Assert.NotEqual(ling, qwen);
    }

    [Fact]
    public void SameLingEncoderGivesTheSameKey()
    {
        string first = RecipeCacheKey.Describe(new ImageRequest { Prompt = "a", Components = new ComponentOverrides { Ling = "enc.safetensors" } });
        string second = RecipeCacheKey.Describe(new ImageRequest { Prompt = "a", Components = new ComponentOverrides { Ling = "enc.safetensors" } });

        Assert.Equal(first, second);
    }
}
