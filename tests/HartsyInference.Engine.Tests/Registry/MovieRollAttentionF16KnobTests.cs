using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary><c>numerics.movieRollAttentionF16</c> is on by default and narrows the MovieRoll DiT's block attention to F16 on CUDA only: CPU and Vulkan keep the F32 attention whatever the knob says, and
/// <c>false</c> is the exact opt-out on CUDA.</summary>
public sealed class MovieRollAttentionF16KnobTests
{
    [Fact]
    public void TheDefaultNarrowsTheAttentionOnCudaOnly()
    {
        KnobStore.ResetOverrides();
        Assert.True(EngineKnobs.MovieRollAttentionF16.Value);
        Assert.True(MovieRollRecipe.AttentionF16For(cuda: true));
        Assert.False(MovieRollRecipe.AttentionF16For(cuda: false));
    }

    [Fact]
    public void FalseIsTheExactOptOut()
    {
        try
        {
            KnobStore.Set(EngineKnobs.MovieRollAttentionF16, false);
            Assert.False(MovieRollRecipe.AttentionF16For(cuda: true));
            Assert.False(MovieRollRecipe.AttentionF16For(cuda: false));
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }

    [Fact]
    public void TheExactGemmLaneAndTheKvRuleKeepTheirDefaults()
    {
        KnobStore.ResetOverrides();
        Assert.True(EngineKnobs.MovieRollExactGemm.Value);
        Assert.Null(EngineKnobs.MovieRollKv.Value);
    }
}
