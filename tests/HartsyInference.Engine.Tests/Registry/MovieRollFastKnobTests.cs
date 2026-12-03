using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary><c>numerics.movieRollFast</c> is the opt-in fast lane (F16 block attention): off by default, so the default stays the exact F32 lane; on, it narrows the attention like <c>numerics.movieRollAttentionF16</c>
/// and changes nothing else (the KV cache and the GEMM lane keep their own knobs).</summary>
public sealed class MovieRollFastKnobTests
{
    [Fact]
    public void TheDefaultKeepsTheExactF32Lane()
    {
        KnobStore.ResetOverrides();
        Assert.False(EngineKnobs.MovieRollFast.Value);
        Assert.False(MovieRollRecipe.AttentionF16Requested);
        Assert.True(EngineKnobs.MovieRollExactGemm.Value);
    }

    [Fact]
    public void TheFastLaneNarrowsTheAttentionAndNothingElse()
    {
        try
        {
            KnobStore.Set(EngineKnobs.MovieRollFast, true);
            Assert.True(MovieRollRecipe.AttentionF16Requested);
            Assert.True(EngineKnobs.MovieRollExactGemm.Value);
            Assert.Null(EngineKnobs.MovieRollKv.Value);
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }

    [Fact]
    public void TheOlderAttentionKnobStillWorksAlone()
    {
        try
        {
            KnobStore.Set(EngineKnobs.MovieRollAttentionF16, true);
            Assert.True(MovieRollRecipe.AttentionF16Requested);
            Assert.False(EngineKnobs.MovieRollFast.Value);
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }
}
