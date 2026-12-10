using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary><c>numerics.longcatAttentionF16</c> is on by default and narrows the LongCat DiT's block self-attention to F16 on CUDA only: CPU and Vulkan keep the
/// F32 attention whatever the knob says, and <c>false</c> is the exact opt-out on CUDA.</summary>
public sealed class LongCatAttentionF16KnobTests
{
    [Fact]
    public void TheDefaultNarrowsTheAttentionOnCudaOnly()
    {
        KnobStore.ResetOverrides();
        Assert.True(EngineKnobs.LongcatAttentionF16.Value);
        Assert.True(LongCatRecipeSupport.AttentionF16For(cuda: true));
        Assert.False(LongCatRecipeSupport.AttentionF16For(cuda: false));
    }

    [Fact]
    public void FalseIsTheExactOptOut()
    {
        try
        {
            KnobStore.Set(EngineKnobs.LongcatAttentionF16, false);
            Assert.False(LongCatRecipeSupport.AttentionF16For(cuda: true));
            Assert.False(LongCatRecipeSupport.AttentionF16For(cuda: false));
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }
}
