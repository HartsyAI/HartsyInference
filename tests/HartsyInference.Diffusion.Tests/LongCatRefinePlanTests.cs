using HartsyInference.Diffusion.Pipelines.LongCat;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The refinement's frame layout against the arithmetic of the reference's <c>generate_refine</c> (the expected values
/// come from that code transcribed to Python).</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class LongCatRefinePlanTests
{
    [Theory]
    [InlineData(93, 1, false, 186, 12, 7, 13, 4, 48)]
    [InlineData(93, 13, false, 186, 0, 3, 13, 4, 44)]
    [InlineData(93, 0, false, 186, 0, 6, 0, 0, 48)]
    [InlineData(93, 1, true, 93, 12, 4, 13, 4, 24)]
    [InlineData(29, 1, false, 58, 12, 7, 13, 4, 16)]
    [InlineData(5, 1, false, 10, 12, 7, 13, 4, 4)]
    [InlineData(5, 0, false, 10, 0, 6, 0, 0, 4)]
    [InlineData(17, 13, true, 17, 0, 12, 13, 4, 4)]
    [InlineData(1, 0, true, 1, 0, 15, 0, 0, 4)]
    [InlineData(30, 5, false, 60, 8, 9, 13, 4, 16)]
    public void TheLayoutIsTheReferences(int clip, int condition, bool spatialOnly, int upsampled, int front, int back,
        int paddedCondition, int condLatents, int noisyLatents)
    {
        LongCatRefinePlan plan = LongCatRefinePlan.For(clip, condition, spatialOnly);

        Assert.Equal(new LongCatRefinePlan(upsampled, front, back, paddedCondition, condLatents, noisyLatents), plan);
        // The VAE turns the padded clip into one latent frame for the first frame and one for each four after it.
        Assert.Equal(plan.LatentFrames, 1 + (plan.PaddedFrames - 1) / 4);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(5, -1)]
    [InlineData(5, 10)]
    public void ALayoutWithNothingToRefineIsRefused(int clip, int condition) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => LongCatRefinePlan.For(clip, condition));
}
