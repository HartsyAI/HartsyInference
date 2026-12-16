using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The pointer is the best patch of the whole frame first, softened over its neighbours; inside the crop it is refined by the crop's own patches.</summary>
public sealed class DexterPointerDecoderTests
{
    private static readonly float[] QuarterCentres = [0.25f, 0.25f, 0.75f, 0.25f, 0.25f, 0.75f, 0.75f, 0.75f];
    private static readonly float[] QuarterSizes = [0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f];

    [Fact]
    public void AllTheWeightOnOnePatchPutsThePointerOnItsCentre()
    {
        (float x, float y) = DexterPointerDecoder.Decode([-100f, -100f, -100f, 0f], QuarterCentres, QuarterSizes, [false, false, false, false]);

        Assert.Equal(0.75f, x, 5);
        Assert.Equal(0.75f, y, 5);
    }

    [Fact]
    public void TheNeighbouringPatchesPullThePointerByTheirSoftmaxWeight()
    {
        (float x, float y) = DexterPointerDecoder.Decode([0f, 0f, 0f, 10f], QuarterCentres, QuarterSizes, [false, false, false, false]);

        double e = Math.Exp(-10);
        Assert.Equal((0.75 + (e * 1.25)) / (1 + (3 * e)), x, 5);
        Assert.Equal((0.75 + (e * 1.25)) / (1 + (3 * e)), y, 5);
    }

    [Fact]
    public void ABestPatchInsideTheCropIsRefinedByTheCropsPatchesAndNotByTheFrame()
    {
        // Frame: two patches. Crop: two patches over the right half of the frame, scoring far above the frame's.
        float[] centres = [0.25f, 0.5f, 0.75f, 0.5f, 0.625f, 0.5f, 0.875f, 0.5f];
        float[] sizes = [0.5f, 1f, 0.5f, 1f, 0.25f, 1f, 0.25f, 1f];

        (float x, float y) = DexterPointerDecoder.Decode([0f, 5f, 100f, 0f], centres, sizes, [false, false, true, true]);

        Assert.Equal(0.625f, x, 5);
        Assert.Equal(0.5f, y, 5);
    }

    [Fact]
    public void ABestPatchOutsideTheCropIgnoresTheCropsScores()
    {
        float[] centres = [0.25f, 0.5f, 0.75f, 0.5f, 0.625f, 0.5f, 0.875f, 0.5f];
        float[] sizes = [0.5f, 1f, 0.5f, 1f, 0.25f, 1f, 0.25f, 1f];

        (float x, float y) = DexterPointerDecoder.Decode([5f, 0f, 100f, 100f], centres, sizes, [false, false, true, true]);

        double e = Math.Exp(-5);
        Assert.Equal((0.25 + (e * 0.75)) / (1 + e), x, 5);
        Assert.Equal(0.5f, y, 5);
    }

    [Fact]
    public void PatchesOfAnotherSizeDoNotJoinTheSoftmax()
    {
        // The second patch lies within reach of the best one and scores almost as high, but it is a different size.
        (float x, _) = DexterPointerDecoder.Decode([1f, 0.9f], [0.25f, 0.5f, 0.6f, 0.5f], [0.5f, 1f, 0.2f, 1f], [false, false]);

        Assert.Equal(0.25f, x, 6);
    }

    [Fact]
    public void ScoresThatDoNotMatchThePatchesAreRefused()
    {
        Assert.Throws<ArgumentException>(() => DexterPointerDecoder.Decode([], [], [], []));
        Assert.Throws<ArgumentException>(() => DexterPointerDecoder.Decode([0f, 0f], QuarterCentres[..2], QuarterSizes[..4], [false, false]));
    }

    [Fact]
    public void ACropWithoutTheWholeFrameCannotPoint() =>
        Assert.Throws<ArgumentException>(() => DexterPointerDecoder.Decode([1f], [0.5f, 0.5f], [1f, 1f], [true]));
}
