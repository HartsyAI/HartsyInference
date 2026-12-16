using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>Where patches lie in the unit square, which patch holds a point, and where the crop around the cursor sits.</summary>
public sealed class DexterGeometryTests
{
    [Fact]
    public void ATwoByThreeGridOverABoxHasRowMajorCentresAndEqualSizes()
    {
        float[] centres = new float[12], sizes = new float[12];

        DexterPatchGeometry.Fill(2, 3, [0.5f, 0.25f, 0.3f, 0.5f], centres, sizes);

        // Patch (row 1, column 2) is index 5: x = 0.5 + 2.5 * 0.1, y = 0.25 + 1.5 * 0.25.
        Assert.Equal(0.75f, centres[10], 5);
        Assert.Equal(0.625f, centres[11], 5);
        Assert.Equal(0.55f, centres[0], 5);
        Assert.Equal(0.375f, centres[1], 5);
        for (int i = 0; i < 6; i++)
        {
            Assert.Equal(0.1f, sizes[2 * i], 5);
            Assert.Equal(0.25f, sizes[(2 * i) + 1], 5);
        }
    }

    [Fact]
    public void AGridNeedsPositiveSizesAndAFourValueBox()
    {
        Assert.Throws<ArgumentException>(() => DexterPatchGeometry.Fill(0, 3, [0f, 0f, 1f, 1f], new float[2], new float[2]));
        Assert.Throws<ArgumentException>(() => DexterPatchGeometry.Fill(1, 1, [0f, 0f, 1f], new float[2], new float[2]));
        Assert.Throws<ArgumentException>(() => DexterPatchGeometry.PatchUnder(0.5f, 0.5f, 2, 0));
    }

    [Theory]
    [InlineData(0f, 0f, 0, 0)]
    [InlineData(0.5f, 0.5f, 1, 1)]
    [InlineData(1f, 1f, 1, 2)]
    [InlineData(0.999f, 0.2f, 0, 2)]
    [InlineData(-3f, 7f, 1, 0)]
    public void APointFallsInTheClampedPatchOfATwoByThreeGrid(float x, float y, int row, int col) =>
        Assert.Equal((row, col), DexterPatchGeometry.PatchUnder(x, y, 2, 3));

    [Theory]
    [InlineData(0.5f, 0.5f, 388, 138)]
    [InlineData(0f, 0f, 0, 0)]
    [InlineData(1f, 1f, 776, 276)]
    public void TheCropFollowsTheCursorAndStaysInsideTheFrame(float x, float y, int originX, int originY) =>
        Assert.Equal((originX, originY), DexterFovea.Origin(x, y, 1000, 500, 224));

    [Fact]
    public void AWindowLargerThanTheFrameIsHeldToOverlapItAndTheBoxCanLeaveTheUnitSquare()
    {
        Assert.Equal((-62, -72), DexterFovea.Origin(0.5f, 0.5f, 100, 80, 224));

        float[] box = DexterFovea.Box(0.5f, 0.5f, 100, 80, 224);

        Assert.Equal([-0.62f, -0.9f, 2.24f, 2.8f], box.Select(v => MathF.Round(v, 5)).ToArray());
    }

    [Fact]
    public void ACursorOnTheHalfPixelRoundsToTheEvenPixelAsTorchDoes()
    {
        // 0.25 * 10 = 2.5 rounds to 2 and 0.75 * 10 = 7.5 rounds to 8; a window of 2 then starts one pixel before the centre.
        Assert.Equal((1, 4), DexterFovea.Origin(0.25f, 0.5f, 10, 10, 2));
        Assert.Equal((7, 4), DexterFovea.Origin(0.75f, 0.5f, 10, 10, 2));
    }

    [Fact]
    public void ABoxIsTheOriginAndWindowAsFractionsOfTheFrame()
    {
        float[] box = DexterFovea.Box(0.5f, 0.5f, 1000, 500, 224);

        Assert.Equal([0.388f, 0.276f, 0.224f, 0.448f], box.Select(v => MathF.Round(v, 5)).ToArray());
    }

    [Fact]
    public void ACursorThatIsNotFiniteOrAWindowOfNothingIsRefused()
    {
        Assert.Throws<ArgumentException>(() => DexterFovea.Origin(float.NaN, 0.5f, 10, 10, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterFovea.Origin(0.5f, 0.5f, 10, 10, 0));
    }
}
