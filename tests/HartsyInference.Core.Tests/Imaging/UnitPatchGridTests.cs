using HartsyInference.Core.Imaging;
using Xunit;

namespace HartsyInference.Core.Tests.Imaging;

/// <summary>Where patches lie in the unit square and which patch holds a point.</summary>
public sealed class UnitPatchGridTests
{
    [Fact]
    public void ATwoByThreeGridOverABoxHasRowMajorCentresAndEqualSizes()
    {
        float[] centres = new float[12], sizes = new float[12];

        UnitPatchGrid.Fill(2, 3, [0.5f, 0.25f, 0.3f, 0.5f], centres, sizes);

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
        Assert.Throws<ArgumentException>(() => UnitPatchGrid.Fill(0, 3, [0f, 0f, 1f, 1f], new float[2], new float[2]));
        Assert.Throws<ArgumentException>(() => UnitPatchGrid.Fill(1, 1, [0f, 0f, 1f], new float[2], new float[2]));
        Assert.Throws<ArgumentOutOfRangeException>(() => UnitPatchGrid.PatchUnder(0.5f, 0.5f, 2, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => UnitPatchGrid.PatchUnder(float.NaN, 0.5f, 2, 2));
        Assert.Throws<ArgumentException>(() => UnitPatchGrid.Fill(1, 1, [0f, 0f, 1f, 1f], new float[3], new float[2]));
    }

    [Theory]
    [InlineData(0f, 0f, 0, 0)]
    [InlineData(0.5f, 0.5f, 1, 1)]
    [InlineData(1f, 1f, 1, 2)]
    [InlineData(0.999f, 0.2f, 0, 2)]
    [InlineData(-3f, 7f, 1, 0)]
    public void APointFallsInTheClampedPatchOfATwoByThreeGrid(float x, float y, int row, int col) =>
        Assert.Equal((row, col), UnitPatchGrid.PatchUnder(x, y, 2, 3));
}
