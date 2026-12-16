using HartsyInference.Core.Rope;
using Xunit;

namespace HartsyInference.Core.Tests.Rope;

/// <summary>Three-axis positions laid slot by slot: text advances all axes, a grid takes its row and column and moves on by its longer side, a grid
/// laid inside another takes the outer patch under each of its centres, a floating slot takes a position later.</summary>
public sealed class MRopeSlotBuilderTests
{
    private static (int T, int H, int W) At(int[] positions, int length, int slot) =>
        (positions[slot], positions[length + slot], positions[(2 * length) + slot]);

    [Fact]
    public void TextAdvancesAllThreeAxesTogether()
    {
        MRopeSlotBuilder builder = new();

        Assert.Equal(0, builder.AddText(3));
        Assert.Equal(3, builder.AddText(2));
        int[] positions = builder.ToPositions();

        Assert.Equal(5, builder.Count);
        Assert.Equal(5, builder.NextPosition);
        Assert.Equal([0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4], positions);
    }

    [Fact]
    public void AGridTakesItsRowAndColumnAndMovesTheNextPositionByItsLongerSide()
    {
        MRopeSlotBuilder builder = new();
        builder.AddText(2);

        MRopeGridSlots grid = builder.AddGrid(2, 3);
        builder.AddText(1);
        int[] positions = builder.ToPositions();

        Assert.Equal(new MRopeGridSlots(2, 2, 2, 3), grid);
        Assert.Equal((2, 2, 2), At(positions, 9, 2));
        Assert.Equal((2, 2, 4), At(positions, 9, 4));
        Assert.Equal((2, 3, 3), At(positions, 9, 6));
        Assert.Equal((5, 5, 5), At(positions, 9, 8));
    }

    [Fact]
    public void AGridInsideAnotherTakesTheOuterPatchUnderEachOfItsCentresAndStillMovesOn()
    {
        MRopeSlotBuilder builder = new();
        builder.AddText(1);
        MRopeGridSlots frame = builder.AddGrid(2, 2);

        MRopeGridSlots crop = builder.AddGrid(1, 2, frame, [0.5f, 0f, 0.5f, 0.5f]);
        int next = builder.AddText(1);
        int[] positions = builder.ToPositions();

        // Centres (0.625, 0.25) and (0.875, 0.25) both lie in frame patch row 0, column 1; the crop then moves on by its longer side, 2.
        Assert.Equal((1, 1, 2), At(positions, 8, crop.FirstSlot));
        Assert.Equal((1, 1, 2), At(positions, 8, crop.FirstSlot + 1));
        Assert.Equal((5, 5, 5), At(positions, 8, next));
    }

    [Fact]
    public void AFloatingSlotMovesNothingAndTakesThePositionItIsPlacedAt()
    {
        MRopeSlotBuilder builder = new();
        builder.AddText(1);
        MRopeGridSlots frame = builder.AddGrid(2, 2);
        int state = builder.AddFloating();
        int after = builder.AddText(1);

        builder.PlaceAtPatch(state, frame, 1, 0);
        int[] positions = builder.ToPositions();

        Assert.Equal((1, 2, 1), At(positions, 7, state));
        Assert.Equal((3, 3, 3), At(positions, 7, after));
    }

    [Fact]
    public void AnEmptyGridOrANegativeTextRunIsRefused()
    {
        MRopeSlotBuilder builder = new();

        Assert.Throws<ArgumentOutOfRangeException>(() => builder.AddGrid(0, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => builder.AddText(-1));
    }
}
