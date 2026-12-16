using HartsyInference.Core.Imaging;
using Xunit;

namespace HartsyInference.Core.Tests.Imaging;

/// <summary>The square window that follows a cursor over a frame.</summary>
public sealed class CursorWindowTests
{
    [Theory]
    [InlineData(0.5f, 0.5f, 388, 138)]
    [InlineData(0f, 0f, 0, 0)]
    [InlineData(1f, 1f, 776, 276)]
    public void TheCropFollowsTheCursorAndStaysInsideTheFrame(float x, float y, int originX, int originY) =>
        Assert.Equal((originX, originY), CursorWindow.Origin(x, y, 1000, 500, 224));

    [Fact]
    public void AWindowLargerThanTheFrameIsHeldToOverlapItAndTheBoxCanLeaveTheUnitSquare()
    {
        Assert.Equal((-62, -72), CursorWindow.Origin(0.5f, 0.5f, 100, 80, 224));

        float[] box = CursorWindow.Box(0.5f, 0.5f, 100, 80, 224);

        Assert.Equal([-0.62f, -0.9f, 2.24f, 2.8f], box.Select(v => MathF.Round(v, 5)).ToArray());
    }

    [Fact]
    public void ACursorOnTheHalfPixelRoundsToTheEvenPixelAsTorchDoes()
    {
        // 0.25 * 10 = 2.5 rounds to 2 and 0.75 * 10 = 7.5 rounds to 8; a window of 2 then starts one pixel before the centre.
        Assert.Equal((1, 4), CursorWindow.Origin(0.25f, 0.5f, 10, 10, 2));
        Assert.Equal((7, 4), CursorWindow.Origin(0.75f, 0.5f, 10, 10, 2));
    }

    [Fact]
    public void ABoxIsTheOriginAndWindowAsFractionsOfTheFrame()
    {
        float[] box = CursorWindow.Box(0.5f, 0.5f, 1000, 500, 224);

        Assert.Equal([0.388f, 0.276f, 0.224f, 0.448f], box.Select(v => MathF.Round(v, 5)).ToArray());
    }

    [Fact]
    public void ACursorFarOutsideTheFrameIsHeldAtItsEdgeInsteadOfOverflowing()
    {
        Assert.Equal((776, 276), CursorWindow.Origin(1e30f, 1e30f, 1000, 500, 224));
        Assert.Equal((0, 0), CursorWindow.Origin(-1e30f, -1e30f, 1000, 500, 224));
    }

    [Fact]
    public void ACursorThatIsNotFiniteOrAWindowOfNothingIsRefused()
    {
        Assert.Throws<ArgumentException>(() => CursorWindow.Origin(float.NaN, 0.5f, 10, 10, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => CursorWindow.Origin(0.5f, 0.5f, 10, 10, 0));
    }
}
