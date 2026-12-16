using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The rows each gesture plays, and the gestures a held left button rules out.</summary>
public sealed class DexterStepDecoderTests
{
    private static readonly DexterActionCoordinates Coordinates = new(DexterConfig.FromJson(DexterTestConfig.Shipped));

    private static float[] One(DexterGesture gesture)
    {
        float[] logits = new float[7];
        logits[(int)gesture] = 5f;
        return logits;
    }

    private static DexterStep Step(DexterGesture gesture, bool leftHeld) =>
        DexterStepDecoder.Decode(Coordinates, 0.25f, 0.75f, One(gesture), leftHeld, 4, 1280, 720);

    private static float[] Column(DexterStep step, int column) => Enumerable.Range(0, 4).Select(r => step.Rows[(r * 5) + column]).ToArray();

    [Theory]
    [InlineData(DexterGesture.Up, new float[] { 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0 })]
    [InlineData(DexterGesture.Hold, new float[] { 1, 1, 1, 1 }, new float[] { 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0 })]
    [InlineData(DexterGesture.Click, new float[] { 1, 0, 0, 0 }, new float[] { 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0 })]
    [InlineData(DexterGesture.DoubleClick, new float[] { 1, 0, 1, 0 }, new float[] { 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0 })]
    [InlineData(DexterGesture.RightClick, new float[] { 0, 0, 0, 0 }, new float[] { 1, 0, 0, 0 }, new float[] { 0, 0, 0, 0 })]
    [InlineData(DexterGesture.ScrollUp, new float[] { 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0 }, new float[] { 1, 0, 0, 0 })]
    [InlineData(DexterGesture.ScrollDown, new float[] { 0, 0, 0, 0 }, new float[] { 0, 0, 0, 0 }, new float[] { -1, 0, 0, 0 })]
    public void EachGestureWritesItsRowsWithTheLeftButtonUp(DexterGesture gesture, float[] left, float[] right, float[] scroll)
    {
        DexterStep step = Step(gesture, leftHeld: false);

        Assert.Equal(gesture, step.Gesture);
        Assert.Equal(20, step.Rows.Length);
        Assert.Equal(left, Column(step, 2));
        Assert.Equal(right, Column(step, 3));
        Assert.Equal(scroll, Column(step, 4));
    }

    [Fact]
    public void MovingWhileTheLeftButtonIsHeldKeepsItDownOnTheFirstRowOnly() =>
        Assert.Equal([1f, 0f, 0f, 0f], Column(Step(DexterGesture.Up, leftHeld: true), 2));

    [Theory]
    [InlineData(DexterGesture.RightClick)]
    [InlineData(DexterGesture.ScrollUp)]
    [InlineData(DexterGesture.ScrollDown)]
    public void AGestureThatNeedsTheLeftButtonUpIsNotChosenWhileItIsHeld(DexterGesture masked)
    {
        float[] logits = new float[7];
        logits[(int)masked] = 9f;
        logits[(int)DexterGesture.Hold] = 1f;

        DexterStep step = DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, logits, leftHeld: true, 4, 1280, 720);

        Assert.Equal(DexterGesture.Hold, step.Gesture);
    }

    [Theory]
    [InlineData(0, true)]
    [InlineData(1, false)]
    [InlineData(4, true)]
    [InlineData(6, false)]
    public void AGestureScoreThatIsNotFiniteIsRefusedWhetherOrNotAHeldButtonMasksIt(int index, bool leftHeld)
    {
        float[] logits = [0f, 1f, 0f, 0f, 0f, 0f, 0f];
        logits[index] = float.NaN;

        Assert.Throws<ArgumentException>(() => DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, logits, leftHeld, 4, 1280, 720));
        logits[index] = float.NegativeInfinity;
        Assert.Throws<ArgumentException>(() => DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, logits, leftHeld, 4, 1280, 720));
    }

    [Fact]
    public void EveryRowCarriesTheSamePointerAfterTheEncodingRoundTrip()
    {
        DexterStep step = Step(DexterGesture.Click, leftHeld: false);

        for (int row = 0; row < 4; row++)
        {
            Assert.Equal(0.25f, step.Rows[row * 5], 4);
            Assert.Equal(0.75f, step.Rows[(row * 5) + 1], 4);
        }
    }

    [Fact]
    public void APointerOutsideTheUnitSquareIsClampedToItsEdge()
    {
        DexterStep step = DexterStepDecoder.Decode(Coordinates, 3f, -2f, One(DexterGesture.Up), false, 4, 1280, 720);

        Assert.Equal(1f, step.Rows[0], 4);
        Assert.Equal(0f, step.Rows[1], 4);
    }

    [Fact]
    public void AStepNeedsSevenScoresFourRowsAndAFinitePointer()
    {
        Assert.Throws<ArgumentException>(() => DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, new float[6], false, 4, 1280, 720));
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, new float[7], false, 3, 1280, 720));
        Assert.Throws<ArgumentException>(() => DexterStepDecoder.Decode(Coordinates, float.NaN, 0.5f, new float[7], false, 4, 1280, 720));
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, new float[7], false, 4, 0, 720));
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, new float[7], false, 4, 1280, 0));
    }

    [Fact]
    public void ALongerStepKeepsTheSecondPressOnTheThirdRowAndNothingAfter()
    {
        DexterStep step = DexterStepDecoder.Decode(Coordinates, 0.5f, 0.5f, One(DexterGesture.DoubleClick), false, 8, 1280, 720);

        Assert.Equal(40, step.Rows.Length);
        Assert.Equal([1f, 0f, 1f, 0f, 0f, 0f, 0f, 0f], Enumerable.Range(0, 8).Select(r => step.Rows[(r * 5) + 2]).ToArray());
    }
}
