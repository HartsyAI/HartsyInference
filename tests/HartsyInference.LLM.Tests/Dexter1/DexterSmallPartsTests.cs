using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>Head-token offsets, the status rule and the cursor encoding.</summary>
public sealed class DexterSmallPartsTests
{
    [Fact]
    public void TheShippedHeadTokensAreTwoStatusAndTwoSharedActionRows() =>
        Assert.Equal(new DexterHeadTokens(4, 2, 4, 2, 2, 2), DexterHeadTokens.Create(2, 2));

    [Fact]
    public void WithoutSharedTokensThePointerAndTheStepExpertTakeOneRowEach()
    {
        Assert.Equal(new DexterHeadTokens(4, 2, 4, 1, 2, 1), DexterHeadTokens.Create(2, null));
        Assert.Equal(new DexterHeadTokens(5, 3, 5, 1, 2, 1), DexterHeadTokens.Create(3, null));
    }

    [Fact]
    public void HeadTokenCountsMustBePositive()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterHeadTokens.Create(0, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterHeadTokens.Create(2, 0));
    }

    [Theory]
    [InlineData(0.1f, 0.2f, 0.85f, 0.9f, null)]
    [InlineData(0.1f, 0.95f, 0.9f, 0.9f, DexterTaskStatus.Complete)]
    [InlineData(0.1f, 0.1f, 0.95f, 0.9f, DexterTaskStatus.Impossible)]
    [InlineData(0.0f, 0.95f, 0.95f, 0.9f, DexterTaskStatus.Complete)]
    [InlineData(0.0f, 0.91f, 0.99f, 0.9f, DexterTaskStatus.Impossible)]
    [InlineData(0.0f, 0.9f, 0.1f, 0.9f, DexterTaskStatus.Complete)]
    public void OnlyAStatusThatCrossedItsThresholdIsReportedAndTheLargerOfTwoWins(
        float progress, float complete, float impossible, float threshold, DexterTaskStatus? expected) =>
        Assert.Equal(expected, DexterStatusRule.Crossed([progress, complete, impossible], threshold, threshold));

    [Fact]
    public void TheThresholdsAreSeparate()
    {
        Assert.Null(DexterStatusRule.Crossed([0f, 0.8f, 0.2f], 0.9f, 0.5f));
        Assert.Equal(DexterTaskStatus.Complete, DexterStatusRule.Crossed([0f, 0.8f, 0.2f], 0.7f, 0.5f));
        Assert.Throws<ArgumentException>(() => DexterStatusRule.Crossed([0.5f, 0.5f], 0.9f, 0.9f));
    }

    [Fact]
    public void TheCursorOfAStateRowIsItsUnitPositionAndTheEncodingFollowsTheFloat32Formula()
    {
        DexterConfig config = DexterConfig.FromJson(DexterTestConfig.Minimal);
        DexterActionCoordinates coordinates = new(config);
        float[] rows = [0.25f, 0.75f, 1f, 0f, 0.5f, 0.5f, 0.5f, 0f, 1f, 0f];

        Assert.Equal([0.25f, 0.75f, 0.5f, 0.5f], DexterActionCoordinates.CursorUnit(rows));
        float[] encoded = coordinates.EncodeState(rows, 1300, 764);

        // x = 0.25 of 1300 px = 325 px: (325 - 650) / 300; y = 0.75 of 764 px = 573 px: (573 - 382) / 300; buttons and scroll map unit to signed.
        Assert.Equal((325f - 650f) / 300f, encoded[0], 5);
        Assert.Equal((573f - 382f) / 300f, encoded[1], 5);
        Assert.Equal([1f, -1f, 0f], encoded[2..5]);
        Assert.Equal([-1f, 1f, -1f], encoded[7..10]);
    }

    [Fact]
    public void StateRowsAreFiveValuesAndAScreenHasASize()
    {
        DexterConfig config = DexterConfig.FromJson(DexterTestConfig.Minimal);
        DexterActionCoordinates coordinates = new(config);

        Assert.Throws<ArgumentException>(() => coordinates.EncodeState(new float[7], 100, 100));
        Assert.Throws<ArgumentOutOfRangeException>(() => coordinates.EncodeState(new float[5], 0, 100));
        Assert.Throws<ArgumentException>(() => DexterActionCoordinates.CursorUnit([]));
        Assert.Throws<ArgumentException>(() => DexterActionCoordinates.CursorUnit([float.NaN, 0f, 0f, 0f, 0f]));
        Assert.Throws<ArgumentException>(() => coordinates.EncodeState([0f, float.PositiveInfinity, 0f, 0f, 0f], 100, 100));
    }
}
