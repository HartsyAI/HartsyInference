namespace HartsyInference.API.Tests;

public sealed class ChatStreamCommitDelayTests
{
    [Theory]
    [InlineData(30d)]
    [InlineData(2.5d)]
    [InlineData(0d)]
    [InlineData(-5d)]
    public void ASecondsValueIsTheDelay(double seconds)
    {
        TimeSpan expected = TimeSpan.FromSeconds(Math.Max(0, seconds));
        Assert.Equal(expected, new HartsyInferenceServerOptions { ChatStreamCommitSeconds = seconds }.ChatStreamCommitDelay);
    }

    [Theory]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NaN)]
    [InlineData(1e12)]
    public void AValueTheTimerCannotHoldNeverCommitsEarly(double seconds)
    {
        Assert.Equal(Timeout.InfiniteTimeSpan, new HartsyInferenceServerOptions { ChatStreamCommitSeconds = seconds }.ChatStreamCommitDelay);
    }
}
