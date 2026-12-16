using HartsyInference.Audio.Dsp.Filtering;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>Where windows start in a recording: the hop while a whole window fits, a last window that ends with the recording, one short window for a short recording.</summary>
[Trait("Category", "Unit")]
public sealed class WindowStartsTests
{
    [Theory]
    [InlineData(1000, 400, 400, new[] { 0, 400, 600 })]
    [InlineData(1200, 400, 400, new[] { 0, 400, 800 })]
    [InlineData(1000, 400, 200, new[] { 0, 200, 400, 600 })]
    [InlineData(1000, 400, 300, new[] { 0, 300, 600 })]
    [InlineData(300, 400, 400, new[] { 0 })]
    [InlineData(400, 400, 1, new[] { 0 })]
    public void Starts_FollowTheHop_AndTheLastWindowEndsWithTheRecording(int total, int window, int hop, int[] expected) =>
        Assert.Equal(expected, RecordingFilter.WindowStarts(total, window, hop));

    [Fact]
    public void Starts_RefuseSizesThatCannotCutAWindow()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => RecordingFilter.WindowStarts(0, 400, 400));
        Assert.Throws<ArgumentOutOfRangeException>(() => RecordingFilter.WindowStarts(1000, 0, 400));
        Assert.Throws<ArgumentOutOfRangeException>(() => RecordingFilter.WindowStarts(1000, 400, 0));
    }
}
