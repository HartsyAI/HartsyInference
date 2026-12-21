using Xunit;

namespace HartsyInference.Voice.Tests;

public sealed class VoicePlaybackTests
{
    [Fact]
    public async Task RejectsATurnFlushedDuringReadThenDeliversTheNext()
    {
        using CancellationTokenSource stop = new(TimeSpan.FromSeconds(5));
        int read = 0;
        int flushed = 0;
        List<int> sizes = [];
        int Read(Span<float> buffer, out int turn)
        {
            turn = ++read;
            if (turn == 1) flushed = 1;
            return buffer.Length;
        }
        await VoicePlayback.PumpAsync(Read, 24000, () => flushed, (samples, turn) =>
        {
            sizes.Add(samples.Length);
            if (turn == 2) stop.Cancel();
            return Task.CompletedTask;
        }, stop.Token, TimeSpan.FromMilliseconds(1));
        Assert.Equal(new[] { 0, 480 }, sizes);
    }
}
