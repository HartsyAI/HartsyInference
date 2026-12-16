using HartsyInference.Cli.Dispatch;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>A streamed text run reports a refusal as a stop chunk, not an exception. The CLI must still fail the run (exit 1 through
/// <c>CliErrors</c>, 130 for a cancellation) instead of printing <c>stopped_on error</c> and exiting 0.</summary>
public sealed class TextStreamFailureTests
{
    [Fact]
    public void AnErrorStop_ThrowsWithTheEngineMessage()
    {
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() =>
            GenerationDispatch.ThrowIfFailed(StopReason.Error, "Qwen4 reasoning effort 60 is refused by name"));
        Assert.Equal("Qwen4 reasoning effort 60 is refused by name", ex.Message);
    }

    [Fact]
    public void ACancelledStop_ThrowsCancellation() =>
        Assert.Throws<OperationCanceledException>(() => GenerationDispatch.ThrowIfFailed(StopReason.Cancelled, null));

    [Theory]
    [InlineData(StopReason.Stop)]
    [InlineData(StopReason.Length)]
    [InlineData(StopReason.ToolCall)]
    public void ACompletedStop_DoesNotThrow(StopReason stop) => GenerationDispatch.ThrowIfFailed(stop, null);
}
