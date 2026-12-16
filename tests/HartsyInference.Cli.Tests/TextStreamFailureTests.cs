using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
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
    public void AnUnusableReplyKeepsItsTypeAndTheReplyAsWritten()
    {
        UnusableReplyException fault = new("no svg in the reply", "<svg><path d=\"M0", StopReason.Length, 30_000);

        UnusableReplyException thrown = Assert.Throws<UnusableReplyException>(() => GenerationDispatch.ThrowIfFailed(StopReason.Error, fault.Message, fault));

        Assert.Same(fault, thrown);
        Assert.Equal("<svg><path d=\"M0", thrown.RawText);
    }

    [Fact]
    public void ARawReplyIsSavedBesideTheOutputWithARawTxtName()
    {
        string dir = Directory.CreateTempSubdirectory("hartsy-raw-").FullName;
        try
        {
            GeneratedArtifact reply = new() { Kind = ArtifactKind.Text, Text = "<svg><path d=\"M0", Extension = "raw.txt", SlugHint = "unusable-reply" };

            string? saved = ArtifactWriter.Write(reply, dir, "unusable-reply", force: true);

            Assert.EndsWith(".raw.txt", saved, StringComparison.Ordinal);
            Assert.Equal("<svg><path d=\"M0", File.ReadAllText(saved!));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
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
