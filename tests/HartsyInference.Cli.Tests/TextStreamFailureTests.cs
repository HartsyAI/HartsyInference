using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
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

    /// <summary>A text run with companion files and no <c>-o</c> stays print-only: only a kept score (SavesWithoutOutputDir) is written to the default
    /// folder. Before this fix any companion forced a save, so a plain text run wrote a .txt next to the default output.</summary>
    [Fact]
    public void ATextRunWithCompanionsAndNoOutputFolderIsNotSaved()
    {
        GeneratedArtifact plain = new() { Kind = ArtifactKind.Text, Text = "hi", Extension = "txt", Companions = [("raw.txt", [1])] };
        GeneratedArtifact kept = new() { Kind = ArtifactKind.Text, Text = "hi", Extension = "txt", Companions = [("raw.txt", [1])], SavesWithoutOutputDir = true };

        Assert.False(ArtifactWriter.SaveTextResult(plain, outputDir: null));
        Assert.True(ArtifactWriter.SaveTextResult(plain, outputDir: "some-folder"));
        Assert.True(ArtifactWriter.SaveTextResult(kept, outputDir: null));
    }

    [Fact]
    public void ACancelledStop_ThrowsCancellation() =>
        Assert.Throws<OperationCanceledException>(() => GenerationDispatch.ThrowIfFailed(StopReason.Cancelled, null));

    [Theory]
    [InlineData(StopReason.Stop)]
    [InlineData(StopReason.Length)]
    [InlineData(StopReason.ToolCall)]
    public void ACompletedStop_DoesNotThrow(StopReason stop) => GenerationDispatch.ThrowIfFailed(stop, null);

    [Fact]
    public void AReplyCutInsideAToolCall_IsNamedAfterTheAnswer()
    {
        Dictionary<string, string> cut = [];
        Dictionary<string, string> whole = [];

        GenerationDispatch.AddUsageMeta(cut, new TextUsage(40, 1024) { ToolCallTruncated = true });
        GenerationDispatch.AddUsageMeta(whole, new TextUsage(40, 12));

        Assert.Equal("true", cut["tool_call_truncated"]);
        Assert.Equal("1024", cut["completion_tokens"]);
        Assert.False(whole.ContainsKey("tool_call_truncated"));
    }

    [Fact]
    public void ALimitTheCallerNeverSetIsLeftToAModelWithItsOwnAndIs256ForOthers()
    {
        ParamState untouched = new(Modality.Text);

        Assert.False(untouched.WasChosen("max-tokens"));
        Assert.Null(GenerationDispatch.RequestedLimit(untouched, 0, returnsSvg: true));
        Assert.Equal(256, GenerationDispatch.RequestedLimit(untouched, 0, returnsSvg: false));
    }

    [Fact]
    public void ALimitTheCallerSetWinsForEveryModelAndAForcedReplyFixesItsOwnLength()
    {
        ParamState chosen = new(Modality.Text);
        chosen.Put("max-tokens", "900");

        Assert.Equal(900, GenerationDispatch.RequestedLimit(chosen, 0, returnsSvg: true));
        Assert.Equal(900, GenerationDispatch.RequestedLimit(chosen, 0, returnsSvg: false));
        Assert.Equal(7, GenerationDispatch.RequestedLimit(chosen, 7, returnsSvg: true));

        ParamState reset = chosen;
        reset.Reset();
        Assert.False(reset.WasChosen("max-tokens"));
        Assert.True(chosen.TrySet("max-tokens", "64"));
        Assert.Equal(64, GenerationDispatch.RequestedLimit(chosen, 0, returnsSvg: true));
    }
}
