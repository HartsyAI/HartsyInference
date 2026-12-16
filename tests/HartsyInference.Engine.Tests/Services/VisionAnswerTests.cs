using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Multimodal;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>How a vision answer's stop reason and reasoning are read. The split only applies when the prompt opened a reasoning block.</summary>
public sealed class VisionAnswerTests
{
    [Fact]
    public void AStopTokenIsANaturalStopAndASpentBudgetIsALengthStop()
    {
        Assert.Equal(StopReason.Stop, TextService.VisionStopReason(stoppedOnToken: true));
        Assert.Equal(StopReason.Length, TextService.VisionStopReason(stoppedOnToken: false));
    }

    [Fact]
    public void WithoutAnOpenReasoningBlockTheWholeAnswerIsContent()
    {
        (string reasoning, string content) = TextService.SplitVisionReasoning("<think>\nplan\n</think>\n\nAnswer.", reasoningOpen: false, stoppedOnToken: true);
        Assert.Equal("", reasoning);
        Assert.Equal("<think>\nplan\n</think>\n\nAnswer.", content);
    }

    [Fact]
    public void ANonReasoningModelThatSpendsItsBudgetKeepsItsAnswerAsContent()
    {
        // The regression: the generic and Mllama paths never open a reasoning block, so a cut-off answer must not be sent as reasoning.
        (string reasoning, string content) = TextService.SplitVisionReasoning("A blue bus on a stre", reasoningOpen: false, stoppedOnToken: false);
        Assert.Equal("", reasoning);
        Assert.Equal("A blue bus on a stre", content);
    }

    [Fact]
    public void AnOpenReasoningBlockIsSplitAtItsClosingMarker()
    {
        (string reasoning, string content) = TextService.SplitVisionReasoning("The bus is blue.\n</think>\n\nA blue bus on a street.", reasoningOpen: true, stoppedOnToken: true);
        Assert.Equal("The bus is blue.", reasoning);
        Assert.Equal("A blue bus on a street.", content);
    }

    [Fact]
    public void AnOpenBlockWithNoMarkerAndANaturalStopIsAllContent()
    {
        (string reasoning, string content) = TextService.SplitVisionReasoning("A blue bus.", reasoningOpen: true, stoppedOnToken: true);
        Assert.Equal("", reasoning);
        Assert.Equal("A blue bus.", content);
    }

    [Fact]
    public void AnOpenBlockThatRunsOutBeforeItsMarkerIsAllReasoning()
    {
        (string reasoning, string content) = TextService.SplitVisionReasoning("Let me describe the bus", reasoningOpen: true, stoppedOnToken: false);
        Assert.Equal("Let me describe the bus", reasoning);
        Assert.Equal("", content);
    }

    private static (TextService.GenOutcome Outcome, List<TextChunk> Chunks) Outcome(string raw, bool open, bool stopped, bool stream)
    {
        List<TextChunk> chunks = [];
        TextService.GenOutcome outcome = TextService.VisionOutcome(
            new VisionGeneration(raw, stopped) { PromptTokens = 610, Tokens = 125 }, open, stream ? chunks.Add : null);
        return (outcome, chunks);
    }

    /// <summary>The non-streamed result carries the reasoning (the API's <c>reasoning_content</c>), the content has none of it, and a streamed
    /// reply gives the same two texts as a reasoning chunk, then a content chunk.</summary>
    [Fact]
    public void AReasonedImageReply_ReturnsItsReasoningSeparately_StreamedAndNot()
    {
        const string Raw = "The picture shows an astronaut.\n</think>\n\nAn astronaut on a horse.";
        (TextService.GenOutcome plain, _) = Outcome(Raw, open: true, stopped: true, stream: false);
        (TextService.GenOutcome streamed, List<TextChunk> chunks) = Outcome(Raw, open: true, stopped: true, stream: true);

        Assert.Equal("The picture shows an astronaut.", plain.Reasoning);
        Assert.Equal("An astronaut on a horse.", plain.Text);
        Assert.Equal((610, 125), (plain.PromptTokens, plain.CompletionTokens));
        Assert.Equal(plain, streamed);
        Assert.Equal([TextChunkKind.Reasoning, TextChunkKind.Chunk], chunks.Select(c => c.Kind));
        Assert.Equal((plain.Reasoning, plain.Text), (chunks[0].Text, chunks[1].Text));
    }

    /// <summary>The generator's prefill and decode times reach the usage, raw and parsed replies alike, so an image request reports its
    /// rates.</summary>
    [Fact]
    public void AnImageReply_CarriesItsPrefillAndDecodeTimes_IntoTheUsage()
    {
        VisionGeneration timed = new VisionGeneration("An astronaut.", StoppedOnToken: true)
        {
            PromptTokens = 610, Tokens = 125, PrefillMilliseconds = 200, DecodeMilliseconds = 1240,
        };
        TextService.GenOutcome raw = TextService.VisionOutcome(timed, reasoningOpen: false, sink: null);
        TextService.GenOutcome parsed = TextService.VisionOutcome(timed with { Reasoning = "A horse too." }, reasoningOpen: true, sink: null);

        foreach (TextService.GenOutcome outcome in new[] { raw, parsed })
        {
            Assert.Equal((200.0, 1240.0), (outcome.Usage.PrefillMilliseconds, outcome.Usage.DecodeMilliseconds));
            Assert.Equal(3050, outcome.Usage.PromptTokensPerSecond, precision: 6);
            Assert.Equal(100, outcome.Usage.DecodeTokensPerSecond, precision: 6);
        }
    }

    [Fact]
    public void AnImageReplyWithThinkingOff_HasNoReasoning()
    {
        (TextService.GenOutcome outcome, List<TextChunk> chunks) = Outcome("An astronaut.", open: false, stopped: true, stream: true);

        Assert.Equal("", outcome.Reasoning);
        Assert.Equal("An astronaut.", outcome.Text);
        Assert.Equal([TextChunkKind.Chunk], chunks.Select(c => c.Kind));
    }

    [Fact]
    public void AReasoningBlockThatNeverCloses_IsReasoningWhenTheBudgetRanOut_AndContentOnAStop()
    {
        (TextService.GenOutcome cut, List<TextChunk> chunks) = Outcome("Let me look at the picture", open: true, stopped: false, stream: true);
        Assert.Equal(("Let me look at the picture", "", StopReason.Length), (cut.Reasoning, cut.Text, cut.Stop));
        Assert.Equal(TextChunkKind.Reasoning, chunks[0].Kind);

        (TextService.GenOutcome stopped, _) = Outcome("An astronaut.", open: true, stopped: true, stream: false);
        Assert.Equal(("", "An astronaut."), (stopped.Reasoning, stopped.Text));
    }
}
