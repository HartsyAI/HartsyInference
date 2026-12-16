using HartsyInference.Engine.Services;
using HartsyInference.LLM.OutputParsing;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Stop strings over synthetic reply streams: the answer is cut before the first match, only the tail that could still become a
/// stop string is held back,
/// and the streamed deltas joined are the result.</summary>
public sealed class StopSequenceGateTests
{
    private sealed record Run(List<ParsedEvent> Events, StopSequenceGate Gate, int Matches)
    {
        public string Streamed => string.Concat(Events.Where(e => e.Kind == ParsedEventKind.ContentDelta).Select(e => e.Text));
    }

    private static Run Feed(string[] stops, params string[] deltas)
    {
        List<ParsedEvent> events = [];
        int matches = 0;
        StopSequenceGate gate = new(stops, events.Add, () => matches++);
        foreach (string delta in deltas) gate.Handle(new ParsedEvent(ParsedEventKind.ContentDelta, delta));
        gate.Flush();
        return new Run(events, gate, matches);
    }

    private static void AssertStreamedEqualsWhole(string[] stops, string expected, string[] deltas)
    {
        Run streamed = Feed(stops, deltas);
        Run whole = Feed(stops, string.Concat(deltas));
        Assert.Equal(expected, streamed.Streamed);
        Assert.Equal(expected, streamed.Gate.Text);
        Assert.Equal(whole.Gate.Text, streamed.Gate.Text);
        Assert.Equal(whole.Gate.Matched, streamed.Gate.Matched);
    }

    [Fact]
    public void AMatchInsideOneTokenCutsTheAnswerBeforeIt()
    {
        Run run = Feed(["END"], "abc END def");
        Assert.Equal("abc ", run.Streamed);
        Assert.True(run.Gate.Matched);
        Assert.Equal(1, run.Matches);
    }

    [Fact]
    public void AMatchAcrossTokensIsFound_AndNoPartOfItIsEmitted()
    {
        Run run = Feed(["END"], "ab", "c", "EN", "D x");
        Assert.Equal("abc", run.Streamed);
        Assert.DoesNotContain(run.Events, e => e.Text!.Contains('E'));
        AssertStreamedEqualsWhole(["END"], "abc", ["ab", "c", "EN", "D x"]);
    }

    [Fact]
    public void AMatchAtTheVeryEndLeavesNothingHeld()
    {
        Run run = Feed(["STOP"], "hello ", "ST", "OP");
        Assert.Equal("hello ", run.Streamed);
        Assert.True(run.Gate.Matched);
    }

    [Theory]
    [InlineData("abcdef", "ab")]
    [InlineData("a|b|c|d|e|f", "ab")]
    public void OfTwoStopStringsTheOneThatStartsEarlierWins_EvenIfItIsListedSecondAndCompletesFirst(string text, string expected)
    {
        // "ef" is listed first and the text ends with it, but "cde" starts earlier and completes at the "e".
        string[] deltas = text.Split('|');
        Run run = Feed(["ef", "cde"], deltas.Length == 1 ? [text] : deltas);
        Assert.Equal(expected, run.Streamed);
        Assert.Equal(1, run.Matches);
    }

    [Fact]
    public void TwoStopStringsCompletingInOneDeltaTakeTheEarlierStart() =>
        Assert.Equal("", Feed(["yz", "xyz"], "xyz").Streamed);

    [Fact]
    public void APartialMatchThatFails_ReleasesTheHeldText_AndOnlyThatTailWasHeld()
    {
        Run run = Feed(["STOP"], "a ST", "OX b");
        Assert.Equal("a STOX b", run.Streamed);
        Assert.False(run.Gate.Matched);
        // "a " went out at once; "ST" waited for the next delta, then came out with it.
        Assert.Equal("a ", run.Events[0].Text);
        Assert.Equal("STOX b", run.Events[1].Text);
    }

    [Fact]
    public void ReplyThatEndsWhileHoldingFlushesTheHeldText()
    {
        Run run = Feed(["STOP"], "a ST");
        Assert.Equal("a ST", run.Streamed);
        Assert.Equal("a ST", run.Gate.Text);
        Assert.False(run.Gate.Matched);
    }

    [Fact]
    public void ReasoningAndToolCallEventsAreNeverSearched_AndHeldContentComesBeforeThem()
    {
        List<ParsedEvent> events = [];
        StopSequenceGate gate = new(["STOP"], events.Add);
        gate.Handle(new ParsedEvent(ParsedEventKind.ReasoningDelta, "thinking STOP here"));
        gate.Handle(new ParsedEvent(ParsedEventKind.ContentDelta, "answer ST"));
        gate.Handle(new ParsedEvent(ParsedEventKind.ToolCallBegin, "get_weather", 0));
        gate.Flush();

        Assert.False(gate.Matched);
        Assert.Equal([ParsedEventKind.ReasoningDelta, ParsedEventKind.ContentDelta, ParsedEventKind.ContentDelta,
            ParsedEventKind.ToolCallBegin], events.Select(e => e.Kind));
        Assert.Equal(["thinking STOP here", "answer ", "ST", "get_weather"], events.Select(e => e.Text));
        Assert.Equal("answer ST", gate.Text);
    }

    [Fact]
    public void AMatchEndsTheGate_LaterEventsAreDropped_AndTheStopCallbackRunsInTheDeltaThatMatched()
    {
        List<ParsedEvent> events = [];
        List<string> order = [];
        StopSequenceGate gate = new(["STOP"], e => { events.Add(e); order.Add("event"); }, () => order.Add("stop"));
        gate.Handle(new ParsedEvent(ParsedEventKind.ContentDelta, "one STOP two"));
        gate.Handle(new ParsedEvent(ParsedEventKind.ContentDelta, "three"));
        gate.Handle(new ParsedEvent(ParsedEventKind.ToolCallBegin, "late", 0));

        Assert.Equal(["event", "stop"], order);
        Assert.Equal("one ", gate.Text);
    }

    [Fact]
    public void AStopStringOverMultiByteCharactersIsFoundAcrossDeltas()
    {
        Run run = Feed(["é世"], "caf", "é", "世界");
        Assert.Equal("caf", run.Streamed);
        Assert.True(run.Gate.Matched);
    }

    [Fact]
    public void EmptyStopStringsAreIgnored_AndNoStopsPassEverythingThrough()
    {
        Assert.Equal("abc", Feed([""], "a", "bc").Streamed);
        Assert.False(Feed([], "abc").Gate.Matched);
    }

    [Fact]
    public void AMatchAtTheStartLeavesAnEmptyAnswer()
    {
        Run run = Feed(["Hi"], "Hi there");
        Assert.Equal("", run.Gate.Text);
        Assert.Empty(run.Events);
        Assert.True(run.Gate.Matched);
    }
}
