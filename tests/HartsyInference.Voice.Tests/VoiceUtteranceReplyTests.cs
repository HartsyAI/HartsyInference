using HartsyInference.Engine.Requests;
using HartsyInference.Engine.ToolCalling;
using HartsyInference.Voice.Tests.Fakes;
using Xunit;

namespace HartsyInference.Voice.Tests;

public sealed class VoiceUtteranceReplyTests
{
    private static void Feed(VoiceHarness harness, string words)
    {
        harness.Speech.Transcripts.Enqueue(words);
        harness.PushSpeech(0.8);
        harness.PushSilence(1.2);
    }

    [Fact]
    public async Task OnlyTheCurrentSpokenTurnReachesTheResponderAndLocalToolsStayIdle()
    {
        int runs = 0;
        ToolRegistry tools = new ToolRegistry().Add("lookup", "Find an item", "{}", (_, _) =>
        {
            runs++;
            return Task.FromResult("local result");
        });
        List<(int Id, float[] Audio, IReadOnlyList<TextMessage> History)> turns = [];
        async IAsyncEnumerable<TextChunk> Respond(int id, ReadOnlyMemory<float> samples, IReadOnlyList<TextMessage> history,
            [EnumeratorCancellation] CancellationToken cancel)
        {
            cancel.ThrowIfCancellationRequested();
            turns.Add((id, samples.ToArray(), history));
            await Task.Yield();
            yield return ScriptedTextService.Text("Looking. ");
            yield return ScriptedTextService.Call("abc", "lookup");
            yield return ScriptedTextService.ToolResult("abc", "lookup", "private result");
            yield return ScriptedTextService.Text("Found blue.");
        }

        ScriptedTextService text = new ScriptedTextService().Reply("Ready.");
        await using VoiceHarness harness = await VoiceHarness.StartAsync(text: text, tools: tools, utteranceReply: Respond);
        await harness.Session.SubmitUserTextAsync("start");
        Feed(harness, "which color");
        VoiceAgentEvent heard = await harness.WaitForAsync(e => e.Kind == VoiceAgentEventKind.UserTranscript && e.Text == "which color");
        await harness.TurnCompletedAsync(heard.TurnId);
        Assert.Single(turns);
        Assert.Equal(heard.TurnId, turns[0].Id);
        Assert.Equal(Assert.Single(harness.Speech.TranscribedSamples), turns[0].Audio.Length);
        Assert.Contains(VoiceHarness.SpeechLevel, turns[0].Audio);
        Assert.Equal(["start", "Ready."], turns[0].History.Select(m => m.Content));
        Assert.Single(harness.Events, e => e.Kind == VoiceAgentEventKind.ToolCall);
        Assert.Single(harness.Events, e => e.Kind == VoiceAgentEventKind.ToolResult);
        Assert.Contains(harness.Session.Transcript, t => t.Text == "Looking. Found blue.");
        Feed(harness, "again");
        VoiceAgentEvent next = await harness.WaitForAsync(e => e.Kind == VoiceAgentEventKind.UserTranscript && e.Text == "again");
        await harness.TurnCompletedAsync(next.TurnId);
        Assert.Equal(2, turns.Count);
        Assert.Equal(["start", "Ready.", "which color", "Looking.", "Found blue."], turns[1].History.Select(m => m.Content.Trim()));
        Assert.All(turns[1].History, m => Assert.Null(m.ToolCalls));
        Assert.Equal(0, runs);
        Assert.Single(text.Requests);
    }

    [Theory]
    [InlineData(false, "...")]
    [InlineData(true, "what time is it")]
    public async Task DiscardedAndTranscriptOnlyTurnsKeepTheirAudioLocal(bool transcribeOnly, string words)
    {
        int called = 0;
        await using VoiceHarness harness = await VoiceHarness.StartAsync(VoiceHarness.DefaultOptions() with { TranscribeOnly = transcribeOnly },
            utteranceReply: (_, _, _, _) =>
            {
                called++;
                throw new InvalidOperationException();
            });
        Feed(harness, words);
        await harness.WaitForAsync(e => e.Kind == VoiceAgentEventKind.TurnCompleted);
        Assert.Equal(0, called);
        Assert.Empty(harness.Text.Requests);
        Assert.Empty(harness.Speech.Synthesized);
    }

    [Fact]
    public async Task AResponderFailureDoesNotRetryThroughTheTextServiceOrBreakKeypadTurns()
    {
        int called = 0;
        ScriptedTextService text = new ScriptedTextService().Reply("Key received.");
        await using VoiceHarness harness = await VoiceHarness.StartAsync(text: text, utteranceReply: (_, _, _, _) =>
        {
            called++;
            throw new InvalidOperationException("responder offline");
        });
        Feed(harness, "hello");
        VoiceAgentEvent failure = await harness.WaitForAsync(e => e.Kind == VoiceAgentEventKind.Error);
        await harness.TurnCompletedAsync(failure.TurnId);
        Assert.Empty(text.Requests);
        await harness.Session.SpeakAsync("Go ahead.");
        harness.Session.PushDtmf('4');
        await harness.WaitForAsync(e => e.Kind == VoiceAgentEventKind.AssistantTranscript && e.Text == "Key received.");
        Assert.Single(text.Requests);
        Assert.Equal(1, called);
    }

    [Fact]
    public async Task EndingTheSessionCancelsTheResponderAndDropsLateText()
    {
        TaskCompletionSource started = new(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource stopped = new(TaskCreationOptions.RunContinuationsAsynchronously);
        async IAsyncEnumerable<TextChunk> Respond(int id, ReadOnlyMemory<float> samples, IReadOnlyList<TextMessage> history,
            [EnumeratorCancellation] CancellationToken cancel)
        {
            started.TrySetResult();
            using CancellationTokenRegistration registration = cancel.Register(() => stopped.TrySetResult());
            await stopped.Task.WaitAsync(TimeSpan.FromSeconds(10));
            yield return ScriptedTextService.Text("Too late.");
        }

        await using VoiceHarness harness = await VoiceHarness.StartAsync(utteranceReply: Respond);
        Feed(harness, "hello");
        await started.Task.WaitAsync(TimeSpan.FromSeconds(10));
        await harness.Session.EndAsync().WaitAsync(TimeSpan.FromSeconds(10));
        Assert.True(stopped.Task.IsCompletedSuccessfully);
        Assert.Empty(harness.Speech.Synthesized);
        Assert.DoesNotContain(harness.Session.Transcript, t => t.Role == TextRole.Assistant);
    }

    [Fact]
    public async Task TypedBargeInCancelsAnAudibleResponderBeforeAnsweringTheNextTurn()
    {
        TaskCompletionSource stopped = new(TaskCreationOptions.RunContinuationsAsynchronously);
        async IAsyncEnumerable<TextChunk> Respond(int id, ReadOnlyMemory<float> samples, IReadOnlyList<TextMessage> history,
            [EnumeratorCancellation] CancellationToken cancel)
        {
            using CancellationTokenRegistration registration = cancel.Register(() => stopped.TrySetResult());
            yield return ScriptedTextService.Text("Here is a long first answer. There is another sentence. ");
            await stopped.Task.WaitAsync(TimeSpan.FromSeconds(10));
            yield return ScriptedTextService.Text("Too late.");
        }

        ScriptedTextService text = new ScriptedTextService().Reply("New answer.");
        await using VoiceHarness harness = await VoiceHarness.StartAsync(text: text, utteranceReply: Respond);
        harness.Reader.Paused = true;
        Feed(harness, "hello");
        await harness.WaitForAsync(e => e.Kind == VoiceAgentEventKind.StateChanged && e.State == VoiceAgentState.Speaking);
        Task next = harness.Session.SubmitUserTextAsync("change subject");
        VoiceAgentEvent bargeIn = await harness.WaitForAsync(e => e.Kind == VoiceAgentEventKind.BargeIn);
        harness.Reader.Paused = false;
        await next.WaitAsync(TimeSpan.FromSeconds(20));
        Assert.True(stopped.Task.IsCompletedSuccessfully);
        Assert.True((await harness.TurnCompletedAsync(bargeIn.TurnId)).Metrics!.Value.Interrupted);
        Assert.DoesNotContain(harness.Session.Transcript, t => t.Text.Contains("Too late.", StringComparison.Ordinal));
        Assert.Contains(harness.Session.Transcript, t => t.Text == "New answer.");
        Assert.Single(text.Requests);
    }
}
