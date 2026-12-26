using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Audio.Tests.Parity;

public sealed class FishReplySpeechTests
{
    private const string First = "The **blue folder** is ready.";
    private const string Last = "You can open it now.";
    private static readonly SpeechRequest Request = new() { Text = "Do not read the request text.", Voice = "example", Seed = 42 };

    [Fact]
    public void StreamsNormalizedSentencesInOrderWithTheSelectedVoice()
    {
        using Lease lease = new();
        List<AudioChunk> audio = [];
        FishReplySpeech speech = new(lease, Request, audio.Add, default);
        speech.Push(First);
        Assert.Empty(audio);
        speech.Push(" " + Last);
        Assert.Single(audio);
        speech.Finish(new(First + " " + Last, [], 10, false, false, false, 0));
        Assert.Equal(["The blue folder is ready.", Last], lease.Text);
        Assert.Equal([0L, 3L], audio.Select(chunk => chunk.StartSampleOffset));
        Assert.All(audio, chunk =>
        {
            Assert.Equal(24000, chunk.SampleRate);
            Assert.Equal(1, chunk.Channels);
        });
    }

    [Theory]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    public void IncompleteTurnDiscardsPendingSpeech(bool limit, bool malformed, bool truncated)
    {
        using Lease lease = new();
        FishReplySpeech speech = new(lease, Request, _ => Assert.Fail("Unexpected audio."), default);
        speech.Push(Last);
        speech.Finish(new(Last, [], 10, limit, malformed, truncated, 0));
        Assert.Empty(lease.Text);
    }

    [Fact]
    public void CancellationDuringNonInterruptibleSynthesisDropsItsResult()
    {
        using CancellationTokenSource cancel = new();
        using Lease lease = new(cancel.Cancel);
        FishReplySpeech speech = new(lease, Request, _ => Assert.Fail("Stale audio."), cancel.Token);
        speech.Push(Last);
        Assert.Throws<OperationCanceledException>(() => speech.Finish(new(Last, [], 10, false, false, false, 0)));
        Assert.Single(lease.Text);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void SpokenTurnFlushesAfterStopAndResetsOnAudioSinkFailure()
    {
        using CpuBackend cpu = new();
        using FishThinkerSessionTests.Fixture fixture = new(cpu);
        // The reduced projection's second greedy token stands in for EOS.
        FishThinkerReplyService service = new(fixture.Session, new FishThinkerReplyTests.Tokens(110), FishThinkerReplyTests.Template);
        ReadOnlyMemory<float>[] input = [FishAudioFixture.TestSignal()];
        using Lease lease = new();
        Assert.Throws<IOException>(() => service.GenerateSpoken(input, new(), lease, Request, _ => throw new IOException()));
        Assert.Equal(0, fixture.Session.Position);
        List<AudioChunk> chunks = [];
        FishThinkerReply reply = service.GenerateSpoken(input, new(), lease, Request, chunks.Add);
        Assert.Equal("s", reply.Text);
        Assert.Single(chunks);
        Assert.Equal(["s", "s"], lease.Text);
        Assert.Equal(0, fixture.Session.Position);
    }

    private sealed class Lease(Action? duringSynthesis = null) : ISynthesizerLease
    {
        public int SampleRate => 24000;
        public List<string> Text { get; } = [];

        public float[] Synthesize(string text, SpeechRequest options)
        {
            Assert.Same(Request, options);
            Text.Add(text);
            duringSynthesis?.Invoke();
            return [0, 0.1f, 0];
        }

        public void Dispose() { }
    }
}
