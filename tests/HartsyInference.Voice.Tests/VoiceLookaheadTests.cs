using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Voice.Audio;
using HartsyInference.Voice.Turns.Fish;
using Xunit;

namespace HartsyInference.Voice.Tests;

public sealed class VoiceLookaheadTests
{
    [Fact]
    public void OverlapIsBorrowedWithoutConsumingTheNextWindow()
    {
        Probe probe = new();
        using ManualResetEventSlim ready = new();
        using VoiceInterruptionWorker worker = new(probe, ready);
        worker.Start();
        Feed(worker, 0, 16);
        Assert.False(ready.IsSet);
        Feed(worker, 16, 1);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        Assert.True(probe.Seen.Reset);
        Assert.Equal(0, probe.Seen.FirstSample);
        Assert.Equal(5120, probe.Seen.Samples.Length);
        Assert.Equal(240, probe.Seen.Lookahead.Length);
        Assert.Equal(5359f, probe.Seen.Lookahead.Span[^1]);
        float[] lookahead = probe.Seen.Lookahead.ToArray();
        Assert.True(worker.TryTake(1, 10));
        ready.Reset();
        Feed(worker, 17, 16);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        Assert.False(probe.Seen.Reset);
        Assert.Equal(5120, probe.Seen.FirstSample);
        Assert.True(probe.Seen.Samples.Span[..240].SequenceEqual(lookahead));
        Assert.Equal(10239f, probe.Seen.Samples.Span[^1]);
        Assert.Equal(10240f, probe.Seen.Lookahead.Span[0]);
        Assert.True(worker.TryTake(1, 10));
    }

    [Fact]
    public void LookaheadCannotIntroduceANewSpeechSegmentOrCrossAReplyChange()
    {
        Probe probe = new();
        using ManualResetEventSlim ready = new();
        using VoiceInterruptionWorker worker = new(probe, ready);
        worker.Start();
        Feed(worker, 0, 16);
        Feed(worker, 16, 1, start: 5120);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        Assert.False(worker.TryTake(1, 5120));
        ready.Reset();
        Feed(worker, 17, 15);
        Feed(worker, 32, 16, turn: 2);
        Assert.False(ready.IsSet);
        Feed(worker, 48, 1, turn: 2);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        Assert.True(probe.Seen.Reset);
        Assert.Equal(32 * 320, probe.Seen.FirstSample);
        Assert.Equal(2, probe.Seen.SpeakingTurn);
        Assert.True(worker.TryTake(2, 10));
    }

    [Fact]
    public void AGapDropsPreviouslyBorrowedSamples()
    {
        Probe probe = new();
        using ManualResetEventSlim ready = new();
        using VoiceInterruptionWorker worker = new(probe, ready);
        worker.Start();
        Feed(worker, 0, 17);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        worker.Reset(320);
        Assert.False(worker.TryTake(1, 10));
        ready.Reset();
        Feed(worker, 18, 17);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        Assert.True(probe.Seen.Reset);
        Assert.Equal(18 * 320, probe.Seen.FirstSample);
        Assert.Equal(18 * 320f, probe.Seen.Samples.Span[0]);
    }

    [Fact]
    public void ASkippedWindowPreservesTheNextFrameAndResetsTheScorer()
    {
        Probe probe = new();
        using ManualResetEventSlim ready = new();
        using VoiceInterruptionWorker worker = new(probe, ready);
        worker.Start();
        Feed(worker, 0, 17);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        Feed(worker, 17, 16);
        Assert.False(worker.TryTake(1, 10));
        ready.Reset();
        Feed(worker, 33, 16);
        Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
        Assert.True(probe.Seen.Reset);
        Assert.Equal(32 * 320, probe.Seen.FirstSample);
        Assert.Equal(32 * 320f, probe.Seen.Samples.Span[0]);
        Assert.Equal(48 * 320f, probe.Seen.Lookahead.Span[0]);
    }

    [Fact]
    public void RefusesUnrelatedCheckpointBeforeReadingWeights()
    {
        using CpuBackend cpu = new();
        Assert.Throws<InvalidDataException>(() => FishAtdScorer.FromHuggingFace(cpu, "{}", new Dictionary<string, Core.Tensors.Tensor>()));
    }

    private static void Feed(VoiceInterruptionWorker worker, int first, int frames, int turn = 1, long start = 10)
    {
        float[] samples = new float[320];
        for (int i = first; i < first + frames; i++)
        {
            for (int j = 0; j < samples.Length; j++) samples[j] = i * 320 + j;
            worker.Push(samples, turn, start);
        }
    }

    private sealed class Probe : IVoiceInterruptionPolicy
    {
        public int LookaheadSamples => 240;
        public VoiceInterruptionWindow Seen { get; private set; }

        public bool ShouldInterrupt(VoiceInterruptionWindow window, CancellationToken cancellationToken)
        {
            Seen = window with { Samples = window.Samples.ToArray(), Lookahead = window.Lookahead.ToArray() };
            return true;
        }
    }
}
