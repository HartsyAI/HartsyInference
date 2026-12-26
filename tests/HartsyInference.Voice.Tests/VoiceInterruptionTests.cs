using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Voice.Audio;
using HartsyInference.Voice.Tests.Fakes;
using HartsyInference.Voice.Turns;
using Xunit;

namespace HartsyInference.Voice.Tests;

public sealed class VoiceInterruptionTests
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(10);

    [Fact]
    public void ClassifiesExactlySixteenRawFramesOnAnotherThread()
    {
        int producer = Environment.CurrentManagedThreadId;
        int classifier = 0;
        VoiceInterruptionWindow seen = default;
        using ManualResetEventSlim ready = new();
        using VoiceInterruptionWorker worker = new(new Policy((window, _) =>
        {
            classifier = Environment.CurrentManagedThreadId;
            seen = window with { Samples = window.Samples.ToArray() };
            return true;
        }), ready);
        worker.Start();
        float[] frame = new float[320];
        for (int i = 0; i < 15; i++)
        {
            Array.Fill(frame, i / 16f);
            worker.Push(frame, 6, 11);
        }
        Assert.False(ready.IsSet);
        Array.Fill(frame, 15 / 16f);
        worker.Push(frame, 6, 11);
        Array.Clear(frame);
        Assert.True(ready.Wait(Timeout));
        Assert.NotEqual(producer, classifier);
        Assert.NotEqual(Guid.Empty, seen.SessionId);
        Assert.True(seen.Reset);
        Assert.Equal(6, seen.SpeakingTurn);
        Assert.Equal(0, seen.FirstSample);
        Assert.Equal(5120, seen.Samples.Length);
        for (int i = 0; i < seen.Samples.Length; i++)
        {
            Assert.Equal((i / 320) / 16f, seen.Samples.Span[i]);
        }
        Assert.True(worker.TryTake(6, 11));
        Assert.False(worker.TryTake(6, 11));
    }

    [Fact]
    public void StaleDecisionsCannotInterruptALaterReplyOrUtterance()
    {
        using ManualResetEventSlim ready = new();
        using VoiceInterruptionWorker worker = new(new Policy((_, _) => true), ready);
        worker.Start();
        PushFrames(worker, 16, 8);
        Assert.True(ready.Wait(Timeout));
        Assert.False(worker.TryTake(9, 0));
        ready.Reset();
        PushFrames(worker, 16, 9);
        Assert.True(ready.Wait(Timeout));
        Assert.False(worker.TryTake(9, 9000));
        ready.Reset();
        PushFrames(worker, 16, 9);
        Assert.True(ready.Wait(Timeout));
        worker.Reset(1024);
        Assert.False(worker.TryTake(9, 0));
    }

    [Fact]
    public void BusyClassifierDropsWholeWindowsAndResetsBeforeResuming()
    {
        using ManualResetEventSlim ready = new();
        using ManualResetEventSlim entered = new();
        using ManualResetEventSlim unblock = new();
        List<VoiceInterruptionWindow> seen = [];
        using VoiceInterruptionWorker worker = new(new Policy((window, token) =>
        {
            seen.Add(window);
            entered.Set();
            unblock.Wait(token);
            return true;
        }), ready);
        worker.Start();
        PushFrames(worker, 16, 7);
        Assert.True(entered.Wait(Timeout));
        PushFrames(worker, 32, 7);
        unblock.Set();
        Assert.True(ready.Wait(Timeout));
        Assert.False(worker.TryTake(7, 0));
        ready.Reset();
        PushFrames(worker, 16, 7);
        Assert.True(ready.Wait(Timeout));
        Assert.Equal(2, seen.Count);
        Assert.Equal(3 * 5120, seen[1].FirstSample);
        Assert.True(seen[1].Reset);
        Assert.True(worker.TryTake(7, 0));
    }

    [Fact]
    public void ReplyChangesAndGapsNeverSpliceTwoPartialWindows()
    {
        using ManualResetEventSlim ready = new();
        List<VoiceInterruptionWindow> seen = [];
        using VoiceInterruptionWorker worker = new(new Policy((window, _) =>
        {
            seen.Add(window);
            return true;
        }), ready);
        worker.Start();
        PushFrames(worker, 8, 0);
        PushFrames(worker, 8, 1);
        worker.Reset(80);
        PushFrames(worker, 16, 1);
        Assert.True(ready.Wait(Timeout));
        Assert.True(worker.TryTake(1, 0));
        ready.Reset();
        PushFrames(worker, 16, 1);
        Assert.True(ready.Wait(Timeout));
        Assert.Equal(2, seen.Count);
        Assert.Equal(5200, seen[0].FirstSample);
        Assert.Equal(10320, seen[1].FirstSample);
        Assert.Equal(seen[0].SessionId, seen[1].SessionId);
        Assert.True(seen[0].Reset);
        Assert.False(seen[1].Reset);
    }

    [Fact]
    public void HangupCancelsInFlightClassification()
    {
        using ManualResetEventSlim ready = new();
        using ManualResetEventSlim entered = new();
        bool cancelled = false;
        using VoiceInterruptionWorker worker = new(new Policy((_, token) =>
        {
            entered.Set();
            cancelled = token.WaitHandle.WaitOne(Timeout);
            token.ThrowIfCancellationRequested();
            return true;
        }), ready);
        worker.Start();
        PushFrames(worker, 16, 2);
        Assert.True(entered.Wait(Timeout));
        worker.Dispose();
        Assert.True(cancelled);
        Assert.False(ready.IsSet);
    }

    [Theory]
    [InlineData(null, true)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public async Task OverlapIsTranscribedOnlyWhenItInterrupts(bool? decision, bool expected)
    {
        using CpuBackend cpu = new();
        VoiceTurnSignals signals = new();
        Sink sink = new();
        VoiceAgentOptions options = VoiceHarness.DefaultOptions() with { BargeInHoldoffMs = 0 };
        VoiceAudioFrontend frontend = new(cpu, new LevelVadModel(), null, signals, options);
        Policy? policy = decision.HasValue ? new Policy((_, _) => decision.Value) : null;
        using VoiceAudioWorker worker = new(frontend, signals, sink, 32768, 32768, policy);
        worker.Start();
        await worker.Ready.WaitAsync(Timeout);
        signals.BeginSpeaking(5);
        float[] overlap = new float[5120];
        Array.Fill(overlap, 0.9f);
        worker.Push(overlap);
        if (expected)
        {
            Assert.Equal(5, await sink.Barged.Task.WaitAsync(Timeout));
        }
        worker.Push(new float[16000]);
        Assert.Equal(expected, await sink.Answered.Task.WaitAsync(Timeout));
        Assert.Equal(expected ? 1 : 0, signals.FlushEpoch);
    }

    [Theory]
    [InlineData(8192, 5120, 3072)]
    [InlineData(8512, 8192, 8640)]
    public async Task InputLossStartsAFreshWindowAtTheActualSampleOffset(int inputLength, int backlog, int expected)
    {
        using CpuBackend cpu = new();
        VoiceTurnSignals signals = new();
        TaskCompletionSource<VoiceInterruptionWindow> first = new(TaskCreationOptions.RunContinuationsAsynchronously);
        Policy policy = new((window, _) =>
        {
            first.TrySetResult(window);
            return false;
        });
        VoiceAudioFrontend frontend = new(cpu, new LevelVadModel(), null, signals, VoiceHarness.DefaultOptions());
        using VoiceAudioWorker worker = new(frontend, signals, new Sink(), 8192, backlog, policy);
        worker.Push(new float[inputLength]);
        worker.Start();
        await worker.Ready.WaitAsync(Timeout);
        if (inputLength > 8192)
        {
            Assert.True(SpinWait.SpinUntil(() => worker.ProcessedFrames >= 25, Timeout));
            worker.Push(new float[128 + 5120]);
        }
        VoiceInterruptionWindow window = await first.Task.WaitAsync(Timeout);
        Assert.Equal(expected, window.FirstSample);
        Assert.True(window.Reset);
        Assert.Equal(0, window.SpeakingTurn);
    }

    [Fact]
    public async Task ClassifierFailureResumesTheExistingSpeechDetector()
    {
        using CpuBackend cpu = new();
        VoiceTurnSignals signals = new();
        Sink sink = new();
        VoiceAgentOptions options = VoiceHarness.DefaultOptions() with { BargeInHoldoffMs = 0 };
        VoiceAudioFrontend frontend = new(cpu, new LevelVadModel(), null, signals, options);
        Policy broken = new((_, _) => throw new InvalidOperationException("Classifier unavailable"));
        using VoiceAudioWorker worker = new(frontend, signals, sink, 32768, 32768, broken);
        worker.Start();
        await worker.Ready.WaitAsync(Timeout);
        worker.Push(new float[5120]);
        Assert.True(SpinWait.SpinUntil(() => !frontend.UseInterruptionPolicy, Timeout));
        signals.BeginSpeaking(5);
        float[] overlap = new float[5120];
        Array.Fill(overlap, 0.9f);
        worker.Push(overlap);
        Assert.Equal(5, await sink.Barged.Task.WaitAsync(Timeout));
        Assert.Equal(1, signals.FlushEpoch);
    }

    [Theory]
    [InlineData(true, true, true)]
    [InlineData(false, true, false)]
    [InlineData(true, false, false)]
    public async Task LateClassifierCanReturnInterruptionToTheSpeechDetector(bool fallback, bool enabled, bool expected)
    {
        using CpuBackend cpu = new();
        VoiceTurnSignals signals = new();
        Sink sink = new();
        VoiceAgentOptions options = VoiceHarness.DefaultOptions() with { BargeInEnabled = enabled, BargeInHoldoffMs = 0 };
        VoiceAudioFrontend frontend = new(cpu, new LevelVadModel(), null, signals, options);
        using ManualResetEventSlim entered = new();
        Policy slow = new((_, token) =>
        {
            entered.Set();
            token.WaitHandle.WaitOne();
            token.ThrowIfCancellationRequested();
            return true;
        }) { FallbackOnTimeout = fallback, LookaheadSamples = 240 };
        using VoiceAudioWorker worker = new(frontend, signals, sink, 32768, 32768, slow);
        worker.Start();
        await worker.Ready.WaitAsync(Timeout);
        signals.BeginSpeaking(5);
        float[] speech = new float[48 * 320];
        Array.Fill(speech, 0.9f);
        worker.Push(speech.AsSpan(0, 17 * 320));
        Assert.True(entered.Wait(Timeout));
        Assert.False(sink.Barged.Task.IsCompleted);
        worker.Push(speech.AsSpan(17 * 320));
        Assert.True(SpinWait.SpinUntil(() => worker.ProcessedFrames == 48, Timeout));
        Assert.Equal(expected, sink.Barged.Task.IsCompletedSuccessfully);
        Assert.Equal(expected ? 1 : 0, signals.FlushEpoch);
    }

    [Fact]
    public void TimelyDecisionRestoresTheClassifierAfterExpiry()
    {
        using ManualResetEventSlim ready = new();
        Policy policy = new((_, _) => false) { FallbackOnTimeout = true, LookaheadSamples = 240 };
        using VoiceInterruptionWorker worker = new(policy, ready);
        worker.Start();
        PushFrames(worker, 17, 7);
        Assert.True(ready.Wait(Timeout));
        PushFrames(worker, 14, 7);
        Assert.False(worker.UseSpeechDetector);
        PushFrames(worker, 1, 7);
        Assert.False(worker.TryTake(7, 0));
        Assert.True(worker.UseSpeechDetector);
        ready.Reset();
        PushFrames(worker, 1, 7);
        Assert.True(ready.Wait(Timeout));
        Assert.False(worker.TryTake(7, 0));
        Assert.False(worker.UseSpeechDetector);
    }

    private static void PushFrames(VoiceInterruptionWorker worker, int count, int turn)
    {
        float[] frame = new float[320];
        for (int i = 0; i < count; i++)
        {
            worker.Push(frame, turn, 0);
        }
    }

    private sealed class Policy(Func<VoiceInterruptionWindow, CancellationToken, bool> classify) : IVoiceInterruptionPolicy
    {
        public bool FallbackOnTimeout { get; init; }
        public int LookaheadSamples { get; init; }

        public bool ShouldInterrupt(VoiceInterruptionWindow window, CancellationToken cancellationToken) =>
            classify(window, cancellationToken);
    }

    private sealed class Sink : IVoiceAudioSink
    {
        public TaskCompletionSource<int> Barged { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public TaskCompletionSource<bool> Answered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public void OnUtterance(VoiceTurnInput utterance) => Answered.TrySetResult(true);

        public void OnUtteranceDiscarded(int samples) => Answered.TrySetResult(false);

        public void OnBargeIn(int turnId, long detectNs) => Barged.TrySetResult(turnId);

        public void OnAudioFault(Exception error)
        {
            Barged.TrySetException(error);
            Answered.TrySetException(error);
        }
    }
}
