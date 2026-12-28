using System.Diagnostics;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Recipes.Video;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The live driver of a Duo conversation: pacing on the output clock, back-pressure, the stage histograms and the realised cadence, the
/// real-time flag, turns placed on the conversation clock, idle restarts, the end, failures, and memory released when it stops mid-run. A scripted
/// conversation drives the timing tests with a 60 ms chunk; the tiny release (synthetic DiT, fake decoders, a memory-tracking device) drives the
/// rest.</summary>
public sealed class DuoLiveSessionTests(ITestOutputHelper output) : IDisposable
{
    private const double Tick = 60;
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(60);
    private readonly DuoConversationHarness _harness = new();

    public void Dispose() => _harness.Dispose();

    /// <summary>On a virtual clock, so the check does not depend on how busy the machine is: a chunk is produced at no cost in virtual time and each
    /// wait for a slot moves the clock by exactly that wait. On the wall clock a starved worker made a chunk late enough to rebase the clock; here a
    /// 300 ms wall-clock stall in one production leaves every slot where it was.</summary>
    [Fact]
    public async Task Outputs_AreReleasedOnePerSlot()
    {
        FakeConversation fake = new() { StallAt = 2 };
        VirtualTime time = new();
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick, LeadChunks = 1, MaxAheadChunks = 2 }, time.Source);
        live.PushText("hi there");
        long started = time.NowNs();
        List<DuoLiveChunk> outputs = await Read(live, 6);

        Assert.Equal(Enumerable.Range(0, 6).Select(i => (long)i), outputs.Select(o => o.Sequence));
        Assert.Equal(Enumerable.Range(0, 6), outputs.Select(o => o.Chunk!.Index));
        for (int i = 1; i < outputs.Count; i++)
        {
            Assert.Equal(Tick, outputs[i].Pacing!.SlotMs - outputs[i - 1].Pacing!.SlotMs, 3);
        }
        // Five slots of 60 ms: not faster than the clock.
        double elapsed = (time.NowNs() - started) / 1e6;
        Assert.True(elapsed >= 5 * Tick, $"{elapsed} ms");
        Assert.All(outputs, o => Assert.False(o.Pacing!.Late));
    }

    /// <summary>With nobody reading, the loop stops after filling the queue: <c>MaxAheadChunks</c> queued and one more finished and waiting to go in.
    /// Each output read lets exactly one more pull run. Counted in chunks produced, not calls: a pull that finds no turn yet (the worker can poll
    /// once before the first turn arrives) produces nothing. The waits are signals; the settle after each one can only miss a loop that runs too
    /// far ahead (the fake produces instantly), never fail one that holds.</summary>
    [Fact]
    public async Task BackPressure_HoldsTheLoopAFixedNumberOfChunksAhead()
    {
        FakeConversation fake = new();
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick, MaxAheadChunks = 2 }, new VirtualTime().Source);
        live.PushText("hi there");
        await WaitFor(() => fake.NextChunk == 3 && live.Stats().Queued == 2);
        await Settle();
        Assert.Equal(3, fake.NextChunk);
        Assert.Equal(2, live.Stats().Queued);

        await using IAsyncEnumerator<DuoLiveChunk> reader = live.ReadPacedAsync().GetAsyncEnumerator();
        Assert.True(await Next(reader));
        await WaitFor(() => fake.NextChunk == 4);
        await Settle();
        Assert.Equal(4, fake.NextChunk);
        Assert.True(await Next(reader));
        await WaitFor(() => fake.NextChunk == 5);
        await Settle();
        Assert.Equal(5, fake.NextChunk);
    }

    [Fact]
    public async Task Stats_CarryEveryStageTheCadenceAndAnHonestRealTimeFlag()
    {
        FakeConversation fake = new() { ReportedMs = 1 };
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick, RealTimeWindowChunks = 4 });
        DuoLiveRealTime before = live.RealTime();
        Assert.False(before.Capable);
        Assert.Contains("not measured", before.Basis, StringComparison.Ordinal);

        live.PushText("hi there");
        await Read(live, 5);
        DuoLiveStats stats = live.Stats();
        Assert.Equal(["recognition", "intent", "denoise", "decode", "pull", "endToEnd", "send", "lateness"], stats.Stages.Keys);
        Assert.True(stats.Stages["endToEnd"].Count >= 5);
        Assert.Equal(stats.Stages["endToEnd"].Buckets.Sum(b => b.Count), stats.Stages["endToEnd"].Count);
        Assert.Equal(1000 / Tick, stats.RealTimeChunksPerSecond, 6);
        Assert.True(stats.ChunksPerSecond > 0 && stats.RealTimeFactor > 0);
        Assert.True(live.RealTime().Capable, live.RealTime().Basis);

        // A conversation whose chunks take longer than a chunk lasts is never called real time.
        FakeConversation slow = new() { ReportedMs = 500 };
        await using DuoLiveSession behind = Live(slow, new DuoLiveOptions { ChunkMilliseconds = Tick, RealTimeWindowChunks = 4 });
        behind.PushText("hi there");
        await Read(behind, 5);
        DuoLiveRealTime flag = behind.RealTime();
        Assert.False(flag.Capable);
        Assert.Equal(500, flag.WindowP90EndToEndMs);
        output.WriteLine($"fast: {live.RealTime().Basis}; slow: {flag.Basis}");
    }

    /// <summary>A turn starts at the conversation's next chunk, not by the wall clock; turns already pushed keep the order; a spoken turn found by
    /// the VAD is pushed as speech; without a recogniser the microphone is counted and dropped.</summary>
    [Fact]
    public async Task Turns_StartOnTheConversationClock()
    {
        FakeConversation fake = new(chunksPerTurn: 3);
        VirtualTime time = new();
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick }, time.Source);
        live.PushText("hi there");
        await Read(live, 3);
        // However long the clock ran, the spoken turn starts where the conversation stands: chunk 3.
        time.Advance(300);
        live.PushUserAudio([.. Silence(0.3), .. Tone(1.0), .. Silence(1.0)]);
        await WaitFor(() => fake.Pushed.Count == 2);
        Assert.Equal(0, fake.Pushed[0].StartSeconds);
        Assert.NotNull(fake.Pushed[1].Speech);
        Assert.Equal(3 * DuoChunkTimings.ChunkMilliseconds / 1000, fake.Pushed[1].StartSeconds, 9);
        Assert.InRange(fake.Pushed[1].Seconds!.Value, 1.0, 1.3);

        FakeConversation deaf = new(hears: false);
        await using DuoLiveSession typedOnly = Live(deaf, new DuoLiveOptions { ChunkMilliseconds = Tick });
        typedOnly.PushUserAudio(Tone(0.5));
        Assert.False(typedOnly.HearsSpeech);
        Assert.Equal(8000, typedOnly.Stats().MicSamplesIgnored);
        Assert.Throws<ArgumentException>(() => typedOnly.PushText(" "));
    }

    /// <summary>When the conversation waits for a turn the output pauses; the next turn's first chunk restarts the clock and is not late.</summary>
    [Fact]
    public async Task AWaitForATurn_RestartsTheClockWithoutALateChunk()
    {
        FakeConversation fake = new(chunksPerTurn: 2);
        VirtualTime time = new();
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick, LeadChunks = 0 }, time.Source);
        long waitsAtIdle = -1;
        // Taken when a pull finds the first turn done; the worker then reads the start of its wait and counts it. (It may also have waited
        // once before the first turn arrived, which is why this counts from here.)
        fake.OnIdle = () => { if (fake.NextChunk == 2) Interlocked.CompareExchange(ref waitsAtIdle, live.TurnWaits, -1); };
        await using IAsyncEnumerator<DuoLiveChunk> reader = live.ReadPacedAsync().GetAsyncEnumerator();
        live.PushText("hi there");
        Assert.True(await Next(reader));
        Assert.True(await Next(reader));
        // The worker has read the start of its wait for the next turn, so the advance falls inside the wait.
        await WaitFor(() => Interlocked.Read(ref waitsAtIdle) >= 0 && live.TurnWaits > Interlocked.Read(ref waitsAtIdle));
        time.Advance(500);
        live.PushText("and you");
        Assert.True(await Next(reader));
        DuoLivePacing pacing = reader.Current.Pacing!;
        Assert.True(pacing.AfterIdle);
        Assert.False(pacing.Late);
        DuoLiveStats stats = live.Stats();
        Assert.Equal((0, 0), (stats.Late, stats.Rebases));
        Assert.True(stats.IdleSeconds >= 0.4, $"{stats.IdleSeconds} s idle");
    }

    [Fact]
    public async Task End_PublishesTheLastBlockAndCompletes_AndAFullContextEndsToo()
    {
        FakeConversation fake = new(chunksPerTurn: 3);
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick });
        live.PushText("hi there");
        await using IAsyncEnumerator<DuoLiveChunk> reader = live.ReadPacedAsync().GetAsyncEnumerator();
        for (int i = 0; i < 3; i++)
        {
            Assert.True(await Next(reader));
        }
        live.RequestEnd();
        Assert.True(await Next(reader));
        Assert.True(reader.Current.IsEnd);
        Assert.Null(reader.Current.Chunk);
        Assert.False(await Next(reader));
        Assert.Equal(("client", 1), (live.Stats().EndReason, fake.Ends));

        FakeConversation full = new(chunksPerTurn: 2) { EndAfterTurn = "context_limit" };
        // The worker may pull once before PushText. An idle poll cannot exhaust a fresh context.
        Assert.Null(full.Next());
        Assert.Null(full.EndReason);
        await using DuoLiveSession ending = Live(full, new DuoLiveOptions { ChunkMilliseconds = Tick });
        ending.PushText("hi there");
        List<DuoLiveChunk> all = await Read(ending, 10);
        Assert.Equal(3, all.Count);
        Assert.True(all[^1].IsEnd);
        Assert.Equal("context_limit", ending.Stats().EndReason);
    }

    [Fact]
    public async Task AFailedPull_FaultsTheOutput()
    {
        FakeConversation fake = new() { FailAt = 2 };
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick });
        live.PushText("hi there");
        Exception error = await Assert.ThrowsAnyAsync<Exception>(() => Read(live, 10));
        Assert.Contains("injected pull failure", error.ToString(), StringComparison.Ordinal);
    }

    /// <summary>On the tiny release: a spoken turn heard by the scripted recogniser through the VAD, chunks whose media sit on one A/V clock
    /// (frames at 24 fps and samples at 32 kHz agree within one sample), then a stop mid-run: the loop ends, no further block runs, and disposing
    /// the conversation leaves nothing it placed on the tracked device.</summary>
    [Fact]
    public async Task TinyRelease_SpokenTurnClockAndStopReleaseMemory()
    {
        DuoTrackingDevice device = new(_harness.Cpu);
        DuoScriptedTranscriber asr = new([("hello", 0.10, 0.40), ("there", 0.60, 0.90)]);
        DuoRecipePipeline? kept = null;
        DuoTestConversation conversation = _harness.Open(chunk => chunk == 2 ? DuoConversationFakes.Say("hi") : DuoConversationFakes.Listen(), asr,
            device: device, keep: p => kept = p);
        List<DuoLiveChunk> outputs;
        int stoppedAt;
        await using (DuoLiveSession live = new(conversation.Session, new DuoLiveOptions { ChunkMilliseconds = Tick }))
        {
            live.Start();
            live.PushUserAudio([.. Silence(0.2), .. Tone(1.0), .. Silence(1.0)]);
            outputs = await Read(live, 3);
            Assert.Equal(1, live.Stats().Turns);
            await live.DisposeAsync();
            stoppedAt = conversation.Session.NextChunk;
            await Settle();
            Assert.Equal(stoppedAt, conversation.Session.NextChunk);
        }
        Assert.Contains("hello", outputs[0].Chunk!.UserText, StringComparison.Ordinal);
        Assert.Null(outputs[0].Clock);
        for (int k = 1; k < outputs.Count; k++)
        {
            DuoLiveClock c = outputs[k].Clock!;
            Assert.Equal(k - 1, c.Block);
            Assert.Equal((17L * (k - 1), 17, 24), (c.FrameStart, c.Frames, c.Fps));
            Assert.Equal(DuoRecipePipeline.FirstSample(k - 1), c.AudioStartSample);
            Assert.Equal(c.AudioSamples, outputs[k].Audio!.Channels[0].Length);
            Assert.True(Math.Abs((c.FrameStart / 24.0) - (c.AudioStartSample / 32000.0)) < 1 / 32000.0);
        }
        conversation.Dispose();
        Assert.True(asr.Disposed);
        Assert.Equal(0, device.ResidentBytes);
        kept!.Dispose();
    }

    /// <summary>A turn the conversation refuses is a notice for the client, not a silent drop.</summary>
    [Fact]
    public async Task ARefusedTurn_IsANotice()
    {
        FakeConversation fake = new() { RefuseTurns = true };
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick });
        live.PushText("hi there");
        string notice = await NextNotice(live);
        Assert.Contains("typed turn was refused: injected refusal", notice, StringComparison.Ordinal);
        Assert.Equal(1, live.Stats().RejectedTurns);
    }

    /// <summary>Typed turns flooded faster than the conversation can begin them: at most the pending cap waits, each push is followed by a pull
    /// (the conversation keeps producing), every drop is a notice, and past the drop limit the session ends with <c>input_flood</c>.</summary>
    [Fact]
    public async Task AFloodOfTypedTurns_IsCappedFairAndEnds()
    {
        FakeConversation fake = new(chunksPerTurn: 1_000);
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions
        {
            ChunkMilliseconds = Tick, MaxAheadChunks = 16, MaxPendingTurns = 3, DroppedTurnLimit = 10,
        });
        Task<List<DuoLiveChunk>> reading = Read(live, 10_000);
        // Before the flood: the first turn under way and the second queued inside the conversation (each runs 1,000 chunks, so no later turn
        // can reach it); the flood then fills the session's own queue and drops.
        live.PushText("turn 0");
        await WaitFor(() => fake.NextChunk >= 1);
        live.PushText("turn 1");
        await WaitFor(() => fake.Pushed.Count == 2);
        for (int i = 2; i < 40; i++)
        {
            live.PushText($"turn {i}");
            Assert.True(live.Stats().PendingTurns <= 3);
        }
        List<DuoLiveChunk> outputs = await reading;
        DuoLiveStats stats = live.Stats();
        Assert.Equal("input_flood", stats.EndReason);
        Assert.True(stats.DroppedTurns >= 10, $"{stats.DroppedTurns} dropped");
        Assert.True(outputs[^1].IsEnd);
        // Fair: never two pushes without a pull between them, and never a push while the conversation still holds a turn it has not begun
        // (each turn here runs 1,000 chunks, so only the first two reach it: one begun, one queued).
        Assert.True(fake.NextCalls >= fake.Pushed.Count - 1, $"{fake.Pushed.Count} pushes, {fake.NextCalls} pulls");
        Assert.Equal(0, fake.PushesWhileQueued);
        Assert.Equal(2, fake.Pushed.Count);
        Assert.Contains("dropped", await NextNotice(live), StringComparison.Ordinal);
    }

    /// <summary>Drops end the session only when they come in a row: an accepted turn between them resets the count, so a conversation that
    /// backs up now and then is not ended over an hour of occasional drops.</summary>
    [Fact]
    public async Task OccasionalDrops_DoNotEndTheSession()
    {
        FakeConversation fake = new(chunksPerTurn: 2);
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick, MaxPendingTurns = 1, DroppedTurnLimit = 3 });
        await using IAsyncEnumerator<DuoLiveChunk> reader = live.ReadPacedAsync().GetAsyncEnumerator();
        for (int round = 0; round < 4; round++)
        {
            // One or two dropped behind the one waiting (never three in a row), then the conversation drains and the next round's first turn
            // is accepted, which resets the count.
            live.PushText("one");
            live.PushText("two");
            live.PushText("three");
            while (live.Stats().PendingTurns > 0 || fake.QueuedTurns > 0 || live.Stats().Chunks < fake.Pushed.Count * 2L)
            {
                Assert.True(await Next(reader));
            }
        }
        DuoLiveStats stats = live.Stats();
        Assert.True(stats.DroppedTurns >= 4, $"{stats.DroppedTurns} dropped");
        Assert.Null(stats.EndReason);
    }

    /// <summary>A spoken turn longer than the pending-seconds cap is taken when nothing else waits (the 600 s cut bounds a turn alone; at the
    /// defaults this is the 130 s turn against the 120 s cap, scaled down here to 3 s against 2 s); a second one behind it is dropped.</summary>
    [Fact]
    public async Task ALongTurnAlone_IsNotDroppedByTheSecondsCap()
    {
        FakeConversation fake = new(chunksPerTurn: 1_000_000);
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions
        {
            ChunkMilliseconds = Tick, Turns = DuoLiveTurnMode.Client, MaxPendingSeconds = 2, MicMarginSeconds = 5,
        });
        // A reader keeps the output moving; fill the conversation first so the next turns wait in the session's own queue.
        Task<List<DuoLiveChunk>> reading = Read(live, int.MaxValue);
        live.PushText("first");
        await WaitFor(() => fake.Pushed.Count == 1 && fake.QueuedTurns == 0);
        live.PushText("second");
        await WaitFor(() => fake.QueuedTurns == 1);
        live.PushUserAudio(Silence(3.0));
        Assert.True(live.EndTurn());
        Assert.Equal((1, 0L), (live.Stats().PendingTurns, live.Stats().DroppedTurns));
        live.PushUserAudio(Silence(3.0));
        Assert.True(live.EndTurn());
        Assert.Equal((1, 1L), (live.Stats().PendingTurns, live.Stats().DroppedTurns));
        await live.DisposeAsync();
        await reading;
    }

    /// <summary>A client silent for a while gets no microphone credit for the silence: at most twice the margin goes through at once.</summary>
    [Fact]
    public async Task MicrophoneCredit_DoesNotBuildUpWhileSilent()
    {
        FakeConversation fake = new();
        VirtualTime time = new();
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick, MicMarginSeconds = 0.5 }, time.Source);
        live.PushUserAudio(Silence(0.1));
        time.Advance(2_000);
        live.PushUserAudio(Silence(3.0));
        DuoLiveStats stats = live.Stats();
        long accepted = stats.MicSamples - stats.MicSamplesDropped;
        Assert.InRange(accepted, (long)(1.0 * 16_000), (long)(1.3 * 16_000));
    }

    /// <summary>A microphone far ahead of real time: audio past the margin is dropped and counted, with a notice.</summary>
    [Fact]
    public async Task AMicrophoneAheadOfRealTime_IsCut()
    {
        FakeConversation fake = new();
        await using DuoLiveSession live = Live(fake, new DuoLiveOptions { ChunkMilliseconds = Tick, MicMarginSeconds = 2 });
        live.PushUserAudio(Silence(20));
        DuoLiveStats stats = live.Stats();
        Assert.Equal(20 * 16_000, stats.MicSamples);
        Assert.InRange(stats.MicSamplesDropped, 17 * 16_000, 18 * 16_000);
        Assert.Contains("faster than real time", await NextNotice(live), StringComparison.Ordinal);
    }

    private static async Task<string> NextNotice(DuoLiveSession live)
    {
        using CancellationTokenSource cts = new(Timeout);
        return await live.Notices.ReadAsync(cts.Token);
    }

    private static DuoLiveSession Live(IDuoConversation conversation, DuoLiveOptions options, DuoLiveTimeSource? time = null)
    {
        DuoLiveSession live = new(conversation, options, runner: null, time ?? DuoLiveTimeSource.System);
        live.Start();
        return live;
    }

    /// <summary>A clock that stands still until the session waits; a wait moves it forward by exactly its length and returns at once.</summary>
    private sealed class VirtualTime
    {
        private long _now = 1_000_000_000;

        public DuoLiveTimeSource Source => new(NowNs, Delay);

        public long NowNs() => Interlocked.Read(ref _now);

        /// <summary>Moves the clock forward by <paramref name="milliseconds"/>.</summary>
        public void Advance(double milliseconds) => Interlocked.Add(ref _now, (long)(milliseconds * 1e6));

        private Task Delay(long ns, CancellationToken cancel)
        {
            cancel.ThrowIfCancellationRequested();
            Interlocked.Add(ref _now, ns);
            return Task.CompletedTask;
        }
    }

    /// <summary>Reads up to <paramref name="count"/> outputs (fewer when the output completes).</summary>
    private static async Task<List<DuoLiveChunk>> Read(DuoLiveSession live, int count)
    {
        using CancellationTokenSource cts = new(Timeout);
        List<DuoLiveChunk> outputs = [];
        await foreach (DuoLiveChunk item in live.ReadPacedAsync(cts.Token))
        {
            outputs.Add(item);
            if (outputs.Count == count)
            {
                break;
            }
        }
        return outputs;
    }

    /// <summary>The next output, or fails after <see cref="Timeout"/> instead of hanging the run.</summary>
    private static async Task<bool> Next(IAsyncEnumerator<DuoLiveChunk> reader) => await reader.MoveNextAsync().AsTask().WaitAsync(Timeout);

    /// <summary>A short real-time pause before checking that something did NOT happen; it can only miss an extra event, never invent one.</summary>
    private static Task Settle() => Task.Delay(150);

    private static async Task WaitFor(Func<bool> condition)
    {
        Stopwatch clock = Stopwatch.StartNew();
        while (!condition())
        {
            Assert.True(clock.Elapsed < Timeout, "timed out");
            await Task.Delay(10);
        }
    }

    private static float[] Silence(double seconds) => new float[(int)(seconds * 16_000)];

    private static float[] Tone(double seconds) =>
        [.. Enumerable.Range(0, (int)(seconds * 16_000)).Select(i => 0.35f * MathF.Sin(2 * MathF.PI * 220 * i / 16_000))];

    /// <summary>A conversation that answers every pull at once with an empty chunk (a turn opens <paramref name="chunksPerTurn"/> of them), records
    /// its pushes and pulls, and can fail or report a full context.</summary>
    private sealed class FakeConversation(int chunksPerTurn = int.MaxValue, bool hears = true) : IDuoConversation
    {
        private readonly object _gate = new();
        private long _remaining;
        private int _queued;
        private int _next, _nextCalls;

        public List<DuoUserTurn> Pushed { get; } = [];

        public int NextCalls => Volatile.Read(ref _nextCalls);

        public int Ends { get; private set; }

        public double ReportedMs { get; init; } = 1;

        public int? FailAt { get; init; }

        /// <summary>Call index whose production first sleeps 300 ms of wall time: a stall the session's own clock must not see.</summary>
        public int? StallAt { get; init; }

        /// <summary>Runs when a pull finds no turn to work on (the pull returns null).</summary>
        public Action? OnIdle { get; set; }

        public string? EndAfterTurn { get; init; }

        public int NextChunk => Volatile.Read(ref _next);

        public string? EndReason { get; private set; }

        public int SkippedTurns => 0;

        public bool CanHearSpeech => hears;

        /// <summary>Turns pushed and not begun: a turn begins when the one before it has run all its chunks, as in the real conversation.</summary>
        public int QueuedTurns
        {
            get
            {
                lock (_gate)
                {
                    return _queued;
                }
            }
        }

        /// <summary>Pushes made while a turn was still queued (the driver should wait for it to begin).</summary>
        public int PushesWhileQueued { get; private set; }

        /// <summary>Push throws an <see cref="ArgumentException"/>, as the conversation does for a turn it cannot take.</summary>
        public bool RefuseTurns { get; init; }

        public void Push(DuoUserTurn turn, CancellationToken cancel = default)
        {
            if (RefuseTurns)
            {
                throw new ArgumentException("injected refusal");
            }
            lock (_gate)
            {
                Pushed.Add(turn);
                if (_queued > 0)
                {
                    PushesWhileQueued++;
                }
                _queued++;
            }
        }

        public DuoConversationChunk? Next(Action<int>? onStep = null, CancellationToken cancel = default)
        {
            if (Interlocked.Increment(ref _nextCalls) - 1 == StallAt)
            {
                Thread.Sleep(300);
            }
            cancel.ThrowIfCancellationRequested();
            lock (_gate)
            {
                if (_remaining <= 0 && _queued > 0)
                {
                    _queued--;
                    _remaining = chunksPerTurn;
                }
                if (_remaining <= 0)
                {
                    if (_next > 0) EndReason ??= EndAfterTurn;
                    OnIdle?.Invoke();
                    return null;
                }
                if (FailAt == _next)
                {
                    throw new InvalidOperationException("injected pull failure");
                }
                _remaining--;
                int index = _next;
                Volatile.Write(ref _next, index + 1);
                return new DuoConversationChunk
                {
                    Index = index, Speak = false, Text = "<wait>", UserText = "", DecisionSource = "test", Interrupted = false, ReplyComplete = false,
                    Video = [], Audio = [], Timings = new DuoChunkTimings(0, 0, ReportedMs, 0, ReportedMs),
                };
            }
        }

        public DuoStreamOutput End(CancellationToken cancel = default)
        {
            Ends++;
            return new DuoStreamOutput([], [], 0, 0);
        }
    }
}
