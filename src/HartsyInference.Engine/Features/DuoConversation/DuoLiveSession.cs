using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Runtime;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>Runs one call of a live conversation (a push or a pull) where the host wants it: the HTTP server runs each in its long-running queue,
/// as the request/response routes do. The call is synchronous and may take seconds.</summary>
public delegate Task DuoLiveRunner(Action call, CancellationToken cancel);

/// <summary>Where a live session reads the time and waits: nanoseconds on a monotonic clock, and a wait of so many nanoseconds. Tests pass a
/// virtual clock so pacing does not depend on how busy the machine is.</summary>
internal sealed record DuoLiveTimeSource(Func<long> NowNs, Func<long, CancellationToken, Task> DelayNs)
{
    /// <summary>The process clock (<see cref="MonotonicClock"/>) and <see cref="Task.Delay(TimeSpan, CancellationToken)"/>.</summary>
    public static DuoLiveTimeSource System { get; } = new(MonotonicClock.NowNs, (ns, cancel) => Task.Delay(TimeSpan.FromTicks(ns / 100), cancel));
}

/// <summary>A Duo conversation driven live: microphone audio and typed turns go in as they arrive, chunks come out on the 0.708 s clock.</summary>
/// <remarks>
/// <para><b>The loop.</b> One worker owns every call on the conversation (which takes one call at a time): it pushes the turns that have closed,
/// otherwise pulls the next chunk, and waits for a turn while the conversation has nothing to run. The conversation renders nothing without a
/// turn, so the output pauses while it waits and its A/V clock does not advance. Each turn starts on the conversation's own clock (the next
/// chunk when it is pushed), not the wall clock: on hardware slower than real time the wall clock runs ahead of the conversation, and a turn
/// placed by wall time would wait for the conversation to catch up before it could interrupt a reply.</para>
/// <para><b>Back-pressure.</b> Finished chunks wait in a bounded queue of <see cref="DuoLiveOptions.MaxAheadChunks"/>; when it is full the worker
/// blocks before pulling another, so it stays at most that many chunks (plus the one being paced out and the one it holds) ahead of the client.
/// Nothing is dropped: every block is already in the conversation's history.</para>
/// <para><b>Pacing.</b> <see cref="ReadPacedAsync"/> releases output k in slot k of a <see cref="PacedClock"/> (one chunk length per slot), so a
/// fast producer does not burst. A chunk ready after the slot a client holding <see cref="DuoLiveOptions.LeadChunks"/> needed is late; one
/// more than the lead plus two slots behind restarts the clock from it. After a wait for a turn the clock restarts without counting a late
/// chunk.</para>
/// <para><b>Honesty.</b> <see cref="Stats"/> gives the realised cadence (chunks per second of producing against the 1.41 real time needs), the
/// real-time factor, a latency histogram per stage and <see cref="DuoLiveRealTime"/>, which stays off until a measured window holds real time.</para>
/// <para><b>Lifetime.</b> The session does not own the conversation. <see cref="DisposeAsync"/> cancels the worker (a pull stops between denoise
/// steps) and waits for it, after which the caller disposes the conversation.</para></remarks>
public sealed class DuoLiveSession : IAsyncDisposable
{
    /// <summary>Stage histogram bounds: 10 ms to 5 min, with 708 ms (one chunk) as a bound so "within real time" is a bucket edge.</summary>
    private static readonly long[] StageBoundsUs =
        [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 708_333, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000,
            120_000_000, 300_000_000];

    private static readonly string[] StageNames = ["recognition", "intent", "denoise", "decode", "pull", "endToEnd", "send", "lateness"];

    private readonly IDuoConversation _conversation;
    private readonly DuoLiveOptions _options;
    private readonly DuoLiveRunner _run;
    private readonly DuoLiveTurnSegmenter _segmenter;
    private readonly Channel<DuoLiveChunk> _produced;
    private readonly ConcurrentQueue<PendingTurn> _turns = new();
    private readonly SemaphoreSlim _wake = new(0);
    private readonly CancellationTokenSource _stop = new();
    private readonly PacedClock _clock;
    private readonly Dictionary<string, LatencyHistogram> _stages;
    private readonly object _windowLock = new();
    private readonly Queue<double> _endToEndWindow = new();
    private readonly Queue<bool> _lateWindow = new();
    private readonly long _startNs;
    private readonly DuoLiveTimeSource _time;
    private Task? _worker;
    private int _endRequested, _started, _disposed;
    private readonly Channel<string> _notices = Channel.CreateBounded<string>(new BoundedChannelOptions(64)
    {
        FullMode = BoundedChannelFullMode.DropOldest,
        SingleReader = true,
    });
    private long _chunks, _sent, _turnsPushed, _rejected, _micSamples, _micIgnored, _cameraIgnored, _dropped, _droppedInRow, _micDropped, _micAccepted;
    private long _busyNs, _idleNs, _micStartNs = -1, _lastMicNoticeNs = -1;
    private long _turnWaits;
    private int _pendingTurns;
    private long _pendingSamples;
    private int _lastBlock = -1;
    private double _lastAt;
    private bool _idleBefore;
    private string? _endReason;

    /// <param name="conversation">An open conversation; the session drives it but does not dispose it.</param>
    /// <param name="runner">Where each call runs; null runs it on the thread pool.</param>
    public DuoLiveSession(IDuoConversation conversation, DuoLiveOptions? options = null, DuoLiveRunner? runner = null)
        : this(conversation, options, runner, DuoLiveTimeSource.System)
    {
    }

    /// <param name="time">The clock the session paces and measures on.</param>
    internal DuoLiveSession(IDuoConversation conversation, DuoLiveOptions? options, DuoLiveRunner? runner, DuoLiveTimeSource time)
    {
        _time = time ?? throw new ArgumentNullException(nameof(time));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _options = options ?? new DuoLiveOptions();
        _options.Validate();
        _run = runner ?? ((call, cancel) => Task.Run(call, cancel));
        _segmenter = new DuoLiveTurnSegmenter(_options.Turns, _options.VadSilenceMs);
        _produced = Channel.CreateBounded<DuoLiveChunk>(new BoundedChannelOptions(_options.MaxAheadChunks)
        {
            FullMode = BoundedChannelFullMode.Wait,
            SingleReader = true,
            SingleWriter = true,
        });
        _clock = new PacedClock((long)(_options.ChunkMilliseconds * 1e6), _options.LeadChunks);
        _stages = StageNames.ToDictionary(n => n, _ => new LatencyHistogram(StageBoundsUs));
        _startNs = _time.NowNs();
    }

    /// <summary>Waits for a turn the worker has begun: each counts once its idle start has been read from the clock.</summary>
    internal long TurnWaits => Interlocked.Read(ref _turnWaits);

    /// <summary>The options the session runs with.</summary>
    public DuoLiveOptions Options => _options;

    /// <summary>False when the conversation has no recogniser: microphone audio is then counted and dropped, and only typed turns are heard.</summary>
    public bool HearsSpeech => _conversation.CanHearSpeech;

    /// <summary>Starts the worker.</summary>
    public void Start()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Interlocked.Exchange(ref _started, 1) != 0)
        {
            throw new InvalidOperationException("The live session has already started.");
        }
        _worker = Task.Run(WorkAsync);
    }

    /// <summary>Adds 16 kHz mono microphone audio, any amount at a time, from one thread. Turns the segmenter closes are queued for the
    /// worker.</summary>
    public void PushUserAudio(ReadOnlySpan<float> pcm16k)
    {
        Interlocked.Add(ref _micSamples, pcm16k.Length);
        if (!_conversation.CanHearSpeech)
        {
            Interlocked.Add(ref _micIgnored, pcm16k.Length);
            return;
        }
        // A microphone runs at real time: audio further ahead than the margin is dropped, so a client cannot queue speech faster than it
        // can be spoken.
        long now = _time.NowNs();
        if (_micStartNs < 0)
        {
            _micStartNs = now;
        }
        double elapsed = (now - _micStartNs) / 1e9;
        // A client that was silent for a while gets no credit for it: the account never lags real time by more than the margin, so at most
        // twice the margin can arrive at once.
        _micAccepted = Math.Max(_micAccepted, (long)((elapsed - _options.MicMarginSeconds) * MicRate));
        long allowed = Math.Max(0, (long)((elapsed + _options.MicMarginSeconds) * MicRate) - _micAccepted);
        if (pcm16k.Length > allowed)
        {
            Interlocked.Add(ref _micDropped, pcm16k.Length - allowed);
            if (_lastMicNoticeNs < 0 || now - _lastMicNoticeNs > 5_000_000_000L)
            {
                _lastMicNoticeNs = now;
                Notice($"Microphone audio is arriving faster than real time (more than {_options.MicMarginSeconds:F1} s ahead); the excess is dropped.");
            }
            pcm16k = pcm16k[..(int)allowed];
        }
        _micAccepted += pcm16k.Length;
        foreach (DuoLiveSpeech speech in _segmenter.Push(pcm16k))
        {
            Queue(new PendingTurn(null, speech.Pcm));
        }
    }

    private const int MicRate = Services.IDuoUserSpeechTranscriber.SampleRate;

    /// <summary>Things the client should hear about that are not chunks: dropped or refused turns, microphone audio dropped for running ahead.
    /// Bounded; the oldest is dropped when nobody reads.</summary>
    public ChannelReader<string> Notices => _notices.Reader;

    /// <summary>Ends the open spoken turn now (the client's mark); false when none was open.</summary>
    public bool EndTurn()
    {
        if (_segmenter.EndTurn() is not { Pcm.Length: > 0 } speech)
        {
            return false;
        }
        Queue(new PendingTurn(null, speech.Pcm));
        return true;
    }

    /// <summary>Queues a typed turn.</summary>
    /// <exception cref="ArgumentException">The text is empty or too long.</exception>
    public void PushText(string text)
    {
        // Checked here so the client hears about it; the worker builds the turn at its start time.
        _ = DuoUserTurn.FromText(0, text);
        Queue(new PendingTurn(text, null));
    }

    /// <summary>Counts a camera frame the client sent. The Intent sees the open request's still (see the remarks of
    /// <see cref="DuoConversationSession"/>), so frames are not used.</summary>
    public void NoteCameraFrame() => Interlocked.Increment(ref _cameraIgnored);

    /// <summary>Stops pulling, publishes what the decoders still hold as the last output and completes the output. Turns not yet pushed are
    /// dropped.</summary>
    public void RequestEnd()
    {
        if (Interlocked.Exchange(ref _endRequested, 1) == 0)
        {
            _wake.Release();
        }
    }

    /// <summary>Records how long sending one output took (the host's encode and client write).</summary>
    public void RecordSend(TimeSpan elapsed) => _stages["send"].Record(elapsed.Ticks * 100);

    /// <summary>The outputs in order, each released in its slot of the output clock. Completes when the conversation ends (its context is full,
    /// or after <see cref="RequestEnd"/>); throws what stopped the worker. One reader.</summary>
    public async IAsyncEnumerable<DuoLiveChunk> ReadPacedAsync([EnumeratorCancellation] CancellationToken cancel = default)
    {
        await foreach (DuoLiveChunk item in _produced.Reader.ReadAllAsync(cancel).ConfigureAwait(false))
        {
            long seq = _sent;
            long ready = (long)(item.Pacing!.ReadyMs * 1e6) + _startNs;
            PaceMark mark;
            if (seq == 0)
            {
                _clock.Start(ready);
                mark = default;
            }
            else if (item.Pacing.AfterIdle)
            {
                // The conversation paused on purpose: the clock restarts from this chunk, no sooner than its slot.
                _clock.Restart(seq, Math.Max(ready, _clock.SlotNs(seq)));
                mark = default;
            }
            else
            {
                mark = _clock.Mark(seq, ready);
            }
            _stages["lateness"].Record(mark.LatenessNs);
            long slot = _clock.SlotNs(seq);
            long wait = slot - _time.NowNs();
            if (wait > 0)
            {
                await _time.DelayNs(wait, cancel).ConfigureAwait(false);
            }
            if (item.Chunk is not null)
            {
                lock (_windowLock)
                {
                    Window(_lateWindow, mark.Late);
                }
            }
            yield return item with
            {
                Sequence = seq,
                Pacing = item.Pacing with
                {
                    SlotMs = Ms(slot), DueMs = Ms(_clock.DueNs(seq)), Late = mark.Late, Rebased = mark.Rebased,
                },
            };
            Interlocked.Increment(ref _sent);
        }
    }

    /// <summary>The session's counters, the realised cadence, the real-time flag and the stage histograms at this moment.</summary>
    public DuoLiveStats Stats()
    {
        long chunks = Volatile.Read(ref _chunks);
        double busy = Volatile.Read(ref _busyNs) / 1e9, media = chunks * _options.ChunkMilliseconds / 1000;
        return new DuoLiveStats(chunks, Volatile.Read(ref _sent), Volatile.Read(ref _turnsPushed), _conversation.SkippedTurns,
            Volatile.Read(ref _rejected), media, busy, Volatile.Read(ref _idleNs) / 1e9, busy > 0 ? chunks / busy : 0,
            1000 / _options.ChunkMilliseconds, media > 0 ? busy / media : 0, _clock.Late, _clock.Rebases, _options.LeadChunks,
            _options.MaxAheadChunks, _produced.Reader.Count, RealTime(), _stages.ToDictionary(p => p.Key, p => Describe(p.Value)),
            Volatile.Read(ref _micSamples), Volatile.Read(ref _micIgnored), Volatile.Read(ref _cameraIgnored), Volatile.Read(ref _endReason),
            Volatile.Read(ref _dropped), Volatile.Read(ref _pendingTurns), Volatile.Read(ref _micDropped));
    }

    /// <summary>The real-time flag: off until the window is full, then on only when every chunk in it held the chunk length.</summary>
    public DuoLiveRealTime RealTime()
    {
        int window = _options.RealTimeWindowChunks;
        double[] produced;
        int late, sent;
        lock (_windowLock)
        {
            produced = [.. _endToEndWindow];
            late = _lateWindow.Count(l => l);
            sent = _lateWindow.Count;
        }
        if (produced.Length < window || sent < window)
        {
            return new DuoLiveRealTime(false, $"not measured yet: assumed not real time until {window} chunks have run", window,
                Math.Min(produced.Length, sent), null, late);
        }
        Array.Sort(produced);
        double p90 = produced[(int)Math.Ceiling(0.9 * produced.Length) - 1];
        bool capable = p90 <= _options.ChunkMilliseconds && late == 0;
        return new DuoLiveRealTime(capable,
            capable ? $"measured: the last {window} chunks held {_options.ChunkMilliseconds:F1} ms each, none late"
                : $"measured: the last {window} chunks did not hold {_options.ChunkMilliseconds:F1} ms per chunk", window, window, p90, late);
    }

    /// <summary>Adds <paramref name="value"/> to a measuring window, keeping its newest <see cref="DuoLiveOptions.RealTimeWindowChunks"/> (under the
    /// window lock).</summary>
    private void Window<T>(Queue<T> window, T value)
    {
        window.Enqueue(value);
        while (window.Count > _options.RealTimeWindowChunks)
        {
            window.Dequeue();
        }
    }

    /// <summary>Queues a closed turn for the worker unless <see cref="DuoLiveOptions.MaxPendingTurns"/> turns already wait, or other turns wait and
    /// with this one would pass <see cref="DuoLiveOptions.MaxPendingSeconds"/> of speech (a turn alone is bounded by the 600 s cut, not by this).
    /// A dropped turn is a notice; <see cref="DuoLiveOptions.DroppedTurnLimit"/> drops in a row (no turn accepted between them) end the session
    /// (<c>input_flood</c>).</summary>
    private void Queue(PendingTurn turn)
    {
        long samples = turn.Speech?.Length ?? 0;
        int waiting = Volatile.Read(ref _pendingTurns);
        double seconds = (Volatile.Read(ref _pendingSamples) + samples) / (double)MicRate;
        if (waiting >= _options.MaxPendingTurns || (waiting > 0 && seconds > _options.MaxPendingSeconds))
        {
            Interlocked.Increment(ref _dropped);
            long inRow = Interlocked.Increment(ref _droppedInRow);
            if (Volatile.Read(ref _endReason) == "input_flood")
            {
                // Already ending: counted, not reported again.
                return;
            }
            Notice($"A {(turn.Text is null ? "spoken" : "typed")} turn was dropped: {waiting} turn(s) are already waiting for the conversation "
                + $"(at most {_options.MaxPendingTurns} turns and {_options.MaxPendingSeconds:F0} s of speech).");
            if (inRow >= _options.DroppedTurnLimit && Interlocked.CompareExchange(ref _endReason, "input_flood", null) is null)
            {
                Notice($"{inRow} turns in a row were dropped; the conversation ends.");
                RequestEnd();
            }
            return;
        }
        Interlocked.Exchange(ref _droppedInRow, 0);
        Interlocked.Increment(ref _pendingTurns);
        Interlocked.Add(ref _pendingSamples, samples);
        _turns.Enqueue(turn);
        _wake.Release();
    }

    private void Notice(string message)
    {
        Logs.Warning($"[DuoLive] {message}");
        _notices.Writer.TryWrite(message);
    }

    private async Task WorkAsync()
    {
        CancellationToken stop = _stop.Token;
        bool pushedLast = false;
        try
        {
            while (true)
            {
                stop.ThrowIfCancellationRequested();
                if (Volatile.Read(ref _endRequested) != 0)
                {
                    Interlocked.CompareExchange(ref _endReason, "client", null);
                    break;
                }
                // Fair turns: a push is followed by a pull, and a turn waits here until the conversation has begun the one before it, so
                // flooded turns neither starve the pulls nor pile up inside the conversation.
                if (!pushedLast && _conversation.QueuedTurns == 0 && _turns.TryDequeue(out PendingTurn? turn))
                {
                    // Each queued turn released the wake once; take that release so a later wait does not return for nothing.
                    _wake.Wait(0, CancellationToken.None);
                    Interlocked.Decrement(ref _pendingTurns);
                    Interlocked.Add(ref _pendingSamples, -(turn.Speech?.Length ?? 0));
                    pushedLast = true;
                    if (!await PushAsync(turn, stop).ConfigureAwait(false))
                    {
                        break;
                    }
                    continue;
                }
                pushedLast = false;
                DuoConversationChunk? chunk = null;
                long started = _time.NowNs();
                await _run(() => chunk = _conversation.Next(cancel: stop), stop).ConfigureAwait(false);
                if (chunk is null)
                {
                    if (_conversation.EndReason is { } reason)
                    {
                        Interlocked.CompareExchange(ref _endReason, reason, null);
                        break;
                    }
                    if (!_turns.IsEmpty)
                    {
                        continue;
                    }
                    // Nothing to run: wait for a turn or the end without counting the wait as producing.
                    long idle = _time.NowNs();
                    Interlocked.Increment(ref _turnWaits);
                    await _wake.WaitAsync(stop).ConfigureAwait(false);
                    Interlocked.Add(ref _idleNs, _time.NowNs() - idle);
                    _idleBefore = true;
                    continue;
                }
                long finished = _time.NowNs();
                Interlocked.Add(ref _busyNs, finished - started);
                Record(chunk);
                await Publish(Output(chunk, finished), stop).ConfigureAwait(false);
            }
            if (Volatile.Read(ref _chunks) > 0)
            {
                // The decoders run one block late: the end publishes the last block.
                DuoStreamOutput? end = null;
                await _run(() => end = _conversation.End(stop), stop).ConfigureAwait(false);
                await Publish(EndOutput(end!), stop).ConfigureAwait(false);
            }
            _produced.Writer.TryComplete();
        }
        catch (OperationCanceledException) when (stop.IsCancellationRequested)
        {
            _produced.Writer.TryComplete();
        }
        catch (Exception ex)
        {
            Logs.Warning($"[DuoLive] The conversation stopped: {ex.Message}");
            _produced.Writer.TryComplete(ex);
        }
    }

    /// <summary>Pushes one turn at the conversation's next chunk; false when the conversation can take no more turns.</summary>
    private async Task<bool> PushAsync(PendingTurn pending, CancellationToken stop)
    {
        // Turns go in the order they start, so the time never steps back even when the conversation has not moved since the last one.
        double at = Math.Max(_lastAt, _conversation.NextChunk * DuoChunkTimings.ChunkMilliseconds / 1000);
        long started = _time.NowNs();
        try
        {
            DuoUserTurn turn = pending.Text is { } text ? DuoUserTurn.FromText(at, text) : DuoUserTurn.FromSpeech(at, pending.Speech!);
            await _run(() => _conversation.Push(turn, stop), stop).ConfigureAwait(false);
            _lastAt = at;
            Interlocked.Increment(ref _turnsPushed);
            return true;
        }
        catch (DuoConversationStateException ex) when (_conversation.EndReason is not null)
        {
            Logs.Warning($"[DuoLive] A turn came after the conversation ended: {ex.Message}");
            Interlocked.CompareExchange(ref _endReason, _conversation.EndReason, null);
            return false;
        }
        catch (ArgumentException ex)
        {
            Interlocked.Increment(ref _rejected);
            Notice($"A {(pending.Text is null ? "spoken" : "typed")} turn was refused: {ex.Message}");
            return true;
        }
        finally
        {
            Interlocked.Add(ref _busyNs, _time.NowNs() - started);
        }
    }

    private async Task Publish(DuoLiveChunk item, CancellationToken stop) => await _produced.Writer.WriteAsync(item, stop).ConfigureAwait(false);

    private void Record(DuoConversationChunk chunk)
    {
        Interlocked.Increment(ref _chunks);
        DuoChunkTimings t = chunk.Timings;
        Stage("recognition", t.RecognitionMilliseconds);
        Stage("intent", t.IntentMilliseconds);
        Stage("denoise", t.DenoiseMilliseconds);
        Stage("decode", t.DecodeMilliseconds);
        Stage("pull", t.WallMilliseconds);
        Stage("endToEnd", t.EndToEndMilliseconds);
        lock (_windowLock)
        {
            Window(_endToEndWindow, t.EndToEndMilliseconds);
        }
    }

    private void Stage(string name, double milliseconds) => _stages[name].Record((long)(milliseconds * 1e6));

    private DuoLiveChunk Output(DuoConversationChunk chunk, long readyNs)
    {
        bool afterIdle = _idleBefore;
        _idleBefore = false;
        // Both decoders run one block late: chunk k publishes block k - 1, and the end publishes the last chunk's block.
        _lastBlock = chunk.Index;
        return Media(chunk, isEnd: false, chunk.Index - 1, chunk.Video, chunk.Audio, readyNs, afterIdle);
    }

    private DuoLiveChunk EndOutput(DuoStreamOutput end)
    {
        int block = end.Video.Count > 0 ? end.Video[0].Block : _lastBlock;
        // An end after a wait for a turn follows a pause, not a stall: the clock restarts from it as from any chunk after a wait.
        bool afterIdle = _idleBefore;
        _idleBefore = false;
        return Media(null, isEnd: true, block, end.Video, end.Audio, _time.NowNs(), afterIdle);
    }

    private DuoLiveChunk Media(DuoConversationChunk? chunk, bool isEnd, int block, IReadOnlyList<DuoDecodedBlock> video, float[] decoded, long readyNs,
        bool afterIdle)
    {
        AudioBuffer? audio = decoded.Length > 0 && block >= 0 ? DuoConversationSession.BlockAudio(block, decoded) : null;
        DuoLiveClock? clock = null;
        if (block >= 0 && (video.Count > 0 || audio is not null))
        {
            int frames = video.Count > 0 ? video.Sum(v => v.Frames) : DuoCodecSpec.Get("duo_5_17").Frames;
            long frameStart = video.Count > 0 ? (long)video[0].Block * DuoCodecSpec.Get("duo_5_17").Frames : (long)block * frames;
            long first = DuoRecipePipeline.FirstSample(block);
            clock = new DuoLiveClock(block, frameStart, frames, DuoCodecSpec.Fps, first, (int)(DuoRecipePipeline.FirstSample(block + 1) - first),
                DuoCodecSpec.SampleRate, 2);
        }
        return new DuoLiveChunk
        {
            Sequence = -1, Chunk = chunk, IsEnd = isEnd, Video = video, Audio = audio, Clock = clock,
            Pacing = new DuoLivePacing(Ms(readyNs), 0, 0, false, false, afterIdle),
        };
    }

    private double Ms(long ns) => (ns - _startNs) / 1e6;

    private static DuoLiveStageStats Describe(LatencyHistogram h)
    {
        LatencyHistogram.Summary s = h.Snapshot();
        return new DuoLiveStageStats(s.Count, s.MeanUs / 1000.0, s.P50Us / 1000.0, h.PercentileUs(0.9) / 1000.0, s.P99Us / 1000.0, s.MaxUs / 1000.0,
            [.. h.Buckets().Select(b => new DuoLiveBucket(b.UpperBoundUs / 1000.0, b.Count))]);
    }

    /// <summary>Cancels the worker (a pull stops between denoise steps, a push between recogniser steps) and waits for it. The conversation is the
    /// caller's to dispose afterwards.</summary>
    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        await _stop.CancelAsync().ConfigureAwait(false);
        if (_worker is not null)
        {
            try
            {
                await _worker.ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is OperationCanceledException or ObjectDisposedException)
            {
            }
        }
        _produced.Writer.TryComplete();
        _stop.Dispose();
        _wake.Dispose();
    }

    /// <summary>A closed turn waiting for the worker: typed text or 16 kHz speech.</summary>
    private sealed record PendingTurn(string? Text, float[]? Speech);
}
