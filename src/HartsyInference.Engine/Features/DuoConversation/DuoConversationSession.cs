using System.Diagnostics;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>A Duo conversation over live inputs: user turns are pushed as they arrive and transcribed chunk by chunk; each pull runs the Intent for
/// the next 0.708 s chunk (<c>&lt;speak&gt;</c> or <c>&lt;wait&gt;</c> and its rows), generates that chunk's Realization block against the
/// history, and returns what the decoders published. Intent chunk k and block k commit together: a cancelled pull keeps chunk k's decision and runs
/// its block again on the next pull, so the two never drift apart.</summary>
/// <remarks>
/// <para>The Intent works a turn at a time, as upstream's offline reference does: a turn's request needs all of its words for the speech gate, so the
/// turn's chunks and the reply after them run once the turn is pushed. A turn that starts after the conversation stands is preceded by silent
/// listening chunks (at most <see cref="DuoConversationOptions.MaxLeadingChunks"/>). A turn pushed while the reply is past the user's input
/// interrupts it at the next block boundary. The conversation ends when the Intent's context is full.</para>
/// <para>The user's camera is not an input here: every user chunk shows the one still clip given at open, which upstream does not do, so the
/// decisions are not parity with upstream's.</para>
/// <para>One call at a time: a call made while another runs is refused with <see cref="InvalidOperationException"/>, and
/// <see cref="Dispose"/> waits for a call in flight. Device work (the prefill, every pull, the end and the release) runs inside the device slots
/// given at open.</para> </remarks>
public sealed class DuoConversationSession : IDuoConversation, IDisposable
{
    private readonly DuoIntentStream _intent;
    private readonly DuoIntentTokens _tokens;
    private readonly DuoIntentVisual _userVisual;
    private readonly IDuoRealization _realization;
    private readonly IDuoUserSpeechTranscriber? _transcriber;
    private readonly DuoConversationOptions _options;
    private readonly IReadOnlyList<IDisposable> _owned;
    private readonly Func<CancellationToken, IDisposable>? _acquireDevices;
    private readonly object _calls = new();
    private readonly Queue<PreparedTurn> _turns = new();
    private Pending? _pending;
    private int _lastStartChunk;
    private int _checkedBlock = int.MinValue;
    private Request? _request;
    private bool _startInterrupted;
    private bool _closed;
    private bool _faulted;
    private int _disposed;

    private DuoConversationSession(DuoIntentStream intent, DuoIntentTokens tokens, DuoIntentVisual userVisual, IDuoRealization realization,
        IDuoUserSpeechTranscriber? transcriber, DuoConversationOptions options, IReadOnlyList<IDisposable> owned, DuoConversationMemoryPlan plan,
        Func<CancellationToken, IDisposable>? acquireDevices)
    {
        _acquireDevices = acquireDevices;
        _intent = intent;
        _tokens = tokens;
        _userVisual = userVisual;
        _realization = realization;
        _transcriber = transcriber;
        _options = options;
        _owned = owned;
        MemoryPlan = plan;
    }

    /// <summary>The memory plan the session was opened under.</summary>
    public DuoConversationMemoryPlan MemoryPlan { get; }

    /// <summary>The next chunk on the conversation clock: the Intent's next global index, which is also the Realization's next block.</summary>
    public int NextChunk => _intent.NextGlobal;

    /// <summary>Why the conversation can take no more turns (<c>context_limit</c>: the Intent's context is full), or null while it can.</summary>
    public string? EndReason { get; private set; }

    /// <summary>True when nothing is left to run: no turn queued, no reply open and no decision waiting for its block.</summary>
    public bool Waiting => _pending is null && _request is null && _turns.Count == 0;

    /// <summary>Turns that carried no word the Intent could use (silence, or words the alignment could not place), skipped with a log line.</summary>
    public int SkippedTurns { get; private set; }

    /// <summary>Turns pushed and not yet begun. Read it between calls, from the thread that makes them.</summary>
    public int QueuedTurns => _turns.Count;

    /// <summary>True when the session was opened with a recogniser, so spoken turns can be pushed.</summary>
    public bool CanHearSpeech => _transcriber is not null;

    /// <summary>The open below with the recogniser wholly on the Realization's device, holding <paramref name="recognizerBytes"/> there.</summary>
    public static DuoConversationSession Open(DuoIntentStream intent, DuoIntentTokens tokens, DuoIntentVisual userVisual, IDuoRealization realization,
        IDuoUserSpeechTranscriber? transcriber, IReadOnlyList<DuoDeviceNeed>? intentDevices, DuoConversationOptions? options,
        IReadOnlyList<IDisposable>? owned, Func<CancellationToken, IDisposable>? acquireDevices, long recognizerBytes) =>
        Open(intent, tokens, userVisual, realization, transcriber, intentDevices, options, owned, acquireDevices,
            realization is null ? null : DuoConversationMemoryPlan.OnRealization(realization, recognizerBytes));

    /// <summary>Opens a conversation over an Intent stream (its system prefix already forwarded) and a Realization: checks the row widths and the
    /// memory plan, then encodes the portrait and commits the shared rows. Takes ownership of <paramref name="realization"/>,
    /// <paramref name="transcriber"/> and <paramref name="owned"/> (disposed in reverse order after the realization); on a refusal they are disposed
    /// before the exception leaves.</summary>
    /// <param name="userVisual">The user's video for every chunk: the still clip encoded once (see the remarks).</param>
    /// <param name="intentDevices">What the Intent holds on each device, for the plan's report; the available figures already exclude it.</param>
    /// <param name="acquireDevices">Takes the devices (the engine's device slots) around the prefill, each pull, the end and the release; not held
    /// while a turn is transcribed, since the recogniser takes its own.</param>
    /// <param name="recognizer">What the recogniser placed on each device at open, for the plan's report.</param>
    /// <exception cref="DuoMemoryPlanException">The memory plan does not fit.</exception>
    /// <exception cref="ArgumentException">The Intent's rows are not the width the DiT reads.</exception>
    public static DuoConversationSession Open(DuoIntentStream intent, DuoIntentTokens tokens, DuoIntentVisual userVisual, IDuoRealization realization,
        IDuoUserSpeechTranscriber? transcriber, IReadOnlyList<DuoDeviceNeed>? intentDevices = null, DuoConversationOptions? options = null,
        IReadOnlyList<IDisposable>? owned = null, Func<CancellationToken, IDisposable>? acquireDevices = null,
        IReadOnlyList<DuoRecognizerShare>? recognizer = null)
    {
        ArgumentNullException.ThrowIfNull(realization);
        List<IDisposable> all = [realization];
        if (transcriber is not null)
        {
            all.Add(transcriber);
        }
        all.AddRange(owned ?? []);
        try
        {
            ArgumentNullException.ThrowIfNull(intent);
            ArgumentNullException.ThrowIfNull(tokens);
            ArgumentNullException.ThrowIfNull(userVisual);
            options ??= new DuoConversationOptions();
            options.Validate();
            int rows = intent.SharedRowCount;
            if (rows <= 0 || intent.SharedRows.Length != rows * realization.TextWidth)
            {
                throw new ArgumentException($"The Intent's shared rows are {intent.SharedRows.Length} values over {rows} rows; the DiT reads rows of "
                    + $"{realization.TextWidth}. The Intent and the Realization are not one release.", nameof(intent));
            }
            if (intent.NextGlobal != 0 || realization.NextBlock != -1)
            {
                throw new ArgumentException("A conversation opens on a fresh Intent stream and a fresh Realization.", nameof(intent));
            }
            DuoConversationMemoryPlan plan;
            using (acquireDevices?.Invoke(CancellationToken.None))
            {
                plan = DuoConversationMemoryPlan.Measure(realization, rows, intentDevices ?? [], recognizer);
                Logs.Info($"[DuoConversation] Memory plan: {plan.Describe()}.");
                plan.RequireFits();
                realization.Prefill(intent.SharedRows, rows);
            }
            return new DuoConversationSession(intent, tokens, userVisual, realization, transcriber, options, all, plan, acquireDevices);
        }
        catch
        {
            // The parts release what they placed, so they are released inside the slots, as the session's own Dispose does.
            using (acquireDevices?.Invoke(CancellationToken.None))
            {
                DisposeAll(all);
            }
            throw;
        }
    }

    /// <summary>Queues a user turn; a spoken one is transcribed now, chunk by chunk.</summary>
    /// <exception cref="ArgumentException">The turn is speech and the session has no recogniser.</exception>
    /// <exception cref="InvalidOperationException">The session has ended or failed.</exception>
    /// <param name="cancel">Checked before each recogniser step of a spoken turn; a cancelled push queues nothing.</param>
    public void Push(DuoUserTurn turn, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(turn);
        using Call call = Enter();
        if (EndReason is not null)
        {
            throw new DuoConversationStateException($"The conversation can take no more turns ({EndReason}); open a new one.");
        }
        if (StartChunk(turn.StartSeconds) < _lastStartChunk)
        {
            throw new ArgumentException("Turns are pushed in the order they start.", nameof(turn));
        }
        PreparedTurn prepared = turn.Speech is { } pcm ? Transcribe(turn.StartSeconds, pcm, cancel) : FromText(turn);
        _lastStartChunk = prepared.StartChunk;
        if (prepared.Items.Length == 0)
        {
            // A silent turn never reaches the Intent: it must not cut a reply that is running.
            SkippedTurns++;
            Logs.Warning($"[DuoConversation] Skipped a turn at {turn.StartSeconds:F2} s: the recogniser heard no words.");
            return;
        }
        _turns.Enqueue(prepared);
    }

    /// <summary>Runs the next chunk, or returns null while the session waits for a turn (or has ended; see <see cref="EndReason"/>).</summary>
    /// <param name="onStep">Called after each denoise step of the chunk's block.</param>
    /// <exception cref="OperationCanceledException">Cancelled between denoise steps; the next pull runs the same chunk's block again.</exception>
    /// <exception cref="InvalidOperationException">An earlier pull failed, so the Intent and the history may disagree; dispose the
    /// session.</exception>
    public DuoConversationChunk? Next(Action<int>? onStep = null, CancellationToken cancel = default)
    {
        using Call call = Enter();
        cancel.ThrowIfCancellationRequested();
        if (EndReason is not null && _pending is null)
        {
            return null;
        }
        long start = Stopwatch.GetTimestamp();
        using IDisposable? devices = _acquireDevices?.Invoke(cancel);
        try
        {
            if (_pending is null && RoomForIntentForward() is { } noRoom)
            {
                throw new DuoMemoryPlanException(noRoom) { Plan = MemoryPlan };
            }
            if (_pending is null && !Decide())
            {
                return null;
            }
            Pending pending = _pending!;
            DuoStreamOutput output = _realization.Generate(pending.Chunk.Rows, pending.Chunk.TokenIds.Length, onStep, cancel);
            _pending = null;
            if (_realization.NextBlock != _intent.NextGlobal)
            {
                throw new InvalidOperationException(
                    $"The Realization stands at block {_realization.NextBlock} and the Intent at chunk {_intent.NextGlobal}.");
            }
            DuoIntentChunk chunk = pending.Chunk;
            if (chunk.ReplyComplete)
            {
                CloseRequest();
            }
            double wall = Stopwatch.GetElapsedTime(start).TotalMilliseconds + pending.EarlierMilliseconds;
            return new DuoConversationChunk
            {
                Index = chunk.GlobalIndex, Speak = chunk.Speak, Text = chunk.Text, UserText = chunk.UserText, DecisionSource = chunk.DecisionSource,
                Interrupted = pending.Interrupted, ReplyComplete = chunk.ReplyComplete, Video = output.Video, Audio = output.Audio,
                Timings = new DuoChunkTimings(pending.RecognitionMilliseconds, pending.IntentMilliseconds, output.DenoiseMilliseconds,
                    output.DecodeMilliseconds, wall),
            };
        }
        catch (OperationCanceledException)
        {
            if (_pending is { } kept)
            {
                // The Intent already committed this chunk; its block runs on the next pull, and the time spent so far counts toward it.
                _pending = kept with { EarlierMilliseconds = kept.EarlierMilliseconds + Stopwatch.GetElapsedTime(start).TotalMilliseconds };
            }
            throw;
        }
        catch
        {
            _faulted = true;
            throw;
        }
    }

    /// <summary>Publishes what the decoders still hold (the last block's video) and ends the conversation.</summary>
    public DuoStreamOutput End(CancellationToken cancel = default)
    {
        using Call call = Enter();
        // Closed only once the slots are held, so an End cancelled while it waits can be called again.
        using IDisposable? devices = _acquireDevices?.Invoke(cancel);
        _closed = true;
        return _realization.End();
    }

    /// <summary>Block <paramref name="block"/>'s decoded audio (<c>[channel][sample]</c>) cut to its own span of the 24 fps clock, as
    /// <see cref="Soundtrack"/> keeps it.</summary>
    public static AudioBuffer BlockAudio(int block, float[] decoded)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(block);
        ArgumentNullException.ThrowIfNull(decoded);
        int keep = (int)(DuoRecipePipeline.FirstSample(block + 1) - DuoRecipePipeline.FirstSample(block)), half = decoded.Length / 2;
        if (half < keep)
        {
            throw new ArgumentException($"Block {block} decoded {half} samples per channel; its span needs {keep}.", nameof(decoded));
        }
        return new AudioBuffer { Channels = [decoded[..keep], decoded[half..(half + keep)]], SampleRate = ModelAssets.Duo.DuoCodecSpec.SampleRate };
    }

    /// <summary>Joins the decoded audio blocks of chunks 0, 1, ... into one 32 kHz stereo track on the video clock.</summary>
    public static AudioBuffer Soundtrack(IReadOnlyList<float[]> blocks) => DuoRecipePipeline.Soundtrack(blocks);

    /// <summary>Why the Intent's next forward would not fit beside the Realization on their shared device, from the device's figures now, or null.
    /// Read once for each block the Realization has finished (and before the first), since reading trims the allocator's pool; the pull that is
    /// refused faults the session, so the same pull cannot go on to the forward that would run out. A Realization with no such figures, or an Intent
    /// that sits on other devices, is not checked.</summary>
    private string? RoomForIntentForward()
    {
        int block = _realization.NextBlock;
        if (block == _checkedBlock)
        {
            return null;
        }
        _checkedBlock = block;
        if (!MemoryPlan.IntentOnRealizationDevice || _realization.Residency() is not { } now)
        {
            return null;
        }
        string? why = MemoryPlan.RefusalBeforeIntentForward(now);
        Logs.Info($"[DuoConversation] Before block {block}'s Intent forward: {Gb(now.AvailableBytes)} available on {now.Device}, history "
            + $"{Gb(now.HeldHistoryBytes)} of {Gb(now.HistoryBytes)}" + (why is null ? "; it fits." : "; it does not fit."));
        return why;
    }

    private static string Gb(long bytes) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");

    /// <summary>Takes the next Intent decision into <see cref="_pending"/>: closes or interrupts the open request and begins the next turn as needed.
    /// A turn that cannot begin is skipped before anything is closed, so it neither cuts the reply nor marks the next turn. False when there is
    /// nothing to run.</summary>
    private bool Decide()
    {
        while (true)
        {
            if (_request is { } open)
            {
                if (_turns.TryPeek(out PreparedTurn? next) && open.PastInput(_intent.NextGlobal) && next.StartChunk <= _intent.NextGlobal)
                {
                    _turns.Dequeue();
                    if (Build(next) is { } built)
                    {
                        Logs.Info($"[DuoConversation] A user turn interrupts the reply at chunk {_intent.NextGlobal}.");
                        CloseRequest();
                        Start(built, interrupted: true);
                    }
                    continue;
                }
            }
            else
            {
                if (!_turns.TryDequeue(out PreparedTurn? turn))
                {
                    return false;
                }
                if (Build(turn) is { } built)
                {
                    Start(built, interrupted: false);
                }
                continue;
            }
            Request request = _request!;
            long start = Stopwatch.GetTimestamp();
            int local = _intent.NextGlobal - request.Start;
            DuoIntentChunk? chunk = _intent.Next(out string? reason);
            double intentMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if (chunk is null)
            {
                CloseRequest();
                if (reason == "context_limit")
                {
                    EndReason = reason;
                    Logs.Warning($"[DuoConversation] The Intent's context is full at chunk {_intent.NextGlobal}; the conversation ends.");
                    return false;
                }
                continue;
            }
            double recognition = local < request.Recognition.Length ? request.Recognition[local] : 0;
            _pending = new Pending(chunk, _startInterrupted && local == 0, recognition, intentMs, 0);
            return true;
        }
    }

    /// <summary>The Intent request of <paramref name="turn"/> at the current chunk, or null (logged and counted) when it has no word the alignment
    /// can place in its chunks.</summary>
    private Built? Build(PreparedTurn turn)
    {
        int at = _intent.NextGlobal;
        int lead = Math.Clamp(turn.StartChunk - at, 0, _options.MaxLeadingChunks);
        int count = lead + turn.Chunks;
        double shift = lead * DuoChunkTimings.ChunkMilliseconds;
        DuoAlignedItem[] items = [.. turn.Items.Select(i => i with { StartMs = i.StartMs + shift, EndMs = i.EndMs + shift })];
        try
        {
            DuoUserToken[] user = DuoUserSpeech.AlignedTokens(_tokens, turn.Text, items, 0);
            int[][] bodies = DuoUserSpeech.TokenChunks(user, count);
            if (bodies.All(b => b.Length == 0))
            {
                throw new InvalidDataException("no token of the turn's text falls in its chunks.");
            }
            double[] recognition = new double[count];
            turn.Recognition.CopyTo(recognition, lead);
            return new Built(new DuoIntentRequest(user, bodies, DuoUserSpeech.BodyTexts(_tokens, bodies), [.. Enumerable.Repeat(_userVisual, count)]),
                at, count, recognition);
        }
        catch (Exception ex) when (ex is InvalidDataException or NotSupportedException)
        {
            SkippedTurns++;
            Logs.Warning($"[DuoConversation] Skipped a turn at {turn.StartChunk * DuoChunkTimings.ChunkMilliseconds / 1000:F2} s: {ex.Message}");
            return null;
        }
    }

    private void Start(Built built, bool interrupted)
    {
        _intent.Begin(built.Request, built.At);
        _request = new Request(built.At, built.Count, built.Recognition);
        _startInterrupted = interrupted;
    }

    private void CloseRequest()
    {
        if (_request is null)
        {
            return;
        }
        _intent.FinishRequest();
        _request = null;
    }

    /// <summary>A typed turn with its words spread evenly over its duration, each sounding for 85% of its slot.</summary>
    private PreparedTurn FromText(DuoUserTurn turn)
    {
        string[] words = turn.Text!.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        double seconds = turn.Seconds ?? words.Length * _options.TextWordSeconds;
        double slot = seconds * 1000 / words.Length;
        DuoAlignedItem[] items = [.. words.Select((w, i) => new DuoAlignedItem(w, i * slot, (i + 0.85) * slot))];
        int chunks = ChunksFor(seconds * 1000, items);
        return new PreparedTurn(StartChunk(turn.StartSeconds), string.Join(' ', words), items, chunks, new double[chunks]);
    }

    /// <summary>Steps the recogniser over the turn's audio on the 0.708 s clock (from a reset, so its times are the turn's) and keeps the committed
    /// words with their times.</summary>
    private PreparedTurn Transcribe(double startSeconds, float[] pcm, CancellationToken cancel)
    {
        IDuoUserSpeechTranscriber transcriber = _transcriber
            ?? throw new ArgumentException("This conversation was opened without a speech recogniser; push text turns.");
        transcriber.Reset();
        List<DuoUserSpeechWord> words = [];
        List<double> stepMs = [];
        int chunk = 0;
        for (long from = 0; from < pcm.Length; chunk++)
        {
            cancel.ThrowIfCancellationRequested();
            long to = ChunkSampleEnd(chunk);
            float[] step = new float[to - from];
            pcm.AsSpan((int)from, (int)Math.Min(to, pcm.Length) - (int)from).CopyTo(step);
            DuoUserSpeechChunk heard = transcriber.Step(step);
            words.AddRange(heard.NewlyFinal);
            stepMs.Add(heard.ElapsedMilliseconds);
            from = to;
        }
        words.AddRange(transcriber.Flush());
        DuoUserSpeechWord[] ordered = [.. words.Where(w => !string.IsNullOrWhiteSpace(w.Text)).OrderBy(w => w.StartSeconds)];
        DuoAlignedItem[] items = [.. ordered.Select(w => new DuoAlignedItem(w.Text.Trim(), w.StartSeconds * 1000, w.EndSeconds * 1000))];
        int chunks = ChunksFor(pcm.Length * 1000.0 / IDuoUserSpeechTranscriber.SampleRate, items);
        double[] recognition = new double[chunks];
        stepMs.Take(chunks).ToArray().CopyTo(recognition, 0);
        Logs.Info($"[DuoConversation] Heard {items.Length} words over {stepMs.Count} chunks: \"{string.Join(' ', items.Select(i => i.Text))}\".");
        return new PreparedTurn(StartChunk(startSeconds), string.Join(' ', items.Select(i => i.Text)), items, chunks, recognition);
    }

    /// <summary>The 16 kHz sample that ends chunk <paramref name="chunk"/> of a turn: 11,333 or 11,334 samples per chunk on the exact
    /// clock.</summary>
    private static long ChunkSampleEnd(int chunk) =>
        (long)Math.Floor((chunk + 1) * DuoChunkTimings.ChunkMilliseconds * IDuoUserSpeechTranscriber.SampleRate / 1000);

    /// <summary>Chunks that cover <paramref name="milliseconds"/> and every word's end.</summary>
    private static int ChunksFor(double milliseconds, IReadOnlyList<DuoAlignedItem> items)
    {
        double end = Math.Max(milliseconds, items.Count == 0 ? 0 : items.Max(i => i.EndMs));
        // A token commits before its word's end, so a turn that ends on a chunk boundary needs no chunk after it.
        return Math.Max(1, (int)Math.Ceiling((end / DuoChunkTimings.ChunkMilliseconds) - 1e-9));
    }

    // The epsilon keeps a start written as a boundary in seconds (4.25 s) on that boundary's chunk despite rounding.
    private static int StartChunk(double seconds) => (int)Math.Floor((seconds * 1000 / DuoChunkTimings.ChunkMilliseconds) + 1e-9);

    /// <summary>Takes the single call slot, refusing a second concurrent call, and checks the session can still be used.</summary>
    private Call Enter()
    {
        if (Monitor.IsEntered(_calls))
        {
            throw new DuoConversationStateException(
                "A conversation call was made from inside a running one (a progress callback); wait for it to return.");
        }
        if (!Monitor.TryEnter(_calls))
        {
            throw new DuoConversationStateException("Another call on this conversation is running; a conversation takes one call at a time.");
        }
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_faulted)
            {
                throw new DuoConversationStateException(
                    "An earlier step of this conversation failed, so the Intent and the history may disagree; open a new one.");
            }
            if (_closed)
            {
                throw new DuoConversationStateException("The conversation has ended.");
            }
        }
        catch
        {
            Monitor.Exit(_calls);
            throw;
        }
        return new Call(_calls);
    }

    /// <inheritdoc/>
    /// <remarks>Waits for a call in flight, then releases every part inside the device slots, since the Realization frees what the shared pipeline
    /// placed.</remarks>
    public void Dispose()
    {
        if (Monitor.IsEntered(_calls))
        {
            throw new DuoConversationStateException("The conversation cannot be disposed from inside one of its own calls (a progress callback).");
        }
        lock (_calls)
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
            {
                return;
            }
            IDisposable? devices = null;
            try
            {
                devices = _acquireDevices?.Invoke(CancellationToken.None);
            }
            catch (Exception ex) when (ex is ObjectDisposedException or InvalidOperationException)
            {
                Logs.Warning($"[DuoConversation] The device slots could not be taken to release the conversation ({ex.Message}); releasing its parts "
                    + "without them.");
            }
            try
            {
                DisposeAll(_owned);
            }
            finally
            {
                devices?.Dispose();
            }
        }
    }

    /// <summary>Disposes every part even when one throws, and logs the failures together: a release failure must not hide the error that made the
    /// caller release, nor leave the later parts held.</summary>
    private static void DisposeAll(IReadOnlyList<IDisposable> owned)
    {
        List<Exception> errors = [];
        foreach (IDisposable item in owned)
        {
            try
            {
                item.Dispose();
            }
            // Any failure is collected: stopping here would leak every part after it.
            catch (Exception ex)
            {
                errors.Add(ex);
            }
        }
        if (errors.Count > 0)
        {
            Logs.Error($"[DuoConversation] {errors.Count} part(s) did not release cleanly.", new AggregateException(errors));
        }
    }

    /// <summary>A turn ready for the Intent: words with times relative to its start, its chunk count and each chunk's recognition time.</summary>
    private sealed record PreparedTurn(int StartChunk, string Text, DuoAlignedItem[] Items, int Chunks, double[] Recognition);

    /// <summary>The open Intent request: where it began, its user-input chunk count and each chunk's recognition time.</summary>
    private sealed record Request(int Start, int Inputs, double[] Recognition)
    {
        /// <summary>True once the request is past the user's input, in the reply.</summary>
        public bool PastInput(int next) => next - Start >= Inputs;
    }

    /// <summary>A turn's Intent request, ready to begin at chunk <c>At</c>.</summary>
    private sealed record Built(DuoIntentRequest Request, int At, int Count, double[] Recognition);

    /// <summary>The held call slot.</summary>
    private readonly struct Call(object gate) : IDisposable
    {
        public void Dispose() => Monitor.Exit(gate);
    }

    /// <summary>An Intent decision whose block has not committed yet.</summary>
    private sealed record Pending(DuoIntentChunk Chunk, bool Interrupted, double RecognitionMilliseconds, double IntentMilliseconds,
        double EarlierMilliseconds);
}
