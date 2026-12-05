using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>How a live Duo conversation is paced and cut into turns.</summary>
public sealed record DuoLiveOptions
{
    /// <summary>Most chunks of lead a client holds before playing: a chunk that is ready up to this many chunk lengths after its slot still
    /// arrives before it is due. 0 to 8.</summary>
    public int LeadChunks { get; init; } = 1;

    /// <summary>Finished chunks that may wait behind the one being paced out before the loop stops pulling new ones (back-pressure). 1 to 16.</summary>
    public int MaxAheadChunks { get; init; } = 2;

    /// <summary>Who ends a spoken turn.</summary>
    public DuoLiveTurnMode Turns { get; init; } = DuoLiveTurnMode.Vad;

    /// <summary>In <see cref="DuoLiveTurnMode.Vad"/>, the silence that ends a turn. 200 to 5,000 ms.</summary>
    public int VadSilenceMs { get; init; } = 600;

    /// <summary>Chunks the real-time flag is measured over. 2 to 256.</summary>
    public int RealTimeWindowChunks { get; init; } = 8;

    /// <summary>Default of <see cref="MaxPendingTurns"/>.</summary>
    public const int DefaultMaxPendingTurns = 4;

    /// <summary>Default of <see cref="MaxPendingSeconds"/>.</summary>
    public const double DefaultMaxPendingSeconds = 120;

    /// <summary>Default of <see cref="MicMarginSeconds"/>.</summary>
    public const double DefaultMicMarginSeconds = 3;

    /// <summary>Default of <see cref="DroppedTurnLimit"/>.</summary>
    public const int DefaultDroppedTurnLimit = 16;

    /// <summary>Closed turns (spoken or typed) that may wait for the conversation; a turn past this is dropped with a notice. 1 to 64.</summary>
    public int MaxPendingTurns { get; init; } = DefaultMaxPendingTurns;

    /// <summary>Seconds of spoken audio that may wait for the conversation; a turn that would pass it while others wait is dropped with a notice
    /// (a turn alone is bounded by the 600 s cut). 1 to 3,600.</summary>
    public double MaxPendingSeconds { get; init; } = DefaultMaxPendingSeconds;

    /// <summary>How far ahead of real time the microphone may run (counted from its first sample); audio past it is dropped with a notice.
    /// 0.5 to 60.</summary>
    public double MicMarginSeconds { get; init; } = DefaultMicMarginSeconds;

    /// <summary>Dropped turns in a row (no turn accepted between them) after which the session ends with <c>input_flood</c>. 1 to 1,000.</summary>
    public int DroppedTurnLimit { get; init; } = DefaultDroppedTurnLimit;

    /// <summary>Length of a chunk on the output clock; tests shorten it. Every other caller keeps the 0.708 s of the model.</summary>
    internal double ChunkMilliseconds { get; init; } = DuoChunkTimings.ChunkMilliseconds;

    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate()
    {
        if (LeadChunks is < 0 or > 8)
        {
            throw new ArgumentOutOfRangeException(nameof(LeadChunks), LeadChunks, "leadChunks is 0 to 8.");
        }
        if (MaxAheadChunks is < 1 or > 16)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxAheadChunks), MaxAheadChunks, "maxAheadChunks is 1 to 16.");
        }
        if (VadSilenceMs is < 200 or > 5000)
        {
            throw new ArgumentOutOfRangeException(nameof(VadSilenceMs), VadSilenceMs, "vadSilenceMs is 200 to 5000.");
        }
        if (RealTimeWindowChunks is < 2 or > 256)
        {
            throw new ArgumentOutOfRangeException(nameof(RealTimeWindowChunks), RealTimeWindowChunks, "realTimeWindowChunks is 2 to 256.");
        }
        if (MaxPendingTurns is < 1 or > 64)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxPendingTurns), MaxPendingTurns, "maxPendingTurns is 1 to 64.");
        }
        if (!(MaxPendingSeconds is >= 1 and <= 3600))
        {
            throw new ArgumentOutOfRangeException(nameof(MaxPendingSeconds), MaxPendingSeconds, "maxPendingSeconds is 1 to 3600.");
        }
        if (!(MicMarginSeconds is >= 0.5 and <= 60))
        {
            throw new ArgumentOutOfRangeException(nameof(MicMarginSeconds), MicMarginSeconds, "micMarginSeconds is 0.5 to 60.");
        }
        if (DroppedTurnLimit is < 1 or > 1000)
        {
            throw new ArgumentOutOfRangeException(nameof(DroppedTurnLimit), DroppedTurnLimit, "droppedTurnLimit is 1 to 1000.");
        }
    }
}

/// <summary>Where one chunk's media sits on the conversation's A/V clock: video frames at 24 fps and audio samples at 32 kHz, both counted from
/// the start of the conversation. A block's frames and samples cover the same 0.708 s, so the two streams stay in step by construction.</summary>
/// <param name="Block">The Realization block the media is (chunk k carries block k - 1).</param>
public sealed record DuoLiveClock(int Block, long FrameStart, int Frames, int Fps, long AudioStartSample, int AudioSamples, int SampleRate, int Channels);

/// <summary>When the pacer released a chunk, in milliseconds since the session started.</summary>
/// <param name="ReadyMs">When the loop finished it.</param>
/// <param name="SlotMs">The slot it was sent in on the output clock.</param>
/// <param name="DueMs">When a client holding <see cref="DuoLiveOptions.LeadChunks"/> needed it.</param>
/// <param name="Late">Ready after <paramref name="DueMs"/>.</param>
/// <param name="Rebased">A stall: the output clock restarted from this chunk.</param>
/// <param name="AfterIdle">The first chunk after the conversation waited for a turn; the clock restarted from it without counting it late.</param>
public sealed record DuoLivePacing(double ReadyMs, double SlotMs, double DueMs, bool Late, bool Rebased, bool AfterIdle);

/// <summary>One paced output of a live Duo conversation: a chunk the loop pulled, or the end's last block.</summary>
public sealed record DuoLiveChunk
{
    /// <summary>Position in the paced output, from 0.</summary>
    public required long Sequence { get; init; }

    /// <summary>The pulled chunk (decision, texts, timings), or null for the end's output.</summary>
    public required DuoConversationChunk? Chunk { get; init; }

    /// <summary>True for the last output, the block the decoders still held when the conversation ended.</summary>
    public required bool IsEnd { get; init; }

    /// <summary>The video blocks published with this output, RGB8.</summary>
    public required IReadOnlyList<DuoDecodedBlock> Video { get; init; }

    /// <summary>The published block's audio cut to its span of the clock, 32 kHz stereo, or null when none was published.</summary>
    public required AudioBuffer? Audio { get; init; }

    /// <summary>Where the media sits on the A/V clock, or null when this output carries none (chunk 0).</summary>
    public required DuoLiveClock? Clock { get; init; }

    /// <summary>Set by the pacer.</summary>
    public DuoLivePacing? Pacing { get; init; }
}

/// <summary>One stage's latency distribution, in milliseconds. Percentiles are bucket upper bounds (see
/// <see cref="Core.Numerics.LatencyHistogram"/>).</summary>
public sealed record DuoLiveStageStats(long Count, double MeanMs, double P50Ms, double P90Ms, double P99Ms, double MaxMs,
    IReadOnlyList<DuoLiveBucket> Buckets);

/// <summary>A histogram bucket: the samples up to <paramref name="UpToMs"/> (null: everything slower) and above the previous bound.</summary>
public readonly record struct DuoLiveBucket(double? UpToMs, long Count);

/// <summary>Whether this hardware holds real time for this conversation. Off until measured: <see cref="Capable"/> is true only when the 90th
/// percentile of the last <see cref="WindowChunks"/> chunks' raw end-to-end times (with the default window of 8, their largest) is at most a
/// chunk's length and none of them was late.</summary>
public sealed record DuoLiveRealTime(bool Capable, string Basis, int WindowChunks, int Measured, double? WindowP90EndToEndMs, int WindowLate);

/// <summary>What a live Duo conversation has done so far.</summary>
/// <param name="Chunks">Chunks pulled.</param>
/// <param name="Sent">Outputs released by the pacer.</param>
/// <param name="Turns">Turns pushed to the conversation.</param>
/// <param name="SkippedTurns">Turns the conversation skipped for having no usable word.</param>
/// <param name="RejectedTurns">Turns the conversation refused (logged).</param>
/// <param name="MediaSeconds">Media produced: chunks times the chunk length.</param>
/// <param name="BusySeconds">Wall time spent producing (pushing and pulling), not counting waits for a turn or for the client.</param>
/// <param name="IdleSeconds">Wall time the loop waited for a turn.</param>
/// <param name="ChunksPerSecond">The realised cadence: chunks per second of producing.</param>
/// <param name="RealTimeChunksPerSecond">The cadence real time needs (1 / 0.708 s).</param>
/// <param name="RealTimeFactor">Producing time over media time: 1 is real time, above 1 slower.</param>
/// <param name="Late">Outputs that were ready after a client with the lead needed them.</param>
/// <param name="Rebases">Stalls after which the output clock restarted.</param>
/// <param name="Queued">Finished chunks waiting to be paced out now.</param>
/// <param name="Stages">Latency per stage: recognition, intent, denoise, decode, pull (the whole pull), endToEnd, send (the encode and the client write),
/// lateness (ready time past the slot a client with the lead needed).</param>
/// <param name="MicSamples">Microphone samples received.</param>
/// <param name="MicSamplesIgnored">Microphone samples dropped because the conversation has no recogniser.</param>
/// <param name="CameraFramesIgnored">Camera frames received and not used (the Intent sees the open request's still).</param>
/// <param name="EndReason">Why the conversation ended (<c>context_limit</c>, <c>client</c>, <c>input_flood</c>), or null while it runs.</param>
/// <param name="DroppedTurns">Turns dropped because <see cref="DuoLiveOptions.MaxPendingTurns"/> or <see cref="DuoLiveOptions.MaxPendingSeconds"/>
/// were already waiting.</param>
/// <param name="PendingTurns">Closed turns waiting for the conversation now.</param>
/// <param name="MicSamplesDropped">Microphone samples dropped for arriving faster than real time plus <see cref="DuoLiveOptions.MicMarginSeconds"/>.</param>
public sealed record DuoLiveStats(long Chunks, long Sent, long Turns, int SkippedTurns, long RejectedTurns, double MediaSeconds, double BusySeconds,
    double IdleSeconds, double ChunksPerSecond, double RealTimeChunksPerSecond, double RealTimeFactor, long Late, long Rebases, int LeadChunks,
    int MaxAheadChunks, int Queued, DuoLiveRealTime RealTime, IReadOnlyDictionary<string, DuoLiveStageStats> Stages, long MicSamples,
    long MicSamplesIgnored, long CameraFramesIgnored, string? EndReason, long DroppedTurns, int PendingTurns, long MicSamplesDropped);
