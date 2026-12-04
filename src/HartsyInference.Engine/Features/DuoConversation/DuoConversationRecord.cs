namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>What <see cref="DuoConversationRecorder.Run"/> wrote: the folder, the muxed video (null when ffmpeg did not produce one), the chunk and
/// frame counts, whether the chunk cap stopped it, why the conversation ended (null when it was waiting), and every chunk's timings.</summary>
public sealed record DuoConversationRecord(string Directory, string? Mp4Path, int Chunks, int Frames, int Width, int Height, bool Capped,
    string? EndReason, IReadOnlyList<DuoChunkTimings> Timings)
{
    /// <summary>True when the run was cancelled; what ran before is written.</summary>
    public bool Cancelled { get; init; }

    /// <summary>The mean end-to-end time over the chunk length; 0 when nothing ran.</summary>
    public double MeanRealTimeFactor => Timings.Count == 0 ? 0 : Timings.Average(t => t.RealTimeFactor);

    /// <summary>The slowest chunk's end-to-end time over the chunk length.</summary>
    public double WorstRealTimeFactor => Timings.Count == 0 ? 0 : Timings.Max(t => t.RealTimeFactor);
}
