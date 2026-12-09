namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>Where one chunk's wall time went, in milliseconds. <see cref="RecognitionMilliseconds"/> is the recogniser's step for the user audio
/// of this chunk (zero for text and silence); it ran when the turn was pushed. <see cref="WallMilliseconds"/> is the pull that produced the chunk
/// (Intent, denoise and decode with their overheads), so recognition plus wall is the chunk's end-to-end time.</summary>
public readonly record struct DuoChunkTimings(double RecognitionMilliseconds, double IntentMilliseconds, double DenoiseMilliseconds,
    double DecodeMilliseconds, double WallMilliseconds)
{
    /// <summary>The 0.708 s a chunk lasts: 17 frames at 24 fps.</summary>
    public const double ChunkMilliseconds = 17_000.0 / 24;

    /// <summary>End-to-end time of the chunk: its recognition step and its pull.</summary>
    public double EndToEndMilliseconds => RecognitionMilliseconds + WallMilliseconds;

    /// <summary>End-to-end time over the chunk's own length: 1 is real time, above 1 is slower.</summary>
    public double RealTimeFactor => EndToEndMilliseconds / ChunkMilliseconds;
}
