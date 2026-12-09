using HartsyInference.Diffusion.Models.Denoisers;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Splits a duration longer than one MiniMax-H3 generation into chained generations that each re-denoise
/// only their own new frames. Every length lands on H3's <c>17k+5</c> grid, so a protected head always covers whole
/// latent tokens rather than ending inside one.</summary>
public static class MiniMaxH3ChainPlanner
{
    /// <summary>Default frames carried into the next segment; the smallest grid run that is more than a still.</summary>
    public const int DefaultContextFrames = 39;

    /// <summary>One generation in the chain.</summary>
    /// <param name="FrameCount">Aligned frames this generation produces, protected head included.</param>
    /// <param name="ContextFrames">Leading frames copied from the previous segment and held fixed; zero for the first.</param>
    public readonly record struct Segment(
        int Index, int FrameCount, int ContextFrames, int ContextLatentFrames, int ContextAudioLatentFrames)
    {
        /// <summary>Frames this segment contributes to the assembled output; the protected head is context, not output.</summary>
        public int NewFrames => FrameCount - ContextFrames;
    }

    /// <summary>Shortest segment limit a chain accepts: the first whose <see cref="EffectiveSegmentFrames"/> (73) is
    /// longer than the shortest valid context (39); every limit from 22 to 72 has an effective length of 39 or less.</summary>
    public const int MinSegmentFrames = 73;

    private const int TwoGridSteps = 5 + 17;

    /// <summary>Splits <paramref name="targetFrames"/> into chained segments; a target that already fits one
    /// generation returns a single segment.</summary>
    /// <remarks>Every non-final segment takes <see cref="EffectiveSegmentFrames"/>, so the audio it hands on covers
    /// its frames. The final segment keeps the aligned remainder up to the limit itself.</remarks>
    /// <param name="contextFrames">Frames carried between segments; must pass <see cref="ValidateContextGrid"/>.</param>
    public static IReadOnlyList<Segment> Plan(int targetFrames,
        int contextFrames = DefaultContextFrames,
        int maxSegmentFrames = MiniMaxH3Geometry.TrainedFrameEnvelope)
    {
        if (targetFrames < 5)
        {
            throw new ArgumentOutOfRangeException(nameof(targetFrames), targetFrames,
                "A MiniMax-H3 chain needs at least 5 frames.");
        }
        if (ValidateSegmentLimit(maxSegmentFrames) is { } limitIssue)
        {
            throw new ArgumentOutOfRangeException(nameof(maxSegmentFrames), maxSegmentFrames, limitIssue);
        }
        if ((ValidateContextGrid(contextFrames) ?? ValidateContextFitsSegment(contextFrames, maxSegmentFrames))
            is { } issue)
        {
            throw new ArgumentOutOfRangeException(nameof(contextFrames), contextFrames, issue);
        }
        int capped = MiniMaxH3Geometry.SnapFrameCountDown(maxSegmentFrames);
        int full = EffectiveSegmentFrames(maxSegmentFrames);

        List<Segment> segments = [];
        int aligned = MiniMaxH3Geometry.AlignFrameCount(targetFrames);
        int first = aligned <= capped ? aligned : full;
        segments.Add(new Segment(0, first, 0, 0, 0));
        int produced = first;

        while (produced < targetFrames)
        {
            int wanted = MiniMaxH3Geometry.AlignFrameCount(targetFrames - produced + contextFrames);
            int frameCount = wanted <= capped ? wanted : full;
            segments.Add(new Segment(segments.Count, frameCount, contextFrames,
                MiniMaxH3Geometry.VideoLatentFrames(contextFrames),
                MiniMaxH3Geometry.AudioLatentFrames(contextFrames)));
            produced += frameCount - contextFrames;
        }
        return segments;
    }

    /// <summary>Why <paramref name="contextFrames"/> cannot be a chain context on any segment length, or null when it
    /// can: at least 5 frames, on the <c>17k+5</c> grid, and a whole number of 40 Hz audio rows.</summary>
    public static string? ValidateContextGrid(int contextFrames)
    {
        // 40 Hz audio rows against 24 fps video: only a context that is a whole number of BOTH lands the audio join
        // on a row boundary. Off it, the protected rows span a different stretch of time than the carried frames do.
        if (contextFrames < 5 || contextFrames % 17 != 5
            || MiniMaxH3Geometry.AudioLatentFrames(contextFrames) * MiniMaxH3Geometry.Fps
                != contextFrames * MiniMaxH3Geometry.AudioLatentFps)
        {
            return $"MiniMax-H3 chain context of {contextFrames} frames must be on the 17k+5 grid and cover whole "
                + "40 Hz audio rows, so the protected head ends on both a latent token and an audio row; "
                + "use 39, 90, 141, … (every third grid length).";
        }
        return null;
    }

    /// <summary>Why a chain cannot run on segments limited to <paramref name="segmentLimit"/> with any context, or
    /// null when it can (at least <see cref="MinSegmentFrames"/>).</summary>
    public static string? ValidateSegmentLimit(int segmentLimit)
    {
        if (segmentLimit < MinSegmentFrames)
        {
            return $"A MiniMax-H3 chain segment of {segmentLimit} frames cannot hold the shortest context (39 frames; "
                + $"contexts are 39, 90, 141, …) and new frames; use a segment length of at least {MinSegmentFrames}.";
        }
        return null;
    }

    /// <summary>Why <paramref name="contextFrames"/> leaves no new frames in a chain whose segments are limited to
    /// <paramref name="segmentLimit"/>, or null when it fits. Assumes <see cref="ValidateContextGrid"/> passed.</summary>
    public static string? ValidateContextFitsSegment(int contextFrames, int segmentLimit)
    {
        if (ValidateSegmentLimit(segmentLimit) is { } limitIssue)
        {
            return limitIssue;
        }
        int full = EffectiveSegmentFrames(segmentLimit);
        if (contextFrames >= full)
        {
            return $"MiniMax-H3 chain context of {contextFrames} frames leaves no new frames inside a {full}-frame "
                + $"segment (segment length {segmentLimit}); use a shorter context from 39, 90, 141, … or a longer "
                + "segment length.";
        }
        return null;
    }

    /// <summary>Length of every non-final segment: the longest grid length at or under <paramref name="segmentLimit"/>
    /// whose audio rows cover its frames. A shorter track would carry a gap of silence into the next segment's
    /// locked head.</summary>
    public static int EffectiveSegmentFrames(int segmentLimit)
    {
        if (segmentLimit < TwoGridSteps)
        {
            throw new ArgumentOutOfRangeException(nameof(segmentLimit), segmentLimit,
                "A MiniMax-H3 segment length must hold at least two grid steps.");
        }
        int frames = MiniMaxH3Geometry.SnapFrameCountDown(segmentLimit);
        // A grid step of 17 moves the length to the next residue mod 3, so one step down always clears a deficit.
        return HasAudioDeficit(frames) ? frames - 17 : frames;
    }

    /// <summary>Whether <paramref name="frames"/>' audio rows end before its video does (the 17k+5 lengths with
    /// k ≡ 0 mod 3: 5, 56, 107, …), leaving the decoded track up to 267 samples short at 32 kHz.</summary>
    public static bool HasAudioDeficit(int frames) =>
        MiniMaxH3Geometry.AudioLatentFrames(frames) * MiniMaxH3Geometry.Fps < frames * MiniMaxH3Geometry.AudioLatentFps;

    /// <summary>Frames the assembled output carries once every segment's protected head is dropped.</summary>
    public static int TotalFrames(IReadOnlyList<Segment> segments)
    {
        ArgumentNullException.ThrowIfNull(segments);
        int total = 0;
        foreach (Segment segment in segments)
        {
            total += segment.NewFrames;
        }
        return total;
    }

    /// <summary>One mask value per video latent token: zero over the protected head, one after.</summary>
    public static float[] VideoMaskFrameValues(in Segment segment)
    {
        int latentT = MiniMaxH3Geometry.VideoLatentFrames(segment.FrameCount);
        if (segment.ContextLatentFrames > latentT)
        {
            throw new ArgumentOutOfRangeException(nameof(segment), segment.ContextLatentFrames,
                $"Protected head of {segment.ContextLatentFrames} latent frames exceeds the segment's {latentT}.");
        }
        float[] values = new float[latentT];
        values.AsSpan(segment.ContextLatentFrames).Fill(1f);
        return values;
    }

    /// <summary>Audio latent rows the mask ramps over instead of stepping, at the end of the protected head. A hard
    /// edge leaves the latent itself discontinuous where preserved rows meet freshly denoised ones, and the audio VAE
    /// renders that step as an impulse — the pop ComfyUI's <c>audio_feather_ticks</c> exists to remove. Video takes no
    /// feather: a frame boundary carries no phase, so only the soundtrack hears the edge.</summary>
    public const int AudioFeatherRows = 3;

    /// <summary>One mask value per 40 Hz audio latent row: zero over the protected head, one after, raised-cosine
    /// across <see cref="AudioFeatherRows"/> rows at the join.</summary>
    public static float[] AudioMaskValues(in Segment segment)
    {
        int audioT = MiniMaxH3Geometry.AudioLatentFrames(segment.FrameCount);
        if (segment.ContextAudioLatentFrames > audioT)
        {
            throw new ArgumentOutOfRangeException(nameof(segment), segment.ContextAudioLatentFrames,
                $"Protected head of {segment.ContextAudioLatentFrames} audio rows exceeds the segment's {audioT}.");
        }
        float[] values = new float[audioT];
        values.AsSpan(segment.ContextAudioLatentFrames).Fill(1f);
        if (segment.ContextAudioLatentFrames == 0)
        {
            return values;
        }
        int feather = Math.Min(AudioFeatherRows, segment.ContextAudioLatentFrames);
        int hard = segment.ContextAudioLatentFrames - feather;
        for (int i = 1; i <= feather; i++)
        {
            values[hard + i - 1] = (float)(0.5 - 0.5 * Math.Cos(Math.PI * i / feather));
        }
        return values;
    }
}
