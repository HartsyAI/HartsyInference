using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Typed video-generation surface: returns the decoded frames together with the soundtrack that belongs with them.</summary>
public interface IVideoService
{
    /// <summary>Generate a joint 25 fps clip with the experimental local MAGI-2 W4A8 pipeline. Progress counts completed steps.</summary>
    Task<VideoGenerationResult> GenerateMagi2Async(Magi2Request request, IProgress<int>? progress = null, CancellationToken cancel = default) =>
        throw new NotSupportedException("This service does not support MAGI-2.");

    /// <summary>Generates a video for <paramref name="request"/>, including any audio the model produced or the request supplied for mux.</summary>
    Task<VideoGenerationResult> GenerateAsync(ModelSpec spec, VideoRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default);

    /// <summary>Executes an already validated in-memory plan against the exact request instance that produced it.
    /// The native implementation uses this to ensure HTTP preflight, cache identity, construction, and execution
    /// share one immutable resolution. External implementations may fall back to their ordinary generation path.</summary>
    Task<VideoGenerationResult> GenerateAsync(VideoPlan plan, VideoRequest request,
        IProgress<StepPreview>? progress = null, CancellationToken cancel = default) =>
        GenerateAsync(plan.Model, request, progress, cancel);

    /// <summary>Edits part of the first attached video and returns a complete MP4 on the source timeline.</summary>
    /// <remarks>Start is inclusive and end is exclusive, both measured in seconds from the start of the source.</remarks>
    Task<VideoClip> EditAsync(ModelSpec spec, VideoRequest request, double startSeconds, double endSeconds,
        bool preserveAudio = true, IProgress<StepPreview>? progress = null, CancellationToken cancel = default) =>
        VideoRangeEditor.EditAsync(this, spec, request, new(startSeconds, endSeconds, preserveAudio), progress, cancel);

    /// <summary>Streams frames as they decode instead of buffering the whole clip (Tier 3.5) — lower peak memory and time-to-first-frame for the subset of requests this applies to. No audio and no trim/boomerang: those need the full clip (final frame count / random access), so only call this for a request with neither set; use <see cref="GenerateAsync"/> otherwise. Throws <see cref="NotSupportedException"/> if the resolved family/variant can't stream at all (check with a request shape it can actually serve, or catch and fall back to <see cref="GenerateAsync"/>).</summary>
    IAsyncEnumerable<VideoFrame> GenerateFramesAsync(ModelSpec spec, VideoRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default);
}
