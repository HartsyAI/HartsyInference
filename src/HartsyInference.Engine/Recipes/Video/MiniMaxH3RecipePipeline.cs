using System.Runtime.InteropServices;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Diagnostics;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Vision;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Video.Encoding;
using HartsyInference.Video.Pipelines;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>A constructed MiniMax-H3 pipeline driven from the native <see cref="VideoRequest"/>. H3 emits a stereo soundtrack with every clip, so the result carries both streams.</summary>
public sealed unsafe class MiniMaxH3RecipePipeline : IVideoRecipePipeline
{
    /// <summary>Reference caps the model was trained under. A reference video's own soundtrack is capped separately from the standalone clips, as the reference node does, so both lists may carry three.</summary>
    private const int MaxReferenceImages = 9, MaxReferenceAudios = 3, MaxReferenceVideos = 3;

    /// <summary>Pixels per latent cell on H/W; a reference block's grid is stated in latent cells.</summary>
    internal const int VaeSpatialRatio = 16;

    private readonly MiniMaxH3Pipeline _pipeline;
    private readonly MiniMaxH3Config _config;
    private readonly IBackend _backend;
    /// <summary>Where the Qwen3-VL encode runs; equal to <see cref="_backend"/> unless placement moved it.</summary>
    private readonly IBackend _textEncoderBackend;
    /// <summary>Where every VAE ENCODE runs (keyframes, references). The decodes are the pipeline's own <c>VaeBackend</c>, set from the same placement so both halves of the VAE land on one device.</summary>
    private readonly IBackend _vaeBackend;
    private readonly MiniMaxH3TextEncoder _textEncoder;
    private readonly Qwen2Tokenizer _tokenizer;
    private readonly List<IDisposable> _loaders;
    private readonly MiniMaxH3VideoVaeEncoder? _videoVaeEncoder;
    private readonly MiniMaxH3AudioVaeEncoder? _audioVaeEncoder;
    private readonly MergedLoraStack? _loraStack;
    private readonly MergedLoraStack? _pddLoraStack;
    private readonly bool _supportsHybridConditioning;
    private readonly IReadOnlyDictionary<string, int> _funControlModelIndices;
    private int _disposed;

    /// <summary>Takes ownership of the pipeline, the pre-encoded conditioning, and every loader backing the weights. The encoders are null for decode-only VAEs, which disables keyframe and reference conditioning respectively.</summary>
    public MiniMaxH3RecipePipeline(IBackend backend, MiniMaxH3Pipeline pipeline, MiniMaxH3Config config,
        MiniMaxH3TextEncoder textEncoder, Qwen2Tokenizer tokenizer, List<IDisposable> loaders,
        MiniMaxH3VideoVaeEncoder? videoVaeEncoder = null, MiniMaxH3AudioVaeEncoder? audioVaeEncoder = null,
        MergedLoraStack? loraStack = null, IBackend? textEncoderBackend = null, IBackend? vaeBackend = null)
        : this(backend, pipeline, config, textEncoder, tokenizer, loaders, false,
            videoVaeEncoder, audioVaeEncoder, loraStack, textEncoderBackend, vaeBackend, null, null)
    {
    }

    /// <summary>Takes ownership of all model components while explicitly binding whether their detected profile can combine guide and reference conditioning.</summary>
    internal MiniMaxH3RecipePipeline(IBackend backend, MiniMaxH3Pipeline pipeline, MiniMaxH3Config config,
        MiniMaxH3TextEncoder textEncoder, Qwen2Tokenizer tokenizer, List<IDisposable> loaders,
        bool supportsHybridConditioning, MiniMaxH3VideoVaeEncoder? videoVaeEncoder = null,
        MiniMaxH3AudioVaeEncoder? audioVaeEncoder = null, MergedLoraStack? loraStack = null,
        IBackend? textEncoderBackend = null, IBackend? vaeBackend = null, MergedLoraStack? pddLoraStack = null,
        IReadOnlyDictionary<string, int>? funControlModelIndices = null)
    {
        _backend = backend;
        _textEncoderBackend = textEncoderBackend ?? backend;
        _vaeBackend = vaeBackend ?? backend;
        _pipeline = pipeline;
        _config = config;
        _textEncoder = textEncoder;
        _tokenizer = tokenizer;
        _loaders = loaders;
        _videoVaeEncoder = videoVaeEncoder;
        _audioVaeEncoder = audioVaeEncoder;
        _loraStack = loraStack;
        _pddLoraStack = pddLoraStack;
        _supportsHybridConditioning = supportsHybridConditioning;
        _funControlModelIndices = funControlModelIndices is null
            ? new Dictionary<string, int>(VideoArtifactPath.Comparer)
            : new Dictionary<string, int>(funControlModelIndices, VideoArtifactPath.Comparer);
    }

    /// <summary>Whether each generation and chain segment logs its stage times (<see cref="MiniMaxH3StageClock"/>). Null
    /// (the default) follows <c>diagnostics.stageProfile</c>, which is off by default: the clock's laps sync every device,
    /// so a default generation builds no clock and adds no sync. A test sets it either way.</summary>
    internal bool? StageTiming { get; init; }

    /// <summary>Whether this generation records stage times: <see cref="StageTiming"/>, else the stage-profile knob.</summary>
    private bool StageTimingOn => StageTiming ?? HartsyInference.Core.Configuration.EngineKnobs.StageProfile.Value;

    /// <summary>Whether a chain carries each segment's final video latents into the next segment's head instead of
    /// re-encoding the decoded tail. Null (the default) follows <c>numerics.h3ChainCarryLatents</c>, off by default. A test
    /// sets it either way.</summary>
    internal bool? ChainCarryLatents { get; init; }

    private bool ChainCarryLatentsOn =>
        ChainCarryLatents ?? HartsyInference.Core.Configuration.EngineKnobs.H3ChainCarryLatents.Value;

    /// <summary>Sees each video mask source's rows before they are padded to the target, encoded or carried (a test seam;
    /// the rows are borrowed for the call).</summary>
    internal Action<Tensor>? VideoSourceSink { get; init; }

    /// <summary>Receives every stage line as well as the log (a test seam).</summary>
    internal Action<string>? StageSink { get; init; }

    /// <summary>Test seam: preloads every text-encoder weight, the host-only embedding table and an unused vision tower
    /// included, as before the device set existed, so a test can compare the two.</summary>
    internal bool LegacyTextEncoderPreload { get; init; }

    /// <summary>Test seam: false restores the per-segment text encode, where a chain's later segments encode their own
    /// presentations, so a test can compare the two. On by default (<see cref="GenerateChain"/>).</summary>
    internal bool ChainPromptLookahead { get; init; } = true;

    private int _textEncodes;

    /// <summary>Text-encoder runs this pipeline has made (cache misses, including encodes run ahead), for tests.</summary>
    internal int TextEncodes => Volatile.Read(ref _textEncodes);

    /// <summary>Tier 3.8's <c>&lt;refcrop:&gt;</c> backend — a pipeline-owned cache (mirrors <c>ImagesService</c>'s own <c>ClipSegSegmenter</c> instance) so a prompt with no <c>&lt;refcrop:&gt;</c> tags never loads it.</summary>
    private readonly ClipSegSegmenter _clipSeg = new();

    /// <summary>Recent text-encoder states by presentation, vision inputs and knob profile: a repeated request or chain
    /// segment reuses them and skips the encoder, including its weight upload. Managed arrays only, so it needs no disposal.</summary>
    private readonly PromptEncodingCache _promptCache =
        new(PromptEncodingCache.DefaultMaxEntries, PromptEncodingCache.DefaultMaxBytes);

    /// <summary>One merged visual/audio guide after its signed anchor and both VAE streams have been resolved.</summary>
    private sealed record Keyframe
    {
        public required int FrameIndex { get; init; }
        public Tensor? VideoRows { get; init; }
        public Tensor? AudioRows { get; init; }
        public int VideoLatentFrames { get; init; }
        public int AudioLatentFrames { get; init; }

        /// <summary>Legacy start/end guides keep their existing Qwen vision presentation. Arbitrary guides are
        /// already represented by packed condition rows and therefore leave this null.</summary>
        public Tensor? VisionRgb { get; init; }

        public int VisionTokens { get; init; }
    }

    /// <summary>Canonical guide media before VAE encoding. Legacy and arbitrary inputs have already been merged.</summary>
    internal sealed record PreparedGuide
    {
        public required int FrameIndex { get; init; }
        public IReadOnlyList<byte[]>? VisualFrames { get; init; }
        public AudioClip? Audio { get; init; }
        public bool PresentToVisionEncoder { get; init; }
    }

    private sealed class GuideBuilder
    {
        public required int FrameIndex { get; init; }
        public IReadOnlyList<byte[]>? VisualFrames { get; set; }
        public AudioClip? Audio { get; set; }
        public bool PresentToVisionEncoder { get; set; }
    }

    private sealed record PreparedDenoiseMasks : IDisposable
    {
        public float[]? VideoRows { get; init; }
        public float[]? VideoFeatureValues { get; init; }
        public Tensor? VideoSourceRows { get; init; }
        public float[]? AudioRows { get; init; }
        public float[]? AudioFeatureRows { get; init; }
        public Tensor? AudioSourceRows { get; init; }

        public void Dispose()
        {
            VideoSourceRows?.Dispose();
            AudioSourceRows?.Dispose();
        }
    }

    /// <summary>Keeps each conditioning encoder resident from its first actual use through the complete conditioning
    /// phase, then releases it before the DiT is made resident.</summary>
    private sealed class ConditioningWeightResidency(MiniMaxH3RecipePipeline owner, MiniMaxH3StageClock? stages)
        : IDisposable
    {
        public MiniMaxH3StageClock? Stages => stages;

        private bool _videoLoaded;
        private bool _audioLoaded;

        /// <summary>Uploads the video encoder at most once for this generation.</summary>
        public void EnsureVideo()
        {
            if (_videoLoaded)
            {
                return;
            }
            MiniMaxH3VideoVaeEncoder encoder = owner._videoVaeEncoder
                ?? throw new InvalidOperationException(
                    "MiniMax-H3 visual conditioning requires a video VAE that carries its encoder half.");
            owner._vaeBackend.PreloadWeights(encoder.EnumerateWeights());
            _videoLoaded = true;
            if (stages is not null)
            {
                stages.Lap("video encoder upload");
                stages.Note($"video encoder {MiniMaxH3StageClock.Megabytes(encoder.EnumerateWeights())}");
            }
        }

        /// <summary>Uploads the audio encoder at most once for this generation.</summary>
        public void EnsureAudio()
        {
            if (_audioLoaded)
            {
                return;
            }
            MiniMaxH3AudioVaeEncoder encoder = owner._audioVaeEncoder
                ?? throw new InvalidOperationException(
                    "MiniMax-H3 audio conditioning requires an audio VAE that carries its encoder half.");
            owner._vaeBackend.PreloadWeights(encoder.EnumerateWeights());
            _audioLoaded = true;
            if (stages is not null)
            {
                stages.Lap("audio encoder upload");
                stages.Note($"audio encoder {MiniMaxH3StageClock.Megabytes(encoder.EnumerateWeights())}");
            }
        }

        public void Dispose()
        {
            if (_audioLoaded)
            {
                owner.ReleaseComponentWeights(owner._vaeBackend, owner._audioVaeEncoder!.EnumerateWeights());
            }
            if (_videoLoaded)
            {
                owner.ReleaseComponentWeights(owner._vaeBackend, owner._videoVaeEncoder!.EnumerateWeights());
            }
        }
    }

    /// <summary>One ref2va reference resolved for both paths. The rows land in the stream its block kind names, so the order these are produced in has to match the order the packed layout emits their segments. A soundtracked video carries two conditions — its <c>&lt;Audio j&gt;</c> label then its <c>&lt;Video k&gt;</c> — behind one block.</summary>
    private sealed record Reference(MiniMaxH3RefBlock Block, IReadOnlyList<MiniMaxH3TextEncoding.Condition> Conditions)
    {
        public Tensor? VideoRows { get; init; }
        public Tensor? AudioRows { get; init; }

        /// <summary>What the vision tower presents, one entry per spliced block: a <c>[3, H, W]</c> still for an image or a <c>[2, 3, H, W]</c> frame stack per video block. Empty for an audio reference, which is label-only.</summary>
        public IReadOnlyList<Tensor> Rgb { get; init; } = [];
    }

    /// <summary>A reference clip decoded, truncated onto the frame grid, and resized onto its canvas — everything both encode passes need, resolved before either VAE is made resident.</summary>
    private sealed record PreparedVideo(IReadOnlyList<byte[]> Frames, int Width, int Height, AudioClip? Soundtrack);

    /// <inheritdoc/>
    /// <remarks>A cancel surfaces as <see cref="OperationCanceledException"/> once every exit path has released what the
    /// request held (a chain's residency included) and the devices have finished the work it enqueued.</remarks>
    public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings,
        IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        try
        {
            return GenerateCore(request, settings, progress, cancel);
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
            SyncAfterCancel();
            Logs.Info("[MiniMaxH3RecipePipeline] Generation cancelled; its device work has finished and the request's "
                + "tensors and chain residency are released. The loaded model stays as after a completed request.");
            throw;
        }
    }

    /// <summary>Waits for each device this pipeline uses, so a cancelled request's queued work is done before it is
    /// reported. Best effort: a failure here is logged and must not replace the cancellation.</summary>
    private void SyncAfterCancel()
    {
        List<IBackend> synced = new List<IBackend>(4);
        foreach (IBackend? backend in (IBackend?[])[_backend, _pipeline.DitShardBackend, _vaeBackend, _textEncoderBackend])
        {
            if (backend is null || synced.Exists(seen => ReferenceEquals(seen, backend)))
            {
                continue;
            }
            synced.Add(backend);
            try
            {
                backend.Sync();
            }
            catch (Exception ex)
            {
                Logs.Warning($"[MiniMaxH3RecipePipeline] A device sync after the cancel failed: {ex.Message}");
            }
        }
    }

    private VideoGenerationResult GenerateCore(VideoRequest request, VideoEffectiveSettings settings,
        IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        // H3's canonical joint solver is Euler over its native "normal" schedule. One DiT forward returns BOTH
        // stream velocities, and they are integrated over different deltas — video over -dSigma, audio over -dSigma
        // scaled by the schedule map's derivative — whereas ISampler.Step advances a single latent per evaluation.
        // Accept the canonical names that profile planning materializes, but refuse every alternative rather than
        // silently substituting it. Splitting an alternative solver into two samplers would double the forwards.
        if (!IsCanonicalSamplingSelection(request.Sampler, "euler")
            || !IsCanonicalSamplingSelection(request.Scheduler, "normal"))
        {
            throw new NotSupportedException(
                $"Sampler/schedule '{request.Sampler ?? request.Scheduler}' is not available on MiniMax-H3: one DiT "
                + "forward drives both the video and the audio latent on different schedules, which the single-latent "
                + "sampler seam cannot express. Use sampler 'euler' and schedule 'normal', or leave both unset.");
        }
        // Tier 3.8: <refcrop:N,query[,threshold]> auto-crops reference image N to a CLIPSeg-matched region before
        // it reaches EncodeReferences below. Must run before request.Prompt is read anywhere (line ~191's text
        // encode) — an un-stripped tag left in the prompt is exactly the base-prompt tag-leak class of bug Tier
        // 3.2 fixed. Identity path (same request instance) when the prompt carries no <refcrop:> tags at all.
        request = ReferenceCropResolver.Apply(request, _backend, _clipSeg, cancel);
        if (request.Fps is int requestedFps && requestedFps != MiniMaxH3Geometry.Fps)
        {
            // The model always denoises at MiniMaxH3Geometry.Fps — VideoService.GenerateAsync resolves the final
            // container fps as request.Fps ?? result.Fps ?? resolved.Fps, so a differing request value only changes
            // the muxed playback rate (slow/fast motion over the same generated frames), never the model's cadence.
            Logs.Warning($"[MiniMaxH3RecipePipeline] Requested fps {requestedFps} differs from H3's native "
                + $"{MiniMaxH3Geometry.Fps} — the video generates at {MiniMaxH3Geometry.Fps} fps and is muxed at "
                + $"{requestedFps} fps (slow/fast motion), not resampled.");
        }
        if (request.ChainTotalFrames is int chainTotal
            && chainTotal > settings.Frames)
        {
            return GenerateChain(request, settings, chainTotal, progress, cancel);
        }
        return GenerateOnce(ApplyDrivingAudio(request, settings.Frames), settings, progress, cancel);
    }

    /// <summary>Refuses what driving audio cannot run with, single or chained: a caller's own audio mask, which the
    /// driving mask would replace, and the timing edits that break lip sync. No-op without driving audio.</summary>
    internal static void RejectDrivingAudioConflicts(VideoRequest request)
    {
        if (request.VideoAudioReference is null)
        {
            return;
        }
        if (request.AudioDenoiseMask is not null)
        {
            throw new ArgumentException(
                "MiniMax-H3 driving audio builds its own audio mask; supplying both is ambiguous.", nameof(request));
        }
        RejectTimingEditsThatBreakLipSync(request);
    }

    /// <summary>Locks the audio stream to a supplied track so the video denoises against it instead of inventing its
    /// own soundtrack — H3 has no audio-driven mode, and its reference audio is a soft exhibit that the generated
    /// audio can drift away from. Built here rather than on the request for the same reason chaining builds its
    /// masks internally: the request-level mask surface carries its own release gate.</summary>
    private static VideoRequest ApplyDrivingAudio(VideoRequest request, int frames)
    {
        if (request.VideoAudioReference is null)
        {
            return request;
        }
        RejectDrivingAudioConflicts(request);
        // All-zero: every audio row is preserved from the track, so the source is the output and video follows it.
        float[] locked = new float[MiniMaxH3Geometry.AudioLatentFrames(frames)];
        Logs.Info($"[MiniMaxH3RecipePipeline] Driving audio: locking {locked.Length} audio latent rows to the "
            + "supplied track; video denoises against it.");
        return request with
        {
            AudioDenoiseMask = new AudioDenoiseMask
            {
                Values = locked,
                Rate = MiniMaxH3Geometry.AudioLatentFps,
                Source = request.VideoAudioReference,
            },
        };
    }

    /// <summary>The unconditional branch's text: no negative prompt encodes the empty string, the standard unconditional.</summary>
    internal static string NegativePromptText(string? negativePrompt) => negativePrompt ?? string.Empty;

    /// <summary>Refuses the output timing edits that would move the video relative to the track driving it.</summary>
    /// <remarks><para>Frame edits are applied to the frames only: <c>VideoRecipeUtils.ToVideoFrames</c> drops the
    /// leading frames and builds the boomerang, and a differing fps is muxed rather than resampled, while the
    /// soundtrack is only trimmed or padded at its end. Each of those therefore slides the picture against audio that
    /// did not move — a start trim offsets the whole clip, a boomerang leaves the reverse leg playing forward audio,
    /// and an fps override changes the video's speed and not the track's.</para>
    /// <para>Refusing rather than transforming the audio: lip sync is the entire point of driving audio, so a silent
    /// desync is the worst available outcome, and the transforms are not obviously wanted even when they are possible
    /// — reversed speech for a boomerang leg is not what anyone asked for. An end trim is allowed because the audio is
    /// trimmed at its end too, which leaves the start aligned.</para></remarks>
    internal static void RejectTimingEditsThatBreakLipSync(VideoRequest request)
    {
        if (request.TrimVideoStartFrames > 0)
        {
            throw new ArgumentException(
                $"MiniMax-H3 driving audio keeps the video locked to the supplied track, and trimming "
                + $"{request.TrimVideoStartFrames} frames from the start would shift the picture against audio that "
                + "does not move. Trim the track instead, or drop the start trim.", nameof(request));
        }
        if (request.VideoBoomerang)
        {
            throw new ArgumentException(
                "MiniMax-H3 driving audio keeps the video locked to the supplied track, and a boomerang plays the "
                + "frames back in reverse against a soundtrack that only runs forward. Drop the boomerang, or "
                + "generate without driving audio.", nameof(request));
        }
        if (request.Fps is int fps && fps != MiniMaxH3Geometry.Fps)
        {
            throw new ArgumentException(
                $"MiniMax-H3 driving audio keeps the video locked to the supplied track, and muxing at {fps} fps "
                + $"instead of the native {MiniMaxH3Geometry.Fps} changes the video's speed without changing the "
                + "track's. Leave fps unset, or generate without driving audio.", nameof(request));
        }
    }

    /// <summary>One segment: the whole single-generation path, from geometry snapping through VAE decode.</summary>
    /// <param name="residency">A chain's DiT residency; null for a single generation, which then runs exactly as before.</param>
    /// <param name="keepAfter">Whether a later segment follows, so the DiT may stay resident after this one.</param>
    /// <param name="latentCarry">A chain's latent carry (<c>numerics.h3ChainCarryLatents</c>): rows it holds replace the
    /// encode of this segment's carried head, and a non-final segment hands its own on. Null encodes the head as main does.</param>
    /// <param name="handsCarryOn">Whether a later segment follows, so this one's final latents go into
    /// <paramref name="latentCarry"/>.</param>
    /// <param name="nextEncodesVideo">Whether the next segment VAE-encodes video, so a kept DiT's reserve counts that encode.</param>
    /// <param name="laterSegments">On a chain's first segment, the later segments' requests as far as their text
    /// presentation goes (<see cref="SegmentBaseRequest"/>): their positives are encoded here, in this segment's encoder
    /// residency, so they hit the prompt cache. Null everywhere else.</param>
    private VideoGenerationResult GenerateOnce(VideoRequest request, VideoEffectiveSettings settings,
        IProgress<StepPreview>? progress, CancellationToken cancel, int stepOffset = 0, int? totalSteps = null,
        MiniMaxH3ChainResidency? residency = null, bool keepAfter = false, string stageLabel = "generation",
        MiniMaxH3ChainLatentCarry? latentCarry = null, bool handsCarryOn = false, bool nextEncodesVideo = true,
        IReadOnlyList<VideoRequest>? laterSegments = null)
    {
        MiniMaxH3StageClock? stages = StageTimingOn
            ? new MiniMaxH3StageClock(stageLabel, [_backend, _pipeline.DitShardBackend, _vaeBackend, _textEncoderBackend],
                StageSink)
            : null;
        int requestedFrames = settings.Frames;
        // H3's grids are coarse and non-obvious: frames snap to 17k+5, latent frames are NOT frames/4, and each pixel
        // axis rounds to 32 (a multiple of 16 alone leaves an odd latent axis and the 2x2 patchifier drops its last
        // row/column). Audio length follows the ALIGNED frame count so the two streams end together.
        int frames = MiniMaxH3Geometry.AlignFrameCount(requestedFrames);
        int requestedWidth = settings.Width;
        int requestedHeight = settings.Height;
        (int width, int height) = MiniMaxH3Geometry.ClampToMaxArea(requestedWidth, requestedHeight);
        if (frames != requestedFrames || width != requestedWidth || height != requestedHeight)
        {
            Logs.Info($"[MiniMaxH3RecipePipeline] Geometry snapped to H3's grid: "
                + $"{requestedWidth}x{requestedHeight}x{requestedFrames}f -> {width}x{height}x{frames}f.");
        }
        if ((long)requestedWidth * requestedHeight > MiniMaxH3Geometry.MaxPixels)
        {
            // Denoising above the trained area costs proportionally more compute for no quality gain, so the clamp
            // is a correctness fix rather than a memory one — the memory question is CheckVramFeasibility's.
            Logs.Warning($"[MiniMaxH3RecipePipeline] {requestedWidth}x{requestedHeight} is "
                + $"{(long)requestedWidth * requestedHeight / 1000}k pixels, above MiniMax-H3's trained area of "
                + $"{MiniMaxH3Geometry.MaxPixels / 1000}k — scaled to {width}x{height} preserving aspect.");
        }
        if (frames > MiniMaxH3Geometry.TrainedFrameEnvelope)
        {
            Logs.Warning($"[MiniMaxH3RecipePipeline] {frames} frames is "
                + $"{(double)frames / MiniMaxH3Geometry.Fps:F1} s, past MiniMax-H3's trained envelope of "
                + $"{MiniMaxH3Geometry.TrainedFrameEnvelope} frames (~{(double)MiniMaxH3Geometry.TrainedFrameEnvelope / MiniMaxH3Geometry.Fps:F0} s) "
                + "— generating anyway; motion coherence and audio sync may drift past that length.");
        }

        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel, stepOffset, totalSteps);

        List<Keyframe> keyframes = [];
        List<Reference> references = [];
        List<MiniMaxH3FunControlCondition> controls = [];
        try
        {
            // A DiT the previous segment kept must leave this segment's encodes the room they had before it was kept;
            // when the estimate is wrong anyway, the encode releases it and runs once more.
            bool legacyRefuses = false;
            int conditioningAttempts = 0;
            stages?.Lap("request setup");
            // Captured once: the rows this segment's head reads stay held until this segment hands its own on.
            MiniMaxH3ChainLatentCarry? headCarry = latentCarry is { HasRows: true } ? latentCarry : null;
            using PreparedDenoiseMasks denoiseMasks = ConditionBeside(residency,
                EstimateConditioningReserveBytes(width, height,
                    encodesVideo: SegmentEncodesVideo(request, headCarry is not null, isFinal: true)),
                () =>
                {
                    conditioningAttempts++;
                    stages?.Lap("room check");
                    legacyRefuses = CheckEarlyVramFeasibility(request, settings, width, height, frames, residency);
                    stages?.Lap("early vram check");
                    return PrepareConditioning(request, width, height, frames, cancel, controls, keyframes, references,
                        stages, headCarry);
                },
                () => DisposeConditioning(keyframes, references, controls));
            if (stages is not null)
            {
                stages.Lap("encoder release");
                if (conditioningAttempts > 1)
                {
                    stages.Note($"conditioning ran {conditioningAttempts} times (the kept DiT was released after an "
                        + "out-of-memory encode)");
                }
                if (residency is not null)
                {
                    stages.Note(residency.Kept ? "dit kept beside conditioning" : "no dit kept beside conditioning");
                }
            }
            if (keyframes.Count > 0 && references.Count > 0 && !_supportsHybridConditioning)
            {
                throw new ArgumentException(
                    "This MiniMax-H3 profile cannot combine start/end guides with reference inputs. Select a "
                    + "Hybrid-capable checkpoint profile to use both conditioning families together.");
            }

            List<Tensor> videoRowParts =
                [.. keyframes.Where(k => k.VideoRows is not null).Select(k => k.VideoRows!)];
            videoRowParts.AddRange(references.Where(r => r.VideoRows is not null).Select(r => r.VideoRows!));
            List<Tensor> audioRowParts =
                [.. keyframes.Where(k => k.AudioRows is not null).Select(k => k.AudioRows!)];
            audioRowParts.AddRange(references.Where(r => r.AudioRows is not null).Select(r => r.AudioRows!));
            Tensor? condVideoRows = videoRowParts.Count == 0 ? null : ConcatRows(videoRowParts);
            Tensor? condAudioRows = audioRowParts.Count == 0 ? null : ConcatRows(audioRowParts);
            try
            {
                stages?.Lap("conditioning rows");
                MiniMaxH3GenerationRequest inner = new MiniMaxH3GenerationRequest
                {
                    Width = width,
                    Height = height,
                    LatentFrames = MiniMaxH3Geometry.VideoLatentFrames(frames),
                    AudioLatentFrames = MiniMaxH3Geometry.AudioLatentFrames(frames),
                    Steps = settings.Steps,
                    Seed = (int)(RecipeRequestMapper.MapSeed(request.Seed) ?? 0),
                    SigmaShiftVideo = request.FlowShift ?? _config.SigmaShiftVideo,
                    SigmaShiftAudio = request.AudioFlowShift ?? _config.SigmaShiftAudio,
                    Sampler = request.Sampler ?? "euler",
                    CfgScale = settings.CfgScale,
                    HybridProfile = _supportsHybridConditioning,
                    Keyframes = keyframes.Count == 0 ? null
                        : keyframes.Select(k => new MiniMaxH3Keyframe
                        {
                            ResolvedFrameIndex = k.FrameIndex,
                            VideoLatentFrames = k.VideoLatentFrames,
                            AudioLatentFrames = k.AudioLatentFrames,
                        }).ToList(),
                    Refs = references.Count == 0 ? null : references.Select(r => r.Block).ToList(),
                    FrameCount = frames,
                    CondVideoRows = condVideoRows,
                    CondAudioRows = condAudioRows,
                    VideoDenoiseMaskRows = denoiseMasks.VideoRows,
                    VideoDenoiseFeatureMaskValues = denoiseMasks.VideoFeatureValues,
                    VideoDenoiseSourceRows = denoiseMasks.VideoSourceRows,
                    AudioDenoiseMaskRows = denoiseMasks.AudioRows,
                    AudioDenoiseFeatureMaskRows = denoiseMasks.AudioFeatureRows,
                    AudioDenoiseSourceRows = denoiseMasks.AudioSourceRows,
                    Controls = controls.Count == 0 ? null : controls,
                };

                // Both lists walk references in presentation order and flatten per reference; grouping by kind here
                // would silently pair the wrong vision block with the wrong label.
                List<MiniMaxH3TextEncoding.Condition> conditions =
                    [.. keyframes.Where(k => k.VisionRgb is not null).Select(k => ImageCondition(k.VisionTokens)),
                        .. references.SelectMany(r => r.Conditions)];
                List<Tensor> visionInputs =
                    [.. keyframes.Where(k => k.VisionRgb is not null).Select(k => k.VisionRgb!),
                        .. references.SelectMany(r => r.Rgb)];

                // Preload/free around the encode, as every other video recipe does: the encoder and the DiT cannot both
                // be device-resident on a 24 GB card. (This is hygiene, not the perf fix — measurement showed the
                // encoder's weights were never the thing occupying VRAM during denoise.)
                MiniMaxH3TextEncoder.Result? encoded = null;
                MiniMaxH3TextEncoder.Result? negative = null;
                MiniMaxH3Pipeline.Result result;
                try
                {
                    // Keyframes are presented to the vision tower exactly as reference images are — the reference
                    // labels them <Picture 1>/<Picture 2> ahead of the prompt — so the two conditioning paths agree.
                    // Guidance's unconditional branch: the negative prompt is plain text, no reference conditions.
                    // A later segment's negative is that same plain text, so only the positives are encoded ahead.
                    IReadOnlyList<LaterPresentation>? ahead = laterSegments is { Count: > 0 }
                        ? LaterSegmentPresentations(laterSegments, width, height, cancel) : null;
                    try
                    {
                        (encoded, negative) = EncodePrompts(request.Prompt, conditions, visionInputs,
                            inner.CfgScale != 1f ? NegativePromptText(request.NegativePrompt) : null, residency, cancel,
                            stages, ahead);
                    }
                    finally
                    {
                        DisposeLaterPresentations(ahead);
                    }
                    stages?.Lap("prompt cache");

                    int textLength = (int)encoded!.HiddenStates.Shape[0];
                    int? negativeTextLength = negative is null ? null : (int)negative.HiddenStates.Shape[0];
                    CheckExactVramFeasibility(inner, textLength, negativeTextLength, width, height, frames, legacyRefuses,
                        residency);
                    stages?.Lap("exact vram check");
                    if (residency is not null)
                    {
                        residency.Needs = SegmentNeeds(inner, textLength, negativeTextLength, keepAfter, residency,
                            nextEncodesVideo);
                        stages?.Lap("segment needs");
                    }
                    // A streamed DiT whose weights auto-promote to resident copies refills the card its activations
                    // need, with nothing to demote them on an allocation failure; Duo streams the same DiT this way.
                    using IDisposable? unpromoted = _pipeline.StreamTransformer
                        ? (KnobProfileScope.Current ?? KnobProfile.Create("minimax-h3")).With(EngineKnobs.NoAutopromote, true).Push()
                        : null;
                    // Only a segment another follows hands its latents on; the final one captures nothing.
                    result = _pipeline.Generate(encoded.HiddenStates, inner, encoded.TagRuns, bridge,
                        negative?.HiddenStates, negative?.TagRuns, residency, cancel, stages,
                        handsCarryOn ? latentCarry : null);
                }
                finally
                {
                    encoded?.HiddenStates.Dispose();
                    negative?.HiddenStates.Dispose();
                }
                VideoGenerationResult finished = Finish(result, request);
                if (stages is not null)
                {
                    stages.Lap("result");
                    stages.Flush("finish");
                }
                return finished;
            }
            finally
            {
                condVideoRows?.Dispose();
                condAudioRows?.Dispose();
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancel.IsCancellationRequested)
        {
            Logs.Error("[MiniMaxH3RecipePipeline] Generation failed.", ex);
            throw;
        }
        finally
        {
            DisposeConditioning(keyframes, references, controls);
            _pipeline.StreamTransformer = false;
        }
    }

    /// <summary>Runs a segment's conditioning, which may run beside a DiT the chain kept: first releases the DiT when
    /// <paramref name="reserve"/> does not fit beside it, then runs <paramref name="condition"/> through
    /// <see cref="MiniMaxH3ChainResidency.RunBeside{T}"/>, so an out-of-memory encode releases the DiT,
    /// <paramref name="reset"/> drops the failed attempt's partial results, and the encode runs once more. With no
    /// residency it is just <paramref name="condition"/>.</summary>
    internal static T ConditionBeside<T>(MiniMaxH3ChainResidency? residency, long reserve, Func<T> condition,
        Action reset)
    {
        residency?.EnsureRoom(reserve);
        return MiniMaxH3ChainResidency.RunBeside(residency, "conditioning encode", condition, reset);
    }

    /// <summary>Disposes and clears every encoded guide, reference and control, so a retried conditioning starts empty.</summary>
    private static void DisposeConditioning(List<Keyframe> keyframes, List<Reference> references,
        List<MiniMaxH3FunControlCondition> controls)
    {
        foreach (Keyframe k in keyframes)
        {
            k.VideoRows?.Dispose();
            k.AudioRows?.Dispose();
            k.VisionRgb?.Dispose();
        }
        foreach (Reference r in references)
        {
            DisposeReference(r);
        }
        foreach (MiniMaxH3FunControlCondition control in controls)
        {
            control.ControlRows.Dispose();
        }
        keyframes.Clear();
        references.Clear();
        controls.Clear();
    }

    private static bool IsCanonicalSamplingSelection(string? selection, string canonical)
    {
        return string.IsNullOrWhiteSpace(selection)
            || string.Equals(selection.Trim(), canonical, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Stage (a) of the VRAM pre-flight, before any conditioning is encoded. It refuses only a request the
    /// check before this pre-flight existed also refused — the target plus a fixed
    /// <see cref="MiniMaxH3SequenceBound.LegacyNonTargetAllowance"/>-row allowance — and even then only when the
    /// request's certain lower bound does not fit either (<see cref="MiniMaxH3SequenceBound.DecideEarly"/>). An upper
    /// bound from request metadata (<see cref="MiniMaxH3SequenceBound.Early"/>) that does not fit only warns.</summary>
    /// <returns>Whether the old allowance-based check refuses this request; <see cref="CheckExactVramFeasibility"/>
    /// may refuse only then.</returns>
    private bool CheckEarlyVramFeasibility(VideoRequest request, VideoEffectiveSettings settings, int width, int height,
        int frames, MiniMaxH3ChainResidency? residency)
    {
        bool kept = residency?.KeptResident == true;
        int target = MiniMaxH3SequenceBound.TargetRows(width, height, frames);
        MiniMaxH3SequenceBound.EarlyBound? bound = null;
        try
        {
            bound = MiniMaxH3SequenceBound.Early(request, width, height, frames, settings.CfgScale != 1f,
                (prompt, conditions) => MiniMaxH3TextEncoding.Build(_tokenizer, prompt, conditions).Length,
                _textEncoder.VisionTokenCount);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            // Conditioning validation owns these errors and reports them with their context; the bound only falls
            // back to the fixed allowance until then.
            Logs.Verbose($"[MiniMaxH3RecipePipeline] Early sequence bound unavailable ({ex.Message}); using the "
                + $"{MiniMaxH3SequenceBound.LegacyNonTargetAllowance}-row allowance.");
        }
        // One reading of free memory for the whole stage: the placement and every check below use it.
        long? free = PlaceDit(width, height, frames, bound?.UpperRows ?? target + MiniMaxH3SequenceBound.LegacyNonTargetAllowance,
            residency).Free;
        kept = residency?.KeptResident == true;
        MiniMaxH3SequenceBound.EarlyDecision decision = MiniMaxH3SequenceBound.DecideEarly(target, bound,
            seq => WorstShortfall(width, height, frames, seq, kept, free) is null);
        if (decision.Refuse)
        {
            CheckVramFeasibility(width, height, frames, decision.RefuseRows - target, kept, free);
        }
        int legacy = target + MiniMaxH3SequenceBound.LegacyNonTargetAllowance;
        if (!decision.LegacyRefuses && bound is not null && bound.UpperRows > legacy
            && WorstShortfall(width, height, frames, bound.UpperRows, kept, free) is Shortfall shortfall)
        {
            Logs.Warning($"[MiniMaxH3RecipePipeline] The packed sequence may reach {bound.UpperRows} rows once the "
                + "conditioning is encoded"
                + (bound.Certain ? "" : $" (assuming {string.Join("; ", bound.Assumptions)})")
                + $", which may not fit: {shortfall.Failure.Message} The exact length is measured after encoding.");
        }
        return decision.LegacyRefuses;
    }

    /// <summary>Stage (b) of the VRAM pre-flight, after conditioning and text encoding and before the DiT preloads.
    /// Measures the layout <see cref="MiniMaxH3Pipeline.Generate"/> builds (<see cref="MiniMaxH3Pipeline.PackedSequenceLength"/>).
    /// A length that does not fit refuses only when the old allowance-based check refused too
    /// (<see cref="MiniMaxH3SequenceBound.DecideExact"/>); otherwise it warns with the bytes needed and free and runs,
    /// because the pre-flight must never refuse a request the previous check let through.</summary>
    private void CheckExactVramFeasibility(MiniMaxH3GenerationRequest request, int textLength, int? negativeTextLength,
        int width, int height, int frames, bool legacyRefuses, MiniMaxH3ChainResidency? residency)
    {
        int seq = MiniMaxH3SequenceBound.Exact(request, textLength, negativeTextLength);
        // The placement's own shortfall at this length, from the same reading of free memory that decided it.
        (Shortfall? shortfall, long? free) = PlaceDit(width, height, frames, seq, residency);
        bool kept = residency?.KeptResident == true;
        int target = MiniMaxH3SequenceBound.TargetRows(width, height, frames);
        switch (MiniMaxH3SequenceBound.DecideExact(shortfall is null, legacyRefuses))
        {
            case MiniMaxH3SequenceBound.ExactAction.Proceed:
                Logs.Info($"[MiniMaxH3RecipePipeline] Packed sequence: {seq} rows.");
                break;
            case MiniMaxH3SequenceBound.ExactAction.Refuse:
                CheckVramFeasibility(width, height, frames, seq - target, kept, free);
                break;
            default:
                Logs.Warning($"[MiniMaxH3RecipePipeline] Packed sequence: {seq} rows, "
                    + $"{seq - target - MiniMaxH3SequenceBound.LegacyNonTargetAllowance} more than the pre-encoding "
                    + $"check allows for. At this length it may not fit: {shortfall!.Value.Failure.Message} Running "
                    + "anyway, because the pre-encoding check passed it; an out-of-memory error during denoising is "
                    + "likely.");
                break;
        }
    }

    /// <summary>The worst per-backend shortfall at one sequence length, with what the frame-count advice needs.</summary>
    private readonly record struct Shortfall(OutOfVramException Failure, long Budget, long Free, IBackend Backend);

    /// <summary>Refuses when the geometry's activation floor cannot fit even with the DiT streamed per-op and nothing else resident — turning the mid-generation OOM a 481-frame/1280x704 request hit into an immediate, actionable error instead. Chunking (<see cref="MiniMaxH3ChunkPolicy"/>) cannot rescue a request past this floor, so it is checked ahead of any allocation rather than left to surface as an <see cref="OutOfVramException"/> mid-denoise; see <see cref="MiniMaxH3ActivationEstimate"/> for what the floor accounts for. When DiT sharding is active, the shard backend runs the exact same full-sequence forward for its own block range (only the WEIGHT range splits, not the sequence), so it needs the identical floor and is checked too — a split that leaves the smaller card's share too thin would otherwise only surface as a mid-denoise OOM on that backend.</summary>
    /// <param name="nonTargetRows">Text, keyframe and reference rows; held fixed when naming a shorter clip.</param>
    /// <param name="kept">A chain kept the DiT resident from the previous segment (see <see cref="WorstShortfall"/>).</param>
    /// <param name="primaryFree">The primary backend's free memory as the placement read it; null reads it here.</param>
    private void CheckVramFeasibility(int width, int height, int frames, int nonTargetRows, bool kept, long? primaryFree = null)
    {
        int seq = SequenceLengthFor(width, height, frames, nonTargetRows);
        if (WorstShortfall(width, height, frames, seq, kept, primaryFree) is not Shortfall worst)
        {
            return;
        }
        // Name a length that WOULD work. "Lower the frame count" without a number leaves the user bisecting by
        // hand against a check that only answers yes/no.
        int feasible = LargestFeasibleFrameCount(width, height, frames, nonTargetRows, worst.Budget, worst.Backend,
            worst.Free);
        string advice = feasible > 0
            ? $" At {width}x{height} the longest clip that fits is {feasible} frames "
                + $"({(double)feasible / MiniMaxH3Geometry.Fps:F1} s)."
            : $" Not even the shortest clip fits at {width}x{height} — the resolution is the limit here, "
                + "not the length.";
        throw new OutOfVramException(worst.Failure.Message + advice);
    }

    /// <summary>Sets <see cref="MiniMaxH3Pipeline.StreamTransformer"/> for a packed sequence of <paramref name="seq"/> rows
    /// (<see cref="MiniMaxH3DitPlacement"/>). Sharded and too-large-to-preload DiTs keep the placement their route already has.
    /// When the VRAM policy forces streaming, a DiT a chain kept resident is released first, as
    /// <see cref="VramPlanner.ShouldDisplaceResident"/> asks of its callers. A resident plan the pre-flight's own reading
    /// then finds short streams instead (<see cref="MiniMaxH3DitPlacement.ShouldStreamAfterShortfall"/>).</summary>
    /// <returns>The shortfall of the final placement at <paramref name="seq"/> rows and the primary backend's free memory as
    /// read for it (after a pool trim, before a kept DiT is added back), for the caller's checks to reuse; a null free means
    /// the route did not decide here and the checks read their own.</returns>
    private (Shortfall? Shortfall, long? Free) PlaceDit(int width, int height, int frames, int seq,
        MiniMaxH3ChainResidency? residency)
    {
        _pipeline.StreamTransformer = false;
        if (_pipeline.DitShardBackend is not null || !_pipeline.CanPreloadTransformer)
        {
            return (WorstShortfall(width, height, frames, seq, residency?.KeptResident == true), null);
        }
        VramPlanner planner = new(_backend.StreamingCache, MiniMaxH3DitPlacement.ModelName, _backend);
        bool kept = residency?.KeptResident == true;
        if (planner.ShouldDisplaceResident(kept))
        {
            residency!.Release();
            kept = false;
        }
        _backend.TrimMemoryPool();
        (long measured, _) = _backend.GetVramInfo();
        // The free count the floor is sized against, as the pre-flight sizes it: with a kept DiT's resident bytes added back.
        long free = measured > 0 && kept ? measured + _pipeline.ResidentTransformerBytes(shard: false) : measured;
        (bool stream, _) = MiniMaxH3DitPlacement.Decide(planner, seq, _config, free, _pipeline.UsesSparseAttention,
            _pipeline.TransformerWeightBytes, kept, _backend);
        _pipeline.StreamTransformer = stream;
        Shortfall? shortfall = WorstShortfall(width, height, frames, seq, kept, measured);
        if (MiniMaxH3DitPlacement.ShouldStreamAfterShortfall(planner, stream, shortfall is not null, kept))
        {
            Logs.Info($"[MiniMaxH3RecipePipeline] {seq} rows: the resident plan is short at the pre-flight's reading of "
                + "free memory; streaming the DiT instead.");
            _pipeline.StreamTransformer = true;
            shortfall = WorstShortfall(width, height, frames, seq, kept, measured);
        }
        return (shortfall, measured);
    }

    /// <param name="kept">A chain kept the preloaded DiT, so free VRAM already excludes the weights that are on the device:
    /// exactly those are added back before the same subtraction, which charges them once and reads the free count the
    /// forward's chunk policy saw before a preload. Weights a preload left on the host are not credited.</param>
    /// <param name="primaryFree">The primary backend's free memory as already read for this decision; null reads it.</param>
    private Shortfall? WorstShortfall(int width, int height, int frames, int seq, bool kept, long? primaryFree = null)
    {
        // Every backend running block ranges needs the same per-block floor, so when sharding is on, BOTH have to
        // clear it. Report whichever is furthest short rather than whichever is checked first: the tightest one is
        // what the user actually has to fix, and on this box that is usually the smaller shard card.
        List<(IBackend Backend, string Label, long Weights)> stages =
            [(_backend, "primary", _pipeline.EstimateResidentWeightBytes())];
        if (_pipeline.DitShardBackend is not null)
        {
            stages.Add((_pipeline.DitShardBackend, "shard", _pipeline.EstimateShardResidentWeightBytes()));
        }
        Shortfall? worst = null;
        long worstDeficit = 0;
        foreach ((IBackend backend, string label, long weights) in stages)
        {
            if (CheckOneBackend(backend, label, _config, _pipeline.UsesSparseAttention, weights,
                    kept ? Math.Min(weights, _pipeline.ResidentTransformerBytes(shard: label == "shard")) : 0,
                    frames, width, height, seq, label == "primary" ? primaryFree : null,
                    out long deficit, out long budget, out long free) is OutOfVramException failure
                && deficit > worstDeficit)
            {
                worst = new Shortfall(failure, budget, free, backend);
                worstDeficit = deficit;
            }
        }
        return worst;
    }

    /// <remarks>The floor is resolved here rather than once for the whole check: the chunk width the forward will
    /// use depends on this backend's own free VRAM and pinned policy, which is exactly the per-backend split
    /// <see cref="MiniMaxH3Transformer.ForwardSharded"/> already makes.</remarks>
    private static OutOfVramException? CheckOneBackend(IBackend backend, string label, MiniMaxH3Config config,
        bool sparseAttention, long residentWeightBytes, long alreadyResidentBytes, int frames, int width, int height, int seq,
        long? measuredFree, out long deficit, out long budget, out long freeForPolicy)
    {
        deficit = 0;
        budget = 0;
        freeForPolicy = 0;
        long freeBytes;
        if (measuredFree is long measured)
        {
            freeBytes = measured;
        }
        else
        {
            // Pooled cuMemFreeAsync reservations don't return to cuMemGetInfo's free count until trimmed — the same
            // staleness VramPlanner.TrimBeforeQuery exists to counteract for other families' checks.
            backend.TrimMemoryPool();
            (freeBytes, _) = backend.GetVramInfo();
        }
        if (freeBytes <= 0)
        {
            // GetVramInfo() defaults to (0, 0) on backends that don't report live VRAM (e.g. CPU) — nothing to check.
            return null;
        }
        freeBytes += alreadyResidentBytes;
        freeForPolicy = freeBytes;
        long floorBytes = MiniMaxH3DitPlacement.FloorBytes(seq, config, freeBytes, sparseAttention, backend);
        long availableForActivations = freeBytes - residentWeightBytes;
        budget = availableForActivations;
        if (floorBytes <= availableForActivations)
        {
            return null;
        }
        deficit = floorBytes - availableForActivations;
        return new OutOfVramException(
            $"MiniMax-H3/{frames}f@{width}x{height} (seq~{seq}) cannot run on this device's {label} backend: it "
            + $"needs at least {ByteFormat.Mb(floorBytes)} of activations and workspace on top of {ByteFormat.Mb(residentWeightBytes)} "
            + $"of resident DiT weights, but only {ByteFormat.Mb(freeBytes)} is free ({ByteFormat.Mb(deficit)} short). Weight streaming "
            + "cannot reduce this — lower the resolution or frame count, use a device with more VRAM, or adjust the "
            + "DiT shard split.");
    }

    /// <summary>Packed sequence length for a geometry plus a given count of text, keyframe and reference rows, without
    /// allocating anything.</summary>
    private static int SequenceLengthFor(int width, int height, int frames, int nonTargetRows) =>
        nonTargetRows + MiniMaxH3SequenceBound.TargetRows(width, height, frames);

    /// <summary>The longest clip that WOULD fit at this resolution, so the refusal can name a length that works instead of only the one that doesn't. Walks the 17k+5 grid down from the request rather than solving: the floor is not linear in frames (video and audio rows advance on different grids) and the search is at most a few dozen arithmetic steps with no allocation. Returns 0 when even the shortest clip doesn't fit, which means the resolution is the problem, not the length.</summary>
    private int LargestFeasibleFrameCount(
        int width, int height, int frames, int nonTargetRows, long budgetBytes, IBackend? backend, long freeBytes)
    {
        for (int candidate = frames - 17; candidate >= 5; candidate -= 17)
        {
            // Each candidate resolves its own scratch width: a shorter clip can drop below MinChunkableRows and
            // run whole, so a fixed chunk here would name a length the forward would size differently.
            int candidateSeq = SequenceLengthFor(width, height, candidate, nonTargetRows);
            if (MiniMaxH3ActivationEstimate.EstimateFloorBytes(
                candidateSeq, _config, DType.F32,
                MiniMaxH3ChunkPolicy.ScratchRows(candidateSeq, _config, DType.F32, freeBytes, backend),
                _pipeline.UsesSparseAttention)
                <= budgetBytes)
            {
                return candidate;
            }
        }
        return 0;
    }


    /// <summary>Encodes every guide, mask source, reference, and control while each required VAE encoder is uploaded
    /// only once. The returned mask rows outlive this residency scope; model weights do not.</summary>
    private PreparedDenoiseMasks PrepareConditioning(VideoRequest request, int width, int height, int frames,
        CancellationToken cancel, List<MiniMaxH3FunControlCondition> controls, List<Keyframe> keyframes,
        List<Reference> references, MiniMaxH3StageClock? stages = null, MiniMaxH3ChainLatentCarry? headCarry = null)
    {
        PreparedDenoiseMasks? masks = null;
        using ConditioningWeightResidency weights = new ConditioningWeightResidency(this, stages);
        try
        {
            masks = PrepareDenoiseMasks(request, width, height, frames, cancel, weights, headCarry);
            if (request.Controls is { Count: > 0 })
            {
                EncodeControls(request, width, height, frames, cancel, controls, weights);
                stages?.Lap("controls");
            }
            EncodeGuides(request, width, height, frames, cancel, keyframes, weights);
            stages?.Lap("guides");
            if (request.ReferenceImages is { Count: > 0 } || request.ReferenceVideos is { Count: > 0 }
                || request.ReferenceAudios is { Count: > 0 })
            {
                EncodeReferences(request, width, height, frames, cancel, references, weights);
                stages?.Lap("references");
            }
            return masks;
        }
        catch
        {
            masks?.Dispose();
            throw;
        }
    }

    /// <summary>Frees a component's weights after use — unless placement put that component on a device the DiT does not use, in which case they stay resident so the next generation skips the re-upload. The opt-in is the placement itself: on the primary the free is load-bearing (the DiT needs that room back), and off it there is nothing competing for the space. Warm weights still go on <c>FreeMemory()</c>, model switch, and disposal, which release every backend's weight set regardless. Only WEIGHTS are held — activations are freed normally, so nothing a later generation faults back to host is kept alive by this.</summary>
    private void ReleaseComponentWeights(IBackend backend, IEnumerable<Tensor> weights)
    {
        if (ReferenceEquals(backend, _backend))
        {
            backend.FreeWeights(weights);
        }
    }

    /// <summary>The positive states and, when <paramref name="negativeText"/> is set, the unconditional ones. Each comes
    /// from <see cref="_promptCache"/> when the same presentation, vision inputs and knob profile were encoded before;
    /// the encoder is made resident only around the misses, and not at all on a full hit.</summary>
    /// <param name="ahead">A chain's later segments' positive presentations (<see cref="LaterSegmentPresentations"/>),
    /// encoded in the same encoder residency and cached so those segments hit; null or empty for anything else.</param>
    private (MiniMaxH3TextEncoder.Result Positive, MiniMaxH3TextEncoder.Result? Negative) EncodePrompts(string prompt,
        IReadOnlyList<MiniMaxH3TextEncoding.Condition> conditions, IReadOnlyList<Tensor> visionInputs, string? negativeText,
        MiniMaxH3ChainResidency? residency, CancellationToken cancel, MiniMaxH3StageClock? stages = null,
        IReadOnlyList<LaterPresentation>? ahead = null)
    {
        // A cache miss makes the encoder resident; a DiT a chain kept on that device goes first, as it would have been
        // freed after the previous denoise without the chain residency. A full hit keeps it.
        bool sharesDitDevice = ReferenceEquals(_textEncoderBackend, _backend)
            || ReferenceEquals(_textEncoderBackend, _pipeline.DitShardBackend);
        HartsyInference.Core.Configuration.KnobProfile? knobs = HartsyInference.Core.Configuration.KnobProfileScope.Current;
        long knobGeneration = HartsyInference.Core.Configuration.KnobStore.Generation;
        (MiniMaxH3PromptEncodes.Presented positive, MiniMaxH3PromptEncodes.Presented? negative) =
            MiniMaxH3PromptEncodes.Present(_tokenizer.EncodeRawByteLevel, prompt, conditions, visionInputs, negativeText,
                knobs, knobGeneration);
        // The same Present call each later segment makes for its own positive, so the keys cannot drift apart.
        List<MiniMaxH3PromptEncodes.Presented> later = [.. (ahead ?? []).Select(p => MiniMaxH3PromptEncodes.Present(
            _tokenizer.EncodeRawByteLevel, prompt, p.Conditions, p.Vision, null, knobs, knobGeneration).Positive)];
        bool positiveMissed = false, negativeMissed = false, encoded = false;
        int aheadEncoded = 0;
        bool vision = PreloadsVision(positive, negative) || later.Exists(static p => p.Vision is not null);
        (MiniMaxH3TextEncoder.Result Positive, MiniMaxH3TextEncoder.Result? Negative) resolved =
            MiniMaxH3PromptEncodes.Resolve(_promptCache,
            new MiniMaxH3PromptEncodes.Encode(positive.Key,
                () =>
                {
                    positiveMissed = true;
                    Interlocked.Increment(ref _textEncodes);
                    return _textEncoder.Encode(_textEncoderBackend, positive.Presentation, positive.Vision, cancel);
                }),
            negative is null ? null : new MiniMaxH3PromptEncodes.Encode(negative.Key,
                () =>
                {
                    negativeMissed = true;
                    Interlocked.Increment(ref _textEncodes);
                    return _textEncoder.Encode(_textEncoderBackend, negative.Presentation, negative.Vision, cancel);
                }),
            preload: () =>
            {
                if (sharesDitDevice)
                {
                    bool kept = residency?.Kept == true;
                    residency?.Release();
                    if (kept && stages is not null)
                    {
                        stages.Lap("dit release for text encoder");
                        stages.Note("kept dit released for the text encoder");
                    }
                }
                stages?.Lap("prompt lookup");
                IEnumerable<Tensor> preloadSet = TextEncoderPreloadSet(vision);
                _textEncoderBackend.PreloadWeights(preloadSet);
                if (stages is not null)
                {
                    stages.Lap("text encoder upload");
                    stages.Note($"text encoder upload {MiniMaxH3StageClock.Megabytes(preloadSet)}");
                }
            },
            // Load-bearing when the encoder sits on another device: the DiT's first read of these hidden states faults
            // them back from here, and a fault does not await this device's stream.
            sync: () =>
            {
                _textEncoderBackend.Sync();
                encoded = true;
                stages?.Lap("text encode");
            },
            release: () =>
            {
                ReleaseComponentWeights(_textEncoderBackend, _textEncoder.EnumerateWeights());
                // The release runs in Resolve's finally: after a failed encode a lap's sync could replace that error.
                if (encoded)
                {
                    stages?.Lap("text encoder release");
                }
            },
            [.. later.Select(p => new MiniMaxH3PromptEncodes.Encode(p.Key, () =>
            {
                aheadEncoded++;
                Interlocked.Increment(ref _textEncodes);
                return _textEncoder.Encode(_textEncoderBackend, p.Presentation, p.Vision, cancel);
            }))]);
        stages?.Note("prompt cache: positive " + (positiveMissed ? "miss" : "hit")
            + (negative is null ? "" : ", negative " + (negativeMissed ? "miss" : "hit"))
            + (aheadEncoded == 0 ? "" : $", {aheadEncoded} later segment prompt(s) encoded ahead"));
        return resolved;
    }

    /// <summary>One later chain segment's positive conditions and vision inputs, which segment 0 encodes ahead.</summary>
    internal sealed record LaterPresentation(IReadOnlyList<MiniMaxH3TextEncoding.Condition> Conditions,
        IReadOnlyList<Tensor> Vision);

    /// <summary>The positive presentation inputs each of <paramref name="laterSegments"/> will build in its own
    /// <see cref="GenerateOnce"/>: the guides it presents to the vision encoder (a final segment's end frame; the start
    /// image and guides belong to segment 0 only, <see cref="SegmentBaseRequest"/>), fitted and converted as
    /// <see cref="EncodeGuides"/> does. The caller disposes every vision tensor. Only for chains without reference
    /// inputs, whose conditions are encoded per segment at that segment's length.</summary>
    internal IReadOnlyList<LaterPresentation> LaterSegmentPresentations(IReadOnlyList<VideoRequest> laterSegments,
        int width, int height, CancellationToken cancel)
    {
        List<LaterPresentation> presentations = new List<LaterPresentation>(laterSegments.Count);
        try
        {
            foreach (VideoRequest segmentRequest in laterSegments)
            {
                // SegmentBaseRequest always sets the segment's length, which GenerateOnce aligns the same way.
                int frames = MiniMaxH3Geometry.AlignFrameCount(segmentRequest.Frames!.Value);
                List<MiniMaxH3TextEncoding.Condition> conditions = [];
                List<Tensor> vision = [];
                presentations.Add(new LaterPresentation(conditions, vision));
                foreach (PreparedGuide guide in PrepareGuides(segmentRequest, width, height, frames, cancel))
                {
                    if (guide.PresentToVisionEncoder && guide.VisualFrames is { Count: > 0 } visual)
                    {
                        vision.Add(RgbToTensor(visual[0], width, height));
                        conditions.Add(ImageCondition(_textEncoder.VisionTokenCount(height, width)));
                    }
                }
            }
            return presentations;
        }
        catch
        {
            DisposeLaterPresentations(presentations);
            throw;
        }
    }

    private static void DisposeLaterPresentations(IReadOnlyList<LaterPresentation>? presentations)
    {
        foreach (LaterPresentation presentation in presentations ?? [])
        {
            foreach (Tensor tensor in presentation.Vision)
            {
                tensor.Dispose();
            }
        }
    }

    /// <summary>Whether a miss uploads the vision tower: when either presentation carries vision inputs (an FL2VA or
    /// keyframe image, a reference image or video). The negative never does today; it is checked anyway. The embedding
    /// table is never uploaded (<see cref="TextEncoderPreloadSet"/>).</summary>
    internal static bool PreloadsVision(MiniMaxH3PromptEncodes.Presented positive,
        MiniMaxH3PromptEncodes.Presented? negative) =>
        positive.Vision is not null || negative?.Vision is not null;

    /// <summary>The text-encoder weights a cache miss makes resident: the device set (the language blocks, plus the
    /// vision tower when <paramref name="vision"/>), or every weight under <see cref="LegacyTextEncoderPreload"/>. The
    /// embedding table is read on the host, so uploading it moved its whole size for nothing; the release still frees
    /// the full set, so whatever an encode cached lazily goes too.</summary>
    internal IEnumerable<Tensor> TextEncoderPreloadSet(bool vision) =>
        LegacyTextEncoderPreload ? _textEncoder.EnumerateWeights() : _textEncoder.EnumerateDeviceWeights(vision);

    /// <summary>Encodes ref2va references in the order the presentation and the packed layout both expect: images, then videos, then standalone audio. Each becomes one <see cref="MiniMaxH3RefBlock"/> plus its presentation label(s). The work is phased so each VAE is made resident exactly once even though a soundtracked video needs both of them.</summary>
    private void EncodeReferences(VideoRequest request, int width, int height, int frameCount,
        CancellationToken cancel, List<Reference> into, ConditioningWeightResidency weights)
    {
        IReadOnlyList<ImageData> images = request.ReferenceImages ?? [];
        IReadOnlyList<ReferenceVideo> videos = request.ReferenceVideos ?? [];
        IReadOnlyList<AudioClip> audios = request.ReferenceAudios ?? [];
        if (images.Count == 0 && videos.Count == 0 && audios.Count == 0)
        {
            return;
        }
        if (images.Count > MaxReferenceImages)
        {
            throw new ArgumentException(
                $"MiniMax-H3 takes at most {MaxReferenceImages} reference images, got {images.Count}.");
        }
        if (videos.Count > MaxReferenceVideos)
        {
            throw new ArgumentException(
                $"MiniMax-H3 takes at most {MaxReferenceVideos} reference videos, got {videos.Count}.");
        }
        if (audios.Count > MaxReferenceAudios)
        {
            throw new ArgumentException(
                $"MiniMax-H3 takes at most {MaxReferenceAudios} standalone reference audio clips, got {audios.Count}.");
        }
        bool needsAudioVae = audios.Count > 0 || videos.Any(v => v.Audio is not null);
        if ((images.Count > 0 || videos.Count > 0) && _videoVaeEncoder is null)
        {
            throw new InvalidOperationException(
                "Reference images and videos need a video VAE that carries its encoder half.");
        }
        if (needsAudioVae && _audioVaeEncoder is null)
        {
            throw new InvalidOperationException("Reference audio needs an audio VAE that carries its encoder half.");
        }

        List<PreparedVideo> prepared = new List<PreparedVideo>(videos.Count);
        VideoReferenceSizing referenceSizing = request.ReferenceSizing ?? VideoReferenceSizing.Native;
        foreach (ReferenceVideo video in videos)
        {
            prepared.Add(PrepareReferenceVideo(video, frameCount, width, height, referenceSizing, cancel));
        }

        // Nothing reaches the caller's list until the whole set is assembled, so every partial result is disposed here
        // rather than leaking on a mid-phase failure.
        List<Reference> assembled = new List<Reference>(images.Count + prepared.Count + audios.Count);
        Tensor?[] videoRows = new Tensor?[prepared.Count];
        int[] videoLatentT = new int[prepared.Count];
        Tensor?[] soundtrackRows = new Tensor?[prepared.Count];
        int[] soundtrackT = new int[prepared.Count];
        try
        {
            if (images.Count > 0 || prepared.Count > 0)
            {
                weights.EnsureVideo();
                foreach (ImageData image in images)
                {
                    assembled.Add(EncodeReferenceImage(image, width, height, referenceSizing, cancel));
                }
                for (int i = 0; i < prepared.Count; i++)
                {
                    using Tensor latent = _videoVaeEncoder!.EncodeRgbClip(
                        _vaeBackend, prepared[i].Frames, prepared[i].Width, prepared[i].Height, cancel);
                    videoRows[i] = MiniMaxH3Latents.PackVideo(latent, _config);
                    videoLatentT[i] = (int)latent.Shape[2];
                }
                _vaeBackend.Sync();
            }

            List<Reference> audioRefs = new List<Reference>(audios.Count);
            if (needsAudioVae)
            {
                weights.EnsureAudio();
                for (int i = 0; i < prepared.Count; i++)
                {
                    if (prepared[i].Soundtrack is null)
                    {
                        continue;
                    }
                    (Tensor rows, int refAudioT) = EncodeAudioRows(prepared[i].Soundtrack!, cancel);
                    soundtrackRows[i] = rows;
                    soundtrackT[i] = refAudioT;
                }
                foreach (AudioClip clip in audios)
                {
                    audioRefs.Add(EncodeReferenceAudio(clip, cancel));
                }
                _vaeBackend.Sync();
            }

            for (int i = 0; i < prepared.Count; i++)
            {
                Reference reference = BuildVideoReference(
                    prepared[i], videoRows[i]!, videoLatentT[i], soundtrackRows[i], soundtrackT[i]);
                videoRows[i] = null;
                soundtrackRows[i] = null;
                assembled.Add(reference);
            }
            assembled.AddRange(audioRefs);
        }
        catch
        {
            foreach (Reference reference in assembled)
            {
                DisposeReference(reference);
            }
            foreach (Tensor? rows in videoRows)
            {
                rows?.Dispose();
            }
            foreach (Tensor? rows in soundtrackRows)
            {
                rows?.Dispose();
            }
            throw;
        }

        into.AddRange(assembled);
        Logs.Info($"[MiniMaxH3RecipePipeline] ref2va: {images.Count} image(s), {prepared.Count} video(s), "
            + $"{audios.Count} standalone audio clip(s).");
    }

    private static void DisposeReference(Reference reference)
    {
        reference.VideoRows?.Dispose();
        reference.AudioRows?.Dispose();
        foreach (Tensor rgb in reference.Rgb)
        {
            rgb.Dispose();
        }
    }

    /// <summary>Decodes a reference clip, truncates it onto the model's frame grid, and resizes it onto its canvas. Truncation runs before the resize: the discarded frames would otherwise be resampled for nothing, and a long HD clip is gigabytes of them.</summary>
    private static PreparedVideo PrepareReferenceVideo(ReferenceVideo reference, int frameCount,
        int targetWidth, int targetHeight, VideoReferenceSizing sizing, CancellationToken cancel)
    {
        FfmpegProcessDecoder decoder = new FfmpegProcessDecoder();
        FfmpegProcessDecoder.Result decoded =
            decoder.DecodeAsync(reference.Video.Data, reference.Video.Format, cancel).GetAwaiter().GetResult();
        (int kept, int canvasWidth, int canvasHeight) = ReferenceClipShape(decoded.Frames.Count, decoded.Width,
            decoded.Height, frameCount, targetWidth, targetHeight, sizing);

        List<byte[]> resized = new List<byte[]>(kept);
        for (int i = 0; i < kept; i++)
        {
            cancel.ThrowIfCancellationRequested();
            ImageData frame = new ImageData { Rgb = decoded.Frames[i], Width = decoded.Width, Height = decoded.Height };
            resized.Add(VideoRecipeUtils.ResizeRgb24(frame, canvasWidth, canvasHeight));
        }
        decoded.Frames.Clear();
        Logs.Info($"[MiniMaxH3RecipePipeline] Reference clip {decoded.Width}x{decoded.Height} -> "
            + $"{canvasWidth}x{canvasHeight}, {kept} frame(s).");
        return new PreparedVideo(resized, canvasWidth, canvasHeight, reference.Audio);
    }

    /// <summary>Frames a decoded reference clip keeps — the target length at most, snapped down onto the 17k+5 grid —
    /// and the canvas it is resized onto.</summary>
    internal static (int Kept, int Width, int Height) ReferenceClipShape(int decodedFrames, int decodedWidth,
        int decodedHeight, int frameCount, int targetWidth, int targetHeight, VideoReferenceSizing sizing)
    {
        int kept = Math.Min(decodedFrames, frameCount);
        if (kept < 5)
        {
            throw new ArgumentException(
                $"A MiniMax-H3 reference video needs at least 5 frames (~0.2 s at 24 fps); got {kept}.");
        }
        (int width, int height) = ReferenceCanvas(decodedWidth, decodedHeight, targetWidth, targetHeight, sizing);
        return (MiniMaxH3Geometry.SnapFrameCountDown(kept), width, height);
    }

    /// <summary>Assembles a prepared clip into its reference block, presentation labels, and the 2 fps frame stacks the vision tower sees. The stack count must equal what <see cref="MiniMaxH3TextEncoding.VideoBlocks"/> produces — a mismatch only surfaces as the vision tower's token-count assertion once real weights are loaded.</summary>
    private Reference BuildVideoReference(PreparedVideo video, Tensor videoRows, int latentT,
        Tensor? audioRows, int refAudioT)
    {
        IReadOnlyList<int> sampled = MiniMaxH3Geometry.RefVideoSampleIndices(video.Frames.Count);
        int tokensPerBlock = _textEncoder.VisionTokenCount(video.Height, video.Width);
        List<MiniMaxH3TextEncoding.Condition> conditions = new List<MiniMaxH3TextEncoding.Condition>(2);
        if (audioRows is not null)
        {
            // The soundtrack's <Audio j> label is emitted before its <Video k>, so the audio ordinal increments first.
            conditions.Add(MiniMaxH3TextEncoding.Audio());
        }
        conditions.Add(MiniMaxH3TextEncoding.Video(sampled.Count, tokensPerBlock));

        int padded = sampled.Count + (sampled.Count % 2);
        List<Tensor> stacks = new List<Tensor>(padded / 2);
        for (int i = 0; i < padded; i += 2)
        {
            byte[] first = video.Frames[sampled[i]];
            byte[] second = video.Frames[sampled[Math.Min(i + 1, sampled.Count - 1)]];
            stacks.Add(RgbPairToTensor(first, second, video.Width, video.Height));
        }
        return new Reference(
            new MiniMaxH3RefBlock
            {
                Kind = audioRows is not null ? "video_audio" : "video",
                LatentT = latentT,
                LatentH = video.Height / VaeSpatialRatio,
                LatentW = video.Width / VaeSpatialRatio,
                RefAudioT = refAudioT,
            },
            conditions)
        {
            VideoRows = videoRows,
            AudioRows = audioRows,
            Rgb = stacks,
        };
    }

    /// <summary>Resolves the profile-controlled reference canvas. Match-target scales down (never up) to the
    /// generation area while native uses H3's trained reference canvas.</summary>
    internal static (int Width, int Height) ReferenceCanvas(int sourceWidth, int sourceHeight,
        int targetWidth, int targetHeight, VideoReferenceSizing sizing)
    {
        if (sourceWidth <= 0 || sourceHeight <= 0 || targetWidth <= 0 || targetHeight <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sourceWidth), "Reference and target dimensions must be positive.");
        }
        if (sizing == VideoReferenceSizing.Native)
        {
            return MiniMaxH3Geometry.RefVideoCanvas(sourceWidth, sourceHeight);
        }
        if (sizing != VideoReferenceSizing.MatchTarget)
        {
            throw new ArgumentOutOfRangeException(nameof(sizing), sizing, "Unknown MiniMax-H3 reference sizing policy.");
        }
        if (sourceWidth < MiniMaxH3Geometry.CanvasMultiple || sourceHeight < MiniMaxH3Geometry.CanvasMultiple)
        {
            throw new ArgumentOutOfRangeException(nameof(sourceWidth),
                $"MiniMax-H3 reference axes must each be at least {MiniMaxH3Geometry.CanvasMultiple} pixels.");
        }
        if (targetWidth < MiniMaxH3Geometry.CanvasMultiple || targetHeight < MiniMaxH3Geometry.CanvasMultiple)
        {
            throw new ArgumentOutOfRangeException(nameof(targetWidth),
                $"MiniMax-H3 target axes must each be at least {MiniMaxH3Geometry.CanvasMultiple} pixels.");
        }
        double scale = Math.Min(1.0,
            Math.Sqrt((double)targetWidth * targetHeight / ((double)sourceWidth * sourceHeight)));
        int width = MiniMaxH3Geometry.Floor(sourceWidth * scale);
        int height = MiniMaxH3Geometry.Floor(sourceHeight * scale);
        long targetArea = (long)targetWidth * targetHeight;

        // Flooring itself cannot exceed the scaled area, but Floor deliberately clamps an axis to one 32-pixel
        // patch. For a very wide or tall reference that minimum can push the result back above target area
        // (32x1024 matched to 32x32 used to become 32x160). Reduce the other axis on-grid; neither axis may fall
        // below one patch and neither can exceed its source because scale is capped at one.
        while ((long)width * height > targetArea
            && (width > MiniMaxH3Geometry.CanvasMultiple || height > MiniMaxH3Geometry.CanvasMultiple))
        {
            if (width == MiniMaxH3Geometry.CanvasMultiple)
            {
                height -= MiniMaxH3Geometry.CanvasMultiple;
            }
            else if (height == MiniMaxH3Geometry.CanvasMultiple)
            {
                width -= MiniMaxH3Geometry.CanvasMultiple;
            }
            else if ((double)width / sourceWidth >= (double)height / sourceHeight)
            {
                width -= MiniMaxH3Geometry.CanvasMultiple;
            }
            else
            {
                height -= MiniMaxH3Geometry.CanvasMultiple;
            }
        }
        return (width, height);
    }

    /// <summary>VAE-encodes one reference image at the profile-controlled canvas while preserving its aspect.</summary>
    private Reference EncodeReferenceImage(ImageData image, int width, int height, VideoReferenceSizing sizing,
        CancellationToken cancel)
    {
        (int tw, int th) = ReferenceCanvas(image.Width, image.Height, width, height, sizing);
        byte[] rgb = VideoRecipeUtils.ResizeRgb24(image, tw, th);
        Tensor latent = _videoVaeEncoder!.EncodeRgbFrame(_vaeBackend, rgb, tw, th, cancel);
        try
        {
            return new Reference(
                new MiniMaxH3RefBlock { Kind = "image", LatentH = th / VaeSpatialRatio, LatentW = tw / VaeSpatialRatio },
                [MiniMaxH3TextEncoding.Image(_textEncoder.VisionTokenCount(th, tw))])
            {
                VideoRows = MiniMaxH3Latents.PackVideo(latent, _config),
                Rgb = [RgbToTensor(rgb, tw, th)],
            };
        }
        finally
        {
            latent.Dispose();
        }
    }

    /// <summary>VAE-encodes a clip to packed audio rows plus its latent length. Shared by standalone reference audio and by a reference video's soundtrack, which folds into that video's block instead of becoming its own.</summary>
    /// <remarks>The audio encode does not observe <paramref name="cancel"/>; it is checked once before it.</remarks>
    private (Tensor Rows, int RefAudioT) EncodeAudioRows(AudioClip clip, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        (float[] left, float[] right) = AudioClipCodec.DecodeStereo(clip, _audioVaeEncoder!.Config.SampleRate);
        using Tensor wave = new Tensor(new TensorShape(1, 2, left.Length), DType.F32);
        float* wp = (float*)wave.DataPointer;
        for (int i = 0; i < left.Length; i++)
        {
            wp[i] = left[i];
            wp[left.Length + i] = right[i];
        }
        using Tensor latent = _audioVaeEncoder.Encode(_vaeBackend, wave);
        return (MiniMaxH3Latents.PackAudio(latent, _config), (int)latent.Shape[3]);
    }

    /// <summary>Encodes a standalone reference clip. It carries no vision block — the presentation is the <c>&lt;Audio j&gt;</c> label alone.</summary>
    private Reference EncodeReferenceAudio(AudioClip clip, CancellationToken cancel)
    {
        (Tensor rows, int refAudioT) = EncodeAudioRows(clip, cancel);
        return new Reference(
            new MiniMaxH3RefBlock { Kind = "audio", RefAudioT = refAudioT },
            [MiniMaxH3TextEncoding.Audio()])
        {
            AudioRows = rows,
        };
    }

    private static VideoGenerationResult Finish(MiniMaxH3Pipeline.Result result, VideoRequest request)
    {
        AudioBuffer audio = AudioBuffer.FromChannels(result.Audio, result.AudioSampleRate);
        Logs.Info($"[MiniMaxH3RecipePipeline] {result.Frames.Length} frames {result.Width}x{result.Height}"
            + (audio.IsEmpty ? "." : $" plus a {audio.SampleRate} Hz {audio.ChannelCount}ch soundtrack."));
        return VideoRecipeUtils.ToResult(result.Frames, result.Width, result.Height, request,
            audio.IsEmpty ? null : audio);
    }

    private static MiniMaxH3TextEncoding.Condition ImageCondition(int visionTokens) =>
        new MiniMaxH3TextEncoding.Condition
        {
            Kind = MiniMaxH3TextEncoding.ConditionKind.Image,
            Blocks = [new MiniMaxH3TextEncoding.VisionBlock(visionTokens)],
        };

    /// <summary>Generates past one denoise by chaining segments. Each after the first re-denoises the previous
    /// segment's tail as a fully-preserved head, which carries its motion and soundtrack phase into the new frames'
    /// attention context; the head is context rather than output and is dropped at assembly, so there is no seam to
    /// blend. Trim and boomerang apply once, to the whole video.</summary>
    private VideoGenerationResult GenerateChain(VideoRequest request, VideoEffectiveSettings settings, int totalFrames,
        IProgress<StepPreview>? progress, CancellationToken cancel)
    {
        int perSegment = settings.Frames;
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan =
            MiniMaxH3ChainPlanner.Plan(totalFrames, request.ChainContextFrames, perSegment);
        int steps = settings.Steps;
        Logs.Info("[MiniMaxH3RecipePipeline] " + DescribeChainPlan(plan, perSegment, request.VideoEndFrame is not null));

        int baseSeed = RecipeRequestMapper.MapSeed(request.Seed) ?? SeedGenerator.RandomSeed();
        int drivingSampleRate = request.VideoAudioReference is null ? 0
            : _audioVaeEncoder?.Config.SampleRate ?? throw new InvalidOperationException(
                "MiniMax-H3 driving audio requires an audio VAE that carries its encoder half.");
        bool phaseUnload = VramPolicyRegistry.Resolve(_backend).PhaseUnload == LeverState.On;
        Action<string>? stageLine = StageTimingOn
            ? line =>
            {
                Logs.Info(line);
                StageSink?.Invoke(line);
            }
            : null;
        // Disposed on every exit, as the residency is: a fault or cancel in any segment drops the held rows.
        using MiniMaxH3ChainLatentCarry? latentCarry = ChainCarryLatentsOn && plan.Count > 1
            ? new MiniMaxH3ChainLatentCarry(plan[1].ContextLatentFrames) : null;
        if (latentCarry is not null)
        {
            Logs.Info($"[MiniMaxH3RecipePipeline] Experimental latent carry (numerics.h3ChainCarryLatents): each later "
                + $"segment's {plan[1].ContextFrames}-frame head is the previous segment's last "
                + $"{latentCarry.LatentFrames} latent frames, not a VAE encode of its decoded tail.");
        }
        IReadOnlyList<VideoRequest>? laterSegments = ChainPromptLookahead
            ? LaterSegmentRequests(request, plan, baseSeed) : null;
        return RunChainWithResidency(request, plan, baseSeed, drivingSampleRate, _pipeline.BeginChainResidency,
            phaseUnload,
            (segmentRequest, segment, residency, keepAfter) => GenerateOnce(segmentRequest,
                settings with { Frames = segment.FrameCount }, progress, cancel,
                stepOffset: segment.Index * steps, totalSteps: plan.Count * steps,
                residency: residency, keepAfter: keepAfter,
                stageLabel: $"segment {segment.Index + 1}/{plan.Count}",
                latentCarry: latentCarry, handsCarryOn: segment.Index < plan.Count - 1,
                nextEncodesVideo: SegmentEncodesVideo(request, latentCarry is not null,
                    isFinal: segment.Index + 1 == plan.Count - 1),
                laterSegments: segment.Index == 0 ? laterSegments : null),
            residency => ReleaseBetweenSegments(residency),
            cancel, stageLine);
    }

    /// <summary>Whether a chain segment after the first VAE-encodes video: always without a latent carry, since its head is
    /// the decoded tail encoded again; with one, only for an end frame (which the final segment pins) or a reference or
    /// control, which the carry does not replace. <paramref name="request"/> is the chain's or the segment's own.</summary>
    internal static bool SegmentEncodesVideo(VideoRequest request, bool latentCarry, bool isFinal) =>
        !latentCarry || (isFinal && request.VideoEndFrame is not null)
        || request.ReferenceImages is { Count: > 0 } || request.ReferenceVideos is { Count: > 0 }
        || request.Controls is { Count: > 0 };

    /// <summary>What segment 0 encodes ahead for the rest of <paramref name="plan"/>: each later segment's request as far
    /// as its text presentation goes, which a chain's carry never changes (the carried tail is a denoise source, not a
    /// vision input). Null when the request has reference inputs: those are encoded per segment at that segment's own
    /// length, so their presentation is only known once the segment runs, and such a chain keeps encoding per segment.</summary>
    internal static IReadOnlyList<VideoRequest>? LaterSegmentRequests(VideoRequest request,
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan, int baseSeed)
    {
        if (plan.Count < 2 || request.ReferenceImages is { Count: > 0 } || request.ReferenceVideos is { Count: > 0 }
            || request.ReferenceAudios is { Count: > 0 })
        {
            return null;
        }
        return [.. plan.Skip(1).Select(segment => SegmentBaseRequest(request, segment, segment.Index == plan.Count - 1,
            baseSeed))];
    }

    /// <summary>The chain's residency wiring around <see cref="RunChain"/>: opens one residency and disposes it on every
    /// exit (a fault, a cancellation or a refusal in any segment releases what the chain held), lets a segment keep the
    /// DiT only when a later segment follows, the request encodes nothing but the carry between segments
    /// (<see cref="ChainKeepsDit"/>) and the tier does not unload between phases, and runs the tier's release between
    /// segments.</summary>
    internal static VideoGenerationResult RunChainWithResidency(VideoRequest request,
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan, int baseSeed, int drivingSampleRate,
        Func<MiniMaxH3ChainResidency> openResidency, bool phaseUnload,
        Func<VideoRequest, MiniMaxH3ChainPlanner.Segment, MiniMaxH3ChainResidency, bool, VideoGenerationResult> generateSegment,
        Action<MiniMaxH3ChainResidency> releaseBetweenSegments, CancellationToken cancel,
        Action<string>? stageLine = null)
    {
        using MiniMaxH3ChainResidency residency = openResidency();
        // Under a phase-unloading tier the DiT is released before the next conditioning anyway; holding it through the
        // decode first would only put the decode beside it, which main never did.
        bool reuse = ChainKeepsDit(request) && !phaseUnload;
        return RunChain(request, plan, baseSeed, drivingSampleRate,
            (segmentRequest, segment) =>
            {
                if (segment.Index > 0 && phaseUnload)
                {
                    releaseBetweenSegments(residency);
                }
                return generateSegment(segmentRequest, segment, residency, reuse && segment.Index < plan.Count - 1);
            },
            cancel, stageLine);
    }

    /// <summary>Whether a chain may hold the DiT past a segment. Only the carried tail (and a driving slice) is encoded
    /// between segments then, which <see cref="EstimateConditioningReserveBytes"/> bounds; references and controls
    /// encode inputs of their own sizes, so those chains free the DiT after every segment as before.</summary>
    internal static bool ChainKeepsDit(VideoRequest request) =>
        request.ReferenceImages is not { Count: > 0 } && request.ReferenceVideos is not { Count: > 0 }
        && request.ReferenceAudios is not { Count: > 0 } && request.Controls is not { Count: > 0 };

    /// <summary>What a segment's DiT residency is counted against: its decodes, the next segment's conditioning when
    /// one follows, and its own denoise floor (the bound that keeps the chain's peak where it was).</summary>
    private MiniMaxH3SegmentNeeds SegmentNeeds(MiniMaxH3GenerationRequest inner, int textLength, int? negativeTextLength,
        bool keepAfter, MiniMaxH3ChainResidency residency, bool nextEncodesVideo)
    {
        int seq = MiniMaxH3SequenceBound.Exact(inner, textLength, negativeTextLength);
        // The same free count the pre-flight reads: after a pool trim, with a kept DiT's resident bytes added back.
        _backend.TrimMemoryPool();
        (long free, _) = _backend.GetVramInfo();
        if (free > 0 && residency.KeptResident)
        {
            free += Math.Min(_pipeline.EstimateResidentWeightBytes(), _pipeline.ResidentTransformerBytes(shard: false));
        }
        long floor = MiniMaxH3ActivationEstimate.EstimateFloorBytes(seq, _config, DType.F32,
            MiniMaxH3ChunkPolicy.ScratchRows(seq, _config, DType.F32, free, _backend), _pipeline.UsesSparseAttention);
        long decode = _pipeline.EstimateDecodeReserveBytes(inner.LatentFrames, inner.Height / VaeSpatialRatio,
            inner.Width / VaeSpatialRatio);
        return new MiniMaxH3SegmentNeeds(decode,
            keepAfter ? EstimateConditioningReserveBytes(inner.Width, inner.Height, nextEncodesVideo) : 0, floor,
            keepAfter);
    }

    /// <summary>Device bytes a chain segment's conditioning needs beside a kept DiT: both encoders' weights and the
    /// video encode of one temporal chunk at full frame, counted as six live activations of the encoder's widest
    /// (first-stage) width over its largest spatial tile (<see cref="EstimateEncodeActivationBytes"/>). Deliberately an over-estimate: an under-estimate keeps
    /// the DiT where the encode then has less room than it had before.</summary>
    /// <param name="encodesVideo">False when the segment encodes no video (its head comes from a latent carry and it has
    /// no end frame, reference or control): the video encoder's weights and activations are then left out.</param>
    internal long EstimateConditioningReserveBytes(int width, int height, bool encodesVideo = true)
    {
        long weights = 0;
        long activations = 0;
        if (_videoVaeEncoder is not null && encodesVideo)
        {
            weights += _videoVaeEncoder.EnumerateWeights().Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
            activations = EstimateEncodeActivationBytes(_videoVaeEncoder.Config, width, height);
        }
        if (_audioVaeEncoder is not null)
        {
            weights += _audioVaeEncoder.EnumerateWeights().Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
        }
        return weights + activations + ConditioningMarginBytes;
    }

    /// <summary>The video encode's live activations for one temporal chunk: six of the first stage's width over the
    /// largest spatial tile the encoder cuts (the whole frame when tiling is off or the frame fits one tile).</summary>
    internal static long EstimateEncodeActivationBytes(MiniMaxH3VideoVaeConfig vae, int width, int height)
    {
        long tileW = vae.DecoderTiling ? Math.Min(width, vae.TileSize) : width;
        long tileH = vae.DecoderTiling ? Math.Min(height, vae.TileSize) : height;
        return 6L * vae.EncoderBaseChannels * vae.ClipLength * tileW * tileH * sizeof(float);
    }

    /// <summary>Headroom on top of the conditioning estimate for the audio encode, staging and the allocator.</summary>
    private const long ConditioningMarginBytes = 512L << 20;

    /// <summary>One line naming the chain plan: every segment length, the carry, and where a pinned end frame lands
    /// (its segment, its index in that segment, and its index in the delivered assembly).</summary>
    internal static string DescribeChainPlan(IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan, int segmentLimit,
        bool hasEndFrame)
    {
        MiniMaxH3ChainPlanner.Segment last = plan[^1];
        int total = MiniMaxH3ChainPlanner.TotalFrames(plan);
        string text = $"Long-form chain: {total} frames as {plan.Count} segment(s) of up to {segmentLimit}f "
            + $"[{string.Join(", ", plan.Select(static segment => segment.FrameCount))}] with a "
            + $"{last.ContextFrames}-frame carry";
        return hasEndFrame
            ? text + $"; end frame on segment {last.Index} at frame {last.FrameCount - 1} (output frame {total - 1})."
            : text + ".";
    }

    /// <summary>Runs <paramref name="plan"/> through <paramref name="generateSegment"/> and assembles the new frames
    /// and soundtrack, after refusing driving-audio conflicts before any segment runs. Nothing is cropped, so the
    /// last segment's final frame is the delivered final frame.</summary>
    /// <param name="drivingSampleRate">Rate the driving track is sliced at: the audio VAE encoder's own, so the slice
    /// is resampled once. Unused without driving audio.</param>
    /// <param name="stageLine">Receives each later segment's carry timing line when stage timing is on; null logs none.</param>
    internal static VideoGenerationResult RunChain(VideoRequest request,
        IReadOnlyList<MiniMaxH3ChainPlanner.Segment> plan, int baseSeed, int drivingSampleRate,
        Func<VideoRequest, MiniMaxH3ChainPlanner.Segment, VideoGenerationResult> generateSegment,
        CancellationToken cancel, Action<string>? stageLine = null)
    {
        RejectDrivingAudioConflicts(request);
        List<byte[]> assembled = [];
        List<float[]> assembledAudio = [];
        int sampleRate = 0, width = 0, height = 0;

        foreach (MiniMaxH3ChainPlanner.Segment segment in plan)
        {
            cancel.ThrowIfCancellationRequested();
            bool isFinal = segment.Index == plan.Count - 1;
            long carryStart = System.Diagnostics.Stopwatch.GetTimestamp();
            VideoRequest segmentRequest = BuildSegmentRequest(request, segment, isFinal, baseSeed, drivingSampleRate,
                assembled, width, height, sampleRate, assembledAudio);
            if (segment.Index > 0 && stageLine is not null)
            {
                // Between the previous segment's "finish" line and this one's "prep" line.
                stageLine($"[MiniMaxH3] stages segment {segment.Index + 1}/{plan.Count} carry: "
                    + $"{segment.ContextFrames} frame(s) and their audio taken from the assembly in "
                    + $"{System.Diagnostics.Stopwatch.GetElapsedTime(carryStart).TotalMilliseconds:F0} ms");
            }
            VideoGenerationResult result = generateSegment(segmentRequest, segment);
            if (result.Frames.Count == 0)
            {
                throw new InvalidOperationException(
                    $"MiniMax-H3 chain segment {segment.Index} produced no frames.");
            }
            width = result.Frames[0].Width;
            height = result.Frames[0].Height;

            for (int i = segment.ContextFrames; i < result.Frames.Count; i++)
            {
                assembled.Add(result.Frames[i].Rgb);
            }
            AppendSegmentAudio(assembledAudio, ref sampleRate, result.Audio, segment, isFinal);
        }

        AudioBuffer? audio = BuildChainAudio(assembledAudio, sampleRate);
        Logs.Info($"[MiniMaxH3RecipePipeline] Long-form chain assembled {assembled.Count} frames"
            + (audio is null ? " (no soundtrack)." : $" and {audio.Seconds:F2} s of audio."));
        return VideoRecipeUtils.ToResult([.. assembled], width, height, request, audio);
    }

    /// <summary>Hands a segment's device memory back before the next one's conditioning runs. The encoders load
    /// ahead of the DiT within a segment, but across a chain the previous segment leaves its weights cached, so the
    /// next segment's mask-source encode competes with them — which is what exhausts a small card. Gated on the
    /// tier's own lever: <see cref="VramTier.Auto"/> leaves it alone and stays byte-identical to an unchained run.
    /// Resolved through <see cref="VramPolicyRegistry"/> so a policy pinned on the engine counts even when the
    /// request overrode nothing and no scope was pushed.</summary>
    private void ReleaseBetweenSegments(MiniMaxH3ChainResidency residency)
    {
        if (VramPolicyRegistry.Resolve(_backend).PhaseUnload != LeverState.On)
        {
            return;
        }
        residency.Release();
        _pipeline.ReleaseTransformerWeights();
        Logs.Info("[MiniMaxH3RecipePipeline] Chain phase unload: released cached weights before the next segment.");
    }

    /// <summary>Seed of chain segment <paramref name="index"/>: the base seed offset by the index, kept in the
    /// non-negative 31-bit range so a wrap past <see cref="int.MaxValue"/> still gives distinct seeds.</summary>
    internal static long SegmentSeed(int baseSeed, int index) => ((long)baseSeed + index) & 0x7FFFFFFF;

    /// <summary>One segment's request before the carry: its own length and seed, the end frame on the final segment only,
    /// the start image and guides on segment 0 only, and no trim or boomerang. Everything a segment presents to the text
    /// encoder is fixed here (<see cref="LaterSegmentRequests"/> relies on it).</summary>
    internal static VideoRequest SegmentBaseRequest(VideoRequest request, in MiniMaxH3ChainPlanner.Segment segment,
        bool isFinal, int baseSeed) =>
        // Upstream draws fresh noise per segment; offsetting by the index keeps that independence deterministic.
        // A start image or guide belongs to the opening shot; re-applying it would fight the carried tail.
        request with
        {
            Frames = segment.FrameCount,
            ChainTotalFrames = null,
            Seed = SegmentSeed(baseSeed, segment.Index),
            VideoEndFrame = isFinal ? request.VideoEndFrame : null,
            TrimVideoStartFrames = 0,
            TrimVideoEndFrames = 0,
            VideoBoomerang = false,
            InitImage = segment.Index == 0 ? request.InitImage : null,
            Guides = segment.Index == 0 ? request.Guides : null,
        };

    /// <summary>Derives one segment's request: its own length and seed, the previous tail as preserved source, and
    /// the masks that pin it. Trim and boomerang are cleared so they apply once, to the assembly. The end frame is
    /// pinned on the final segment only, whose last frame is the assembly's last.</summary>
    internal static VideoRequest BuildSegmentRequest(VideoRequest request,
        in MiniMaxH3ChainPlanner.Segment segment, bool isFinal, int baseSeed, int drivingSampleRate,
        IReadOnlyList<byte[]> assembled, int width, int height, int sampleRate, IReadOnlyList<float[]> assembledAudio)
    {
        VideoRequest segmentRequest = SegmentBaseRequest(request, segment, isFinal, baseSeed);
        // A driven chain locks the WHOLE segment, context head included: that head is the track's own earlier
        // stretch, so there is no preserved/denoised audio boundary to feather and no phase to carry — the carry
        // is doing its job for video alone. The slice starts where this segment sits in the assembled timeline.
        AudioDenoiseMask? drivingMask = null;
        if (request.VideoAudioReference is not null)
        {
            drivingMask = new AudioDenoiseMask
            {
                Values = new float[MiniMaxH3Geometry.AudioLatentFrames(segment.FrameCount)],
                Rate = MiniMaxH3Geometry.AudioLatentFps,
                Source = SliceDrivingAudio(request.VideoAudioReference,
                    assembled.Count - segment.ContextFrames, segment.FrameCount, drivingSampleRate),
            };
        }
        if (segment.Index == 0)
        {
            return drivingMask is null ? segmentRequest : segmentRequest with { AudioDenoiseMask = drivingMask };
        }

        IReadOnlyList<ImageData> tail = TailFrames(assembled, segment.ContextFrames, width, height);
        return segmentRequest with
        {
            VideoDenoiseMask = new VideoDenoiseMask
            {
                MaskFrameValues = MiniMaxH3ChainPlanner.VideoMaskFrameValues(segment),
                SourceFrames = tail,
            },
            AudioDenoiseMask = drivingMask ?? (sampleRate <= 0 ? null : new AudioDenoiseMask
            {
                Values = MiniMaxH3ChainPlanner.AudioMaskValues(segment),
                Rate = MiniMaxH3Geometry.AudioLatentFps,
                Source = TailAudio(assembledAudio, sampleRate, segment.ContextFrames),
            }),
        };
    }

    /// <summary>The stretch of the driving track this segment occupies at <paramref name="rate"/>, zero-filled past the
    /// track's own end so a track shorter than the video still lands on whole rows rather than failing the encoder's
    /// exact-length check.</summary>
    internal static AudioClip SliceDrivingAudio(AudioClip track, int startFrame, int frameCount, int rate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rate);
        (float[] left, float[] right) = AudioClipCodec.DecodeStereo(track, rate);
        int start = (int)Math.Round(startFrame / (double)MiniMaxH3Geometry.Fps * rate);
        int count = (int)Math.Round(frameCount / (double)MiniMaxH3Geometry.Fps * rate);
        float[] sliceLeft = new float[count];
        float[] sliceRight = new float[count];
        for (int i = 0; i < count; i++)
        {
            int source = start + i;
            if (source >= 0 && source < left.Length)
            {
                sliceLeft[i] = left[source];
                sliceRight[i] = right[source];
            }
        }
        return new AudioClip { Data = AudioClipCodec.EncodeWav(sliceLeft, sliceRight, rate), Format = "wav" };
    }

    /// <summary>The last <paramref name="count"/> assembled frames, in order, as the next segment's preserved head.</summary>
    private static IReadOnlyList<ImageData> TailFrames(IReadOnlyList<byte[]> assembled, int count,
        int width, int height)
    {
        if (assembled.Count < count)
        {
            throw new InvalidOperationException(
                $"MiniMax-H3 chain needs {count} carried frames but only {assembled.Count} have been generated.");
        }
        List<ImageData> tail = new List<ImageData>(count);
        for (int i = assembled.Count - count; i < assembled.Count; i++)
        {
            tail.Add(new ImageData { Rgb = assembled[i], Width = width, Height = height });
        }
        return tail;
    }

    /// <summary>The last <paramref name="frameCount"/> frames of assembled audio, as a WAV clip the mask source reads.
    /// Every segment that hands audio on covers its frames, so a short assembly is a broken invariant.</summary>
    internal static AudioClip TailAudio(IReadOnlyList<float[]> assembledAudio, int sampleRate, int frameCount)
    {
        int wanted = (int)Math.Round(frameCount / (double)MiniMaxH3Geometry.Fps * sampleRate);
        int available = assembledAudio.Count == 0 ? 0 : assembledAudio[0].Length;
        if (available < wanted)
        {
            throw new InvalidOperationException(
                $"MiniMax-H3 chain needs {wanted} carried audio samples but only {available} have been assembled.");
        }
        float[][] channels = new float[assembledAudio.Count][];
        for (int c = 0; c < assembledAudio.Count; c++)
        {
            channels[c] = assembledAudio[c][(available - wanted)..];
        }
        return new AudioClip
        {
            Data = AudioClipCodec.EncodeWav(new AudioBuffer { Channels = channels, SampleRate = sampleRate }),
            Format = "wav",
        };
    }

    /// <summary>Samples blended at an audio join. The two sides are the same content — the incoming segment's
    /// protected head is a VAE round trip of the assembled tail — so a linear blend holds amplitude where an
    /// equal-power one would lift correlated signals by 3 dB.</summary>
    private const double AudioJoinSeconds = 0.03;

    /// <summary>Appends a segment's new audio, trimmed to the frames it contributes so the streams stay locked, and
    /// hands over across the protected head rather than butt-joining. A hard join puts the previous segment's own
    /// samples against audio that continues from the round trip of them instead, which is a step the waveform hears
    /// as a click even though the frames either side are the right content.</summary>
    /// <remarks>Only the final segment may end short of its frames (a deficit length, at most 267 samples at 32 kHz),
    /// and it is padded with silence at the very end. A short non-final segment would carry that gap into the next
    /// segment's locked head, so it throws.</remarks>
    internal static void AppendSegmentAudio(List<float[]> assembledAudio, ref int sampleRate,
        AudioBuffer? segmentAudio, in MiniMaxH3ChainPlanner.Segment segment, bool isFinal)
    {
        if (segmentAudio is null || segmentAudio.IsEmpty)
        {
            return;
        }
        if (assembledAudio.Count == 0)
        {
            sampleRate = segmentAudio.SampleRate;
            for (int c = 0; c < segmentAudio.ChannelCount; c++)
            {
                assembledAudio.Add([]);
            }
        }
        double perFrame = sampleRate / (double)MiniMaxH3Geometry.Fps;
        int start = (int)Math.Round(segment.ContextFrames * perFrame);
        int end = (int)Math.Round((segment.ContextFrames + segment.NewFrames) * perFrame);
        int join = segment.ContextFrames == 0 ? 0
            : Math.Min((int)Math.Round(AudioJoinSeconds * sampleRate),
                Math.Min(start, assembledAudio[0].Length));
        int decoded = segmentAudio.FrameCount;
        if (!isFinal && decoded < end)
        {
            throw new InvalidOperationException(
                $"MiniMax-H3 chain segment {segment.Index} decoded {decoded} audio samples, short of the {end} its "
                + $"{segment.FrameCount} frames need; a non-final segment must cover its frames.");
        }
        for (int c = 0; c < assembledAudio.Count && c < segmentAudio.ChannelCount; c++)
        {
            float[] source = segmentAudio.Channels[c];
            int from = Math.Min(start, source.Length);
            int to = Math.Min(end, source.Length);
            float[] slice = new float[end - start];
            if (to > from)
            {
                Array.Copy(source, from, slice, 0, to - from);
            }
            float[] assembled = assembledAudio[c];
            // The incoming head covers the same span as the assembled tail, so the blend is time-aligned.
            for (int i = 0; i < join; i++)
            {
                float weight = (i + 1f) / (join + 1f);
                int tail = assembled.Length - join + i;
                int head = start - join + i;
                if (tail >= 0 && head >= 0 && head < source.Length)
                {
                    assembled[tail] = assembled[tail] * (1f - weight) + source[head] * weight;
                }
            }
            float[] grown = new float[assembled.Length + slice.Length];
            assembled.CopyTo(grown, 0);
            slice.CopyTo(grown, assembled.Length);
            assembledAudio[c] = grown;
        }
    }

    private static AudioBuffer? BuildChainAudio(List<float[]> assembledAudio, int sampleRate) =>
        assembledAudio.Count == 0 || sampleRate <= 0 || assembledAudio[0].Length == 0
            ? null
            : new AudioBuffer { Channels = [.. assembledAudio], SampleRate = sampleRate };

    /// <summary>Resizes request masks into native target-row order and VAE-encodes explicit preservation sources.
    /// White masks return no rows and therefore skip both source encoding and every sampler-loop mask operation.</summary>
    /// <param name="headCarry">A chain's latent carry holding the previous segment's rows: a chain head's frame source
    /// takes a copy of them instead of being encoded, and the video encoder is not uploaded for it.</param>
    private PreparedDenoiseMasks PrepareDenoiseMasks(
        VideoRequest request, int width, int height, int frames, CancellationToken cancel,
        ConditioningWeightResidency weights, MiniMaxH3ChainLatentCarry? headCarry = null)
    {
        if ((request.VideoDenoiseMask is not null || request.AudioDenoiseMask is not null)
            && request.Controls?.Any(static control => control.Kind == VideoControlKind.Inpaint) == true)
        {
            throw new ArgumentException(
                "MiniMax-H3 sampler denoise masks cannot run together with Fun ControlNet inpainting.",
                nameof(request));
        }

        if (request.VideoDenoiseMask is VideoDenoiseMask videoMask)
        {
            int maskInputs = (videoMask.MaskImage is null ? 0 : 1) + (videoMask.MaskVideo is null ? 0 : 1)
                + (videoMask.MaskFrameValues is null ? 0 : 1);
            if (maskInputs != 1)
            {
                throw new ArgumentException(
                    "MiniMax-H3 VideoDenoiseMask must provide exactly one of maskImage, maskVideo or maskFrameValues.",
                    nameof(request));
            }
            int sourceInputs = (videoMask.SourceImage is null ? 0 : 1) + (videoMask.SourceVideo is null ? 0 : 1)
                + (videoMask.SourceFrames is null ? 0 : 1);
            if (sourceInputs > 1)
            {
                throw new ArgumentException(
                    "MiniMax-H3 VideoDenoiseMask sourceImage, sourceVideo and sourceFrames are mutually exclusive.",
                    nameof(request));
            }
        }

        int latentT = MiniMaxH3Geometry.VideoLatentFrames(frames);
        int latentH = height / VaeSpatialRatio;
        int latentW = width / VaeSpatialRatio;
        int audioT = MiniMaxH3Geometry.AudioLatentFrames(frames);
        float[]? videoMaskRows = null;
        float[]? videoFeatureMaskValues = null;
        if (request.VideoDenoiseMask is not null)
        {
            videoMaskRows = PrepareVideoMaskRows(request.VideoDenoiseMask, latentT, latentH, latentW,
                cancel, out videoFeatureMaskValues);
        }
        MiniMaxH3StageClock? stages = weights.Stages;
        float[]? audioMaskRows = null;
        float[]? audioFeatureMaskRows = null;
        if (request.AudioDenoiseMask is not null)
        {
            audioMaskRows = MiniMaxH3Masking.ResampleAudioMask(request.AudioDenoiseMask.Values,
                request.AudioDenoiseMask.Rate, audioT, out audioFeatureMaskRows);
        }

        Tensor? videoSourceRows = null;
        Tensor? audioSourceRows = null;
        try
        {
            if (videoMaskRows is not null)
            {
                VideoDenoiseMask mask = request.VideoDenoiseMask!;
                if (mask.SourceImage is null && mask.SourceVideo is null && mask.SourceFrames is null)
                {
                    throw new ArgumentException(
                        "A MiniMax-H3 video mask with preserved rows requires sourceImage, sourceVideo or sourceFrames.",
                        nameof(request));
                }
                if (headCarry is not null && mask.SourceFrames is not null)
                {
                    stages?.Lap("mask rows");
                    videoSourceRows = headCarry.CopyRows(latentH / _config.PatchH * (latentW / _config.PatchW),
                        _config.VideoPatchDim);
                    stages?.Lap("video carried latents");
                    stages?.Note($"video head from {headCarry.LatentFrames} carried latent frame(s), no encode");
                }
                else
                {
                    if (_videoVaeEncoder is null)
                    {
                        throw new InvalidOperationException(
                            "MiniMax-H3 video denoise masks require a video VAE that carries its encoder half.");
                    }
                    stages?.Lap("mask rows");
                    IReadOnlyList<byte[]> sourceFrames = PrepareVideoMaskSource(mask, width, height, frames, cancel);
                    stages?.Lap("video source frames");
                    weights.EnsureVideo();
                    using Tensor latent = _videoVaeEncoder.EncodeRgbClip(
                        _vaeBackend, sourceFrames, width, height, cancel, stages);
                    videoSourceRows = MiniMaxH3Latents.PackVideo(latent, _config);
                    _vaeBackend.Sync();
                    stages?.Lap("video source rows");
                }
                VideoSourceSink?.Invoke(videoSourceRows);
                if (videoSourceRows.Shape[0] != videoMaskRows.Length)
                {
                    // The encoder is a causal CNN, so a short source's rows are bit-identical to the same frames
                    // encoded as the head of a full-length clip — a caller preserving only a head can hand over
                    // just that head and skip encoding frames the mask throws away.
                    videoSourceRows = PadMaskSourceRows(videoSourceRows, videoMaskRows);
                }
            }

            if (audioMaskRows is not null)
            {
                AudioDenoiseMask mask = request.AudioDenoiseMask!;
                if (mask.Source is null)
                {
                    throw new ArgumentException(
                        "A MiniMax-H3 audio mask with preserved rows requires source audio.", nameof(request));
                }
                if (_audioVaeEncoder is null)
                {
                    throw new InvalidOperationException(
                        "MiniMax-H3 audio denoise masks require an audio VAE that carries its encoder half.");
                }
                stages?.Lap("audio mask prep");
                weights.EnsureAudio();
                audioSourceRows = EncodeAudioMaskSource(mask.Source, audioT, cancel, stages);
                _vaeBackend.Sync();
                stages?.Lap("audio source rows");
                if (audioSourceRows.Shape[0] != audioMaskRows.Length)
                {
                    throw new InvalidOperationException(
                        $"MiniMax-H3 mask source encoded to {audioSourceRows.Shape[0]} audio rows, but the target "
                        + $"mask has {audioMaskRows.Length} rows.");
                }
            }

            PreparedDenoiseMasks prepared = new PreparedDenoiseMasks
            {
                VideoRows = videoMaskRows,
                VideoFeatureValues = videoFeatureMaskValues,
                VideoSourceRows = videoSourceRows,
                AudioRows = audioMaskRows,
                AudioFeatureRows = audioFeatureMaskRows,
                AudioSourceRows = audioSourceRows,
            };
            videoSourceRows = null;
            audioSourceRows = null;
            return prepared;
        }
        finally
        {
            videoSourceRows?.Dispose();
            audioSourceRows?.Dispose();
        }
    }

    private static float[]? PrepareVideoMaskRows(VideoDenoiseMask mask, int latentT, int latentH, int latentW,
        CancellationToken cancel, out float[]? featureMaskValues)
    {
        if (mask.MaskFrameValues is not null)
        {
            return PackFrameValueMask(mask.MaskFrameValues, latentT, latentH, latentW, out featureMaskValues);
        }
        List<byte[]> grayscale;
        if (mask.MaskImage is not null)
        {
            grayscale = [FeatureImaging.ResizeGrayscale(mask.MaskImage, latentW, latentH)];
        }
        else if (mask.MaskVideo is not null)
        {
            FfmpegProcessDecoder decoder = new FfmpegProcessDecoder();
            FfmpegProcessDecoder.Result decoded = decoder.DecodeAsync(mask.MaskVideo.Data, mask.MaskVideo.Format,
                maxFrames: null, scaleWidth: latentW, scaleHeight: latentH, cancel).GetAwaiter().GetResult();
            if (decoded.Frames.Count == 0)
            {
                throw new ArgumentException("MiniMax-H3 video mask clip decoded to zero frames.", nameof(mask));
            }
            grayscale = new List<byte[]>(decoded.Frames.Count);
            foreach (byte[] frame in decoded.Frames)
            {
                cancel.ThrowIfCancellationRequested();
                grayscale.Add(FeatureImaging.ResizeGrayscale(new ImageData
                {
                    Rgb = frame,
                    Width = latentW,
                    Height = latentH,
                }, latentW, latentH));
            }
            decoded.Frames.Clear();
        }
        else
        {
            throw new ArgumentException("MiniMax-H3 VideoDenoiseMask must provide maskImage or maskVideo.",
                nameof(mask));
        }

        float[] latentMask = new float[checked(latentT * latentH * latentW)];
        int plane = checked(latentH * latentW);
        for (int frame = 0; frame < latentT; frame++)
        {
            double position = grayscale.Count == 1 || latentT == 1 ? 0.0
                : frame * (grayscale.Count - 1.0) / (latentT - 1.0);
            int leftFrame = (int)Math.Floor(position);
            int rightFrame = Math.Min(grayscale.Count - 1, leftFrame + 1);
            float fraction = (float)(position - leftFrame);
            byte[] left = grayscale[leftFrame];
            byte[] right = grayscale[rightFrame];
            int offset = frame * plane;
            for (int i = 0; i < plane; i++)
            {
                latentMask[offset + i] = (left[i] + (right[i] - left[i]) * fraction) / 255f;
            }
        }
        return MiniMaxH3Masking.PackVideoMaskRows(latentMask, latentT, latentH, latentW,
            out featureMaskValues, patchHeight: 2, patchWidth: 2);
    }

    /// <summary>Zero-fills a short mask source out to the target's row count, refusing if the mask actually preserves
    /// anything past what was supplied — those rows would otherwise be preserved as silence.</summary>
    private static unsafe Tensor PadMaskSourceRows(Tensor rows, float[] maskRows)
    {
        int encoded = (int)rows.Shape[0];
        if (encoded > maskRows.Length)
        {
            rows.Dispose();
            throw new InvalidOperationException(
                $"MiniMax-H3 mask source encoded to {encoded} video rows, but the target mask has {maskRows.Length}.");
        }
        for (int i = encoded; i < maskRows.Length; i++)
        {
            if (maskRows[i] < 1f)
            {
                rows.Dispose();
                throw new InvalidOperationException(
                    $"MiniMax-H3 mask preserves row {i} but the source only covers {encoded} rows.");
            }
        }
        Tensor padded = new Tensor(new TensorShape(maskRows.Length, rows.Shape[1]), rows.DType);
        long paddedBytes = padded.DType.ComputeByteCount(padded.ElementCount);
        long sourceBytes = rows.DType.ComputeByteCount(rows.ElementCount);
        NativeMemory.Clear((void*)padded.DataPointer, (nuint)paddedBytes);
        Buffer.MemoryCopy((void*)rows.DataPointer, (void*)padded.DataPointer, paddedBytes, sourceBytes);
        rows.Dispose();
        return padded;
    }

    /// <summary>Expands one value per latent frame into the packed rows the image and clip paths produce. Values
    /// stretch onto the latent timeline as <see cref="VideoDenoiseMask.MaskVideo"/> frames do, so one value per
    /// latent frame lands on a hard boundary with no interpolation.</summary>
    private static float[]? PackFrameValueMask(IReadOnlyList<float> values, int latentT, int latentH, int latentW,
        out float[]? featureMaskValues)
    {
        if (values.Count == 0)
        {
            throw new ArgumentException("A MiniMax-H3 video mask must carry at least one frame value.", nameof(values));
        }
        float[] latentMask = new float[checked(latentT * latentH * latentW)];
        int plane = checked(latentH * latentW);
        for (int frame = 0; frame < latentT; frame++)
        {
            double position = values.Count == 1 || latentT == 1 ? 0.0
                : frame * (values.Count - 1.0) / (latentT - 1.0);
            int left = (int)Math.Floor(position);
            int right = Math.Min(values.Count - 1, left + 1);
            float value = values[left] + (values[right] - values[left]) * (float)(position - left);
            latentMask.AsSpan(frame * plane, plane).Fill(value);
        }
        return MiniMaxH3Masking.PackVideoMaskRows(latentMask, latentT, latentH, latentW,
            out featureMaskValues, patchHeight: 2, patchWidth: 2);
    }

    private static IReadOnlyList<byte[]> PrepareVideoMaskSource(
        VideoDenoiseMask mask, int width, int height, int frames, CancellationToken cancel)
    {
        if (mask.SourceFrames is not null)
        {
            if (mask.SourceFrames.Count == 0)
            {
                throw new ArgumentException("MiniMax-H3 video mask sourceFrames is empty.", nameof(mask));
            }
            // Encode only what was supplied. Padding out to the target length would encode frames every one of
            // whose rows the mask discards, which is what exhausts a small card on a chained generation.
            int supplied = Math.Min(mask.SourceFrames.Count, frames);
            byte[][] resized = new byte[supplied][];
            for (int i = 0; i < supplied; i++)
            {
                cancel.ThrowIfCancellationRequested();
                resized[i] = VideoRecipeUtils.ResizeRgb24(mask.SourceFrames[i], width, height);
            }
            return resized;
        }
        if (mask.SourceImage is not null)
        {
            byte[] still = VideoRecipeUtils.ResizeRgb24(mask.SourceImage, width, height);
            byte[][] tiled = new byte[frames][];
            Array.Fill(tiled, still);
            return tiled;
        }
        if (mask.SourceVideo is null)
        {
            throw new ArgumentException("MiniMax-H3 video mask source is missing.", nameof(mask));
        }

        FfmpegProcessDecoder decoder = new FfmpegProcessDecoder();
        FfmpegProcessDecoder.Result decoded = decoder.DecodeAsync(mask.SourceVideo.Data, mask.SourceVideo.Format,
            maxFrames: frames, scaleWidth: width, scaleHeight: height, cancel).GetAwaiter().GetResult();
        if (decoded.Frames.Count == 0)
        {
            throw new ArgumentException("MiniMax-H3 video mask source decoded to zero frames.", nameof(mask));
        }
        List<byte[]> sourceFrames = new List<byte[]>(frames);
        for (int i = 0; i < frames; i++)
        {
            sourceFrames.Add(decoded.Frames[Math.Min(i, decoded.Frames.Count - 1)]);
        }
        decoded.Frames.Clear();
        return sourceFrames;
    }

    private unsafe Tensor EncodeAudioMaskSource(AudioClip source, int targetAudioT, CancellationToken cancel,
        MiniMaxH3StageClock? stages = null)
    {
        cancel.ThrowIfCancellationRequested();
        (float[] left, float[] right) = AudioClipCodec.DecodeStereo(source, _audioVaeEncoder!.Config.SampleRate);
        stages?.Lap("audio source decode");
        int samples = checked(targetAudioT * _audioVaeEncoder.SamplesPerLatentFrame);
        using Tensor waveform = new Tensor(new TensorShape(1, 2, samples), DType.F32);
        float* destination = (float*)waveform.DataPointer;
        int copied = Math.Min(samples, Math.Min(left.Length, right.Length));
        for (int i = 0; i < copied; i++)
        {
            destination[i] = left[i];
            destination[samples + i] = right[i];
        }
        using Tensor latent = _audioVaeEncoder.Encode(_vaeBackend, waveform);
        stages?.Lap("audio encode");
        int encodedT = checked((int)latent.Shape[3]);
        Tensor rows = MiniMaxH3Latents.PackAudio(latent, _config);
        if (encodedT == targetAudioT)
        {
            return rows;
        }
        if (encodedT < targetAudioT)
        {
            rows.Dispose();
            throw new InvalidOperationException(
                $"MiniMax-H3 audio-mask source encoded to {encodedT} frames, expected {targetAudioT}.");
        }
        Tensor cropped = CropChannelMajorRows(rows, encodedT, targetAudioT);
        rows.Dispose();
        return cropped;
    }

    /// <summary>Translates legacy start/end inputs and arbitrary signed anchors into one merged guide table, then
    /// VAE-encodes each modality in a single residency phase. Visual and audio payloads at the same frame merge;
    /// duplicate payloads of the same modality fail before weights are loaded.</summary>
    private void EncodeGuides(VideoRequest request, int width, int height, int frames,
        CancellationToken cancel, List<Keyframe> into, ConditioningWeightResidency weights)
    {
        IReadOnlyList<PreparedGuide> guides = PrepareGuides(request, width, height, frames, cancel);
        if (guides.Count == 0)
        {
            return;
        }
        bool hasVisual = guides.Any(static guide => guide.VisualFrames is not null);
        bool hasAudio = guides.Any(static guide => guide.Audio is not null);
        if (hasVisual && _videoVaeEncoder is null)
        {
            throw new InvalidOperationException(
                "MiniMax-H3 visual guides require a video VAE that carries its encoder half.");
        }
        if (hasAudio && _audioVaeEncoder is null)
        {
            throw new InvalidOperationException(
                "MiniMax-H3 audio guides require an audio VAE that carries its encoder half.");
        }

        Tensor?[] videoRows = new Tensor?[guides.Count];
        Tensor?[] audioRows = new Tensor?[guides.Count];
        Tensor?[] visionRgb = new Tensor?[guides.Count];
        int[] videoLatentFrames = new int[guides.Count];
        int[] audioLatentFrames = new int[guides.Count];
        try
        {
            if (hasVisual)
            {
                weights.EnsureVideo();
                for (int i = 0; i < guides.Count; i++)
                {
                    IReadOnlyList<byte[]>? visual = guides[i].VisualFrames;
                    if (visual is null)
                    {
                        continue;
                    }
                    using Tensor latent = visual.Count == 1
                        ? _videoVaeEncoder!.EncodeRgbFrame(_vaeBackend, visual[0], width, height, cancel)
                        : _videoVaeEncoder!.EncodeRgbClip(_vaeBackend, visual, width, height, cancel);
                    videoRows[i] = MiniMaxH3Latents.PackVideo(latent, _config);
                    videoLatentFrames[i] = checked(((int)latent.Shape[2] + _config.PatchT - 1) / _config.PatchT);
                    if (guides[i].PresentToVisionEncoder)
                    {
                        visionRgb[i] = RgbToTensor(visual[0], width, height);
                    }
                }
                _vaeBackend.Sync();
            }

            if (hasAudio)
            {
                weights.EnsureAudio();
                int targetAudioT = MiniMaxH3Geometry.AudioLatentFrames(frames);
                for (int i = 0; i < guides.Count; i++)
                {
                    if (guides[i].Audio is null)
                    {
                        continue;
                    }
                    (Tensor encodedRows, int encodedT) = EncodeAudioRows(guides[i].Audio!, cancel);
                    int remaining = MiniMaxH3Masking.GuideAudioLatentFrames(
                        targetAudioT, guides[i].FrameIndex);
                    int keep = Math.Min(encodedT, remaining);
                    if (keep <= 0)
                    {
                        encodedRows.Dispose();
                        throw new ArgumentException(
                            $"MiniMax-H3 audio guide at frame {guides[i].FrameIndex} starts after the target's "
                            + "remaining audio duration.");
                    }
                    if (keep == encodedT)
                    {
                        audioRows[i] = encodedRows;
                    }
                    else
                    {
                        audioRows[i] = CropChannelMajorRows(encodedRows, encodedT, keep);
                        encodedRows.Dispose();
                    }
                    audioLatentFrames[i] = keep;
                }
                _vaeBackend.Sync();
            }

            for (int i = 0; i < guides.Count; i++)
            {
                into.Add(new Keyframe
                {
                    FrameIndex = guides[i].FrameIndex,
                    VideoRows = videoRows[i],
                    AudioRows = audioRows[i],
                    VideoLatentFrames = videoLatentFrames[i],
                    AudioLatentFrames = audioLatentFrames[i],
                    VisionRgb = visionRgb[i],
                    VisionTokens = visionRgb[i] is null ? 0 : _textEncoder.VisionTokenCount(height, width),
                });
                videoRows[i] = null;
                audioRows[i] = null;
                visionRgb[i] = null;
            }
        }
        finally
        {
            foreach (Tensor? rows in videoRows)
            {
                rows?.Dispose();
            }
            foreach (Tensor? rows in audioRows)
            {
                rows?.Dispose();
            }
            foreach (Tensor? rgb in visionRgb)
            {
                rgb?.Dispose();
            }
        }

        Logs.Info($"[MiniMaxH3RecipePipeline] guides: {into.Count} merged anchor(s) at frame "
            + string.Join(", ", into.Select(static guide => guide.FrameIndex)) + ".");
    }

    /// <summary>Merges the start image, end frame and arbitrary guides into one anchor per frame index, before any
    /// VAE encode.</summary>
    internal static IReadOnlyList<PreparedGuide> PrepareGuides(VideoRequest request, int width, int height,
        int frames, CancellationToken cancel)
    {
        SortedDictionary<int, GuideBuilder> merged = new SortedDictionary<int, GuideBuilder>();
        if (request.InitImage is not null)
        {
            AddVisual(0, [FitLegacyGuideFrame(request.InitImage, width, height)], true);
        }
        if (request.VideoEndFrame is not null)
        {
            AddVisual(frames - 1, [FitLegacyGuideFrame(request.VideoEndFrame, width, height)], true);
        }

        foreach (VideoGuide guide in request.Guides ?? [])
        {
            cancel.ThrowIfCancellationRequested();
            int frameIndex = MiniMaxH3Masking.ResolveFrameIndex(guide.FrameIndex, frames);
            if (guide.Image is not null && guide.Video is not null)
            {
                throw new ArgumentException(
                    $"MiniMax-H3 guide at frame {guide.FrameIndex} cannot carry both image and video payloads.",
                    nameof(request));
            }
            if (guide.Image is null && guide.Video is null && guide.Audio is null)
            {
                throw new ArgumentException(
                    $"MiniMax-H3 guide at frame {guide.FrameIndex} has no visual or audio payload.",
                    nameof(request));
            }
            if (guide.Image is not null)
            {
                AddVisual(frameIndex, [VideoRecipeUtils.FitGuideFrame(guide.Image, width, height, guide.FitMode)], false);
            }
            else if (guide.Video is not null)
            {
                FfmpegProcessDecoder decoder = new FfmpegProcessDecoder();
                FfmpegProcessDecoder.Result decoded = decoder.DecodeAsync(
                    guide.Video.Data, guide.Video.Format, cancel).GetAwaiter().GetResult();
                int keep = MiniMaxH3Masking.GuideFrameCount(decoded.Frames.Count);
                List<byte[]> visual = new List<byte[]>(keep);
                for (int i = 0; i < keep; i++)
                {
                    cancel.ThrowIfCancellationRequested();
                    visual.Add(VideoRecipeUtils.FitGuideFrame(new ImageData
                    {
                        Rgb = decoded.Frames[i],
                        Width = decoded.Width,
                        Height = decoded.Height,
                    }, width, height, guide.FitMode));
                }
                decoded.Frames.Clear();
                AddVisual(frameIndex, visual, false);
            }
            if (guide.Audio is not null)
            {
                GuideBuilder builder = Get(frameIndex);
                if (builder.Audio is not null)
                {
                    throw new ArgumentException(
                        $"Multiple MiniMax-H3 audio guide payloads resolve to frame {frameIndex}.",
                        nameof(request));
                }
                builder.Audio = guide.Audio;
            }
        }

        return merged.Values.Select(static builder => new PreparedGuide
        {
            FrameIndex = builder.FrameIndex,
            VisualFrames = builder.VisualFrames,
            Audio = builder.Audio,
            PresentToVisionEncoder = builder.PresentToVisionEncoder,
        }).ToArray();

        GuideBuilder Get(int frameIndex)
        {
            if (!merged.TryGetValue(frameIndex, out GuideBuilder? builder))
            {
                builder = new GuideBuilder { FrameIndex = frameIndex };
                merged.Add(frameIndex, builder);
            }
            return builder;
        }

        void AddVisual(int frameIndex, IReadOnlyList<byte[]> visual, bool presentToVisionEncoder)
        {
            MiniMaxH3Masking.ValidateGuideFrameSpan(frameIndex, visual.Count, frames);
            GuideBuilder builder = Get(frameIndex);
            if (builder.VisualFrames is not null)
            {
                throw new ArgumentException(
                    $"Multiple MiniMax-H3 visual guide payloads resolve to frame {frameIndex}.", nameof(request));
            }
            builder.VisualFrames = visual;
            builder.PresentToVisionEncoder = presentToVisionEncoder;
        }
    }

    /// <summary>Preserves the original H3 init/end behavior: both legacy anchors were directly resized to the
    /// target, even when their aspect ratio differed. Arbitrary guides use their explicit fit mode instead.</summary>
    internal static byte[] FitLegacyGuideFrame(ImageData image, int width, int height) =>
        VideoRecipeUtils.FitGuideFrame(image, width, height, VideoGuideFitMode.Stretch);

    private static unsafe Tensor CropChannelMajorRows(Tensor rows, int sourceFrames, int keepFrames)
    {
        int channels = checked((int)rows.Shape[0] / sourceFrames);
        int features = checked((int)rows.Shape[1]);
        Tensor cropped = new Tensor(new TensorShape((long)channels * keepFrames, features), DType.F32);
        float* source = (float*)rows.DataPointer;
        float* destination = (float*)cropped.DataPointer;
        long bytesPerChannel = (long)keepFrames * features * sizeof(float);
        for (int channel = 0; channel < channels; channel++)
        {
            Buffer.MemoryCopy(source + (long)channel * sourceFrames * features,
                destination + (long)channel * keepFrames * features, bytesPerChannel, bytesPerChannel);
        }
        return cropped;
    }

    /// <summary>Turns already-annotated request clips into the exact Fun branch row contract. Model weights are
    /// deduplicated at recipe construction; this phase deliberately retains one condition per request stream so
    /// strengths and normalized windows stay independent.</summary>
    private void EncodeControls(VideoRequest request, int width, int height, int frames,
        CancellationToken cancel, List<MiniMaxH3FunControlCondition> into,
        ConditioningWeightResidency weights)
    {
        IReadOnlyList<VideoControl> requested = request.Controls ?? [];
        if (requested.Count == 0)
        {
            return;
        }

        List<(VideoControl Control, int ModelIndex)> active = new List<(VideoControl, int)>(requested.Count);
        foreach (VideoControl control in requested)
        {
            int modelIndex = ValidateControl(control);
            if (control.Strength != 0.0)
            {
                active.Add((control, modelIndex));
            }
        }
        if (active.Count == 0)
        {
            return;
        }
        if (_videoVaeEncoder is null)
        {
            throw new InvalidOperationException(
                "MiniMax-H3 Fun ControlNet requires a video VAE that carries its encoder half.");
        }

        int targetLatentT = MiniMaxH3Geometry.VideoLatentFrames(frames);
        int targetLatentH = height / VaeSpatialRatio;
        int targetLatentW = width / VaeSpatialRatio;
        weights.EnsureVideo();
        foreach ((VideoControl control, int modelIndex) in active)
        {
            cancel.ThrowIfCancellationRequested();
            IReadOnlyList<byte[]> controlFrames = DecodeControlFrames(
                control.Video, width, height, frames, cancel);
            using Tensor controlLatent = _videoVaeEncoder.EncodeRgbClip(
                _vaeBackend, controlFrames, width, height, cancel);
            ValidateControlLatent(controlLatent, targetLatentT, targetLatentH, targetLatentW, "control");

            Tensor? visibility = null;
            Tensor? sourceLatent = null;
            Tensor? rows = null;
            try
            {
                if (control.Kind == VideoControlKind.Inpaint)
                {
                    visibility = DecodeVisibilityLatent(control.VisibilityMask!, frames,
                        targetLatentT, targetLatentH, targetLatentW, cancel);
                    IReadOnlyList<byte[]> sourceFrames = DecodeControlFrames(
                        control.MaskedSource!, width, height, frames, cancel);
                    sourceLatent = _videoVaeEncoder.EncodeRgbClip(
                        _vaeBackend, sourceFrames, width, height, cancel);
                    ValidateControlLatent(sourceLatent, targetLatentT, targetLatentH, targetLatentW,
                        "masked source");
                }

                rows = MiniMaxH3FunControlInputBuilder.Build(controlLatent, visibility, sourceLatent,
                    _config.PatchT, _config.PatchH, _config.PatchW);
                into.Add(new MiniMaxH3FunControlCondition
                {
                    ModelIndex = modelIndex,
                    ControlRows = rows,
                    Strength = (float)control.Strength,
                    Start = (float)control.Start,
                    End = (float)control.End,
                    IsInpaint = control.Kind == VideoControlKind.Inpaint,
                });
                rows = null;
            }
            finally
            {
                rows?.Dispose();
                sourceLatent?.Dispose();
                visibility?.Dispose();
            }
        }
        _vaeBackend.Sync();

        Logs.Info($"[MiniMaxH3RecipePipeline] Fun ControlNet: {into.Count} active stream(s), "
            + $"{into.Select(static condition => condition.ModelIndex).Distinct().Count()} deduplicated branch(es).");
    }

    private int ValidateControl(VideoControl control)
    {
        ArgumentNullException.ThrowIfNull(control);
        if (string.IsNullOrWhiteSpace(control.Model))
        {
            throw new ArgumentException("A MiniMax-H3 control stream has no model path.", nameof(control));
        }
        string modelPath = VideoArtifactPath.Canonicalize(control.Model);
        if (!_funControlModelIndices.TryGetValue(modelPath, out int modelIndex))
        {
            throw new InvalidOperationException(
                $"MiniMax-H3 control model '{modelPath}' was not registered by the resolved VideoPlan. "
                + "Plan and construct the request with the same control inputs.");
        }
        if (control.Video.Data.Length == 0)
        {
            throw new ArgumentException("A MiniMax-H3 control stream has an empty video payload.", nameof(control));
        }
        if (!VideoControlValidation.IsValidStrength(control.Strength))
        {
            throw new ArgumentOutOfRangeException(nameof(control), control.Strength,
                "MiniMax-H3 control strength must be finite, non-negative, and representable as F32.");
        }
        if (!VideoControlValidation.IsValidWindow(control.Start, control.End))
        {
            throw new ArgumentOutOfRangeException(nameof(control),
                "MiniMax-H3 control windows must satisfy 0 <= start <= end <= 1.");
        }
        bool inpaint = control.Kind == VideoControlKind.Inpaint;
        if (inpaint && (control.VisibilityMask is null || control.MaskedSource is null))
        {
            throw new ArgumentException(
                "MiniMax-H3 Fun inpaint requires both visibility-mask and masked-source videos.", nameof(control));
        }
        if (!inpaint && (control.VisibilityMask is not null || control.MaskedSource is not null))
        {
            throw new ArgumentException(
                "Visibility-mask and masked-source payloads are valid only for a MiniMax-H3 Inpaint control.",
                nameof(control));
        }
        if (control.VisibilityMask is not null && control.VisibilityMask.Data.Length == 0
            || control.MaskedSource is not null && control.MaskedSource.Data.Length == 0)
        {
            throw new ArgumentException("MiniMax-H3 Fun inpaint payloads cannot be empty.", nameof(control));
        }
        return modelIndex;
    }

    /// <summary>Fits an already-preprocessed stream to the target canvas, truncating long clips and holding the
    /// last frame for short clips. Control kind never enters this path: it is provenance metadata, not a weight or
    /// pixel transform selector.</summary>
    private static IReadOnlyList<byte[]> DecodeControlFrames(VideoClip clip, int width, int height, int frames,
        CancellationToken cancel)
    {
        FfmpegProcessDecoder decoder = new FfmpegProcessDecoder();
        FfmpegProcessDecoder.Result decoded = decoder.DecodeAsync(clip.Data, clip.Format,
            maxFrames: frames, scaleWidth: width, scaleHeight: height, cancel).GetAwaiter().GetResult();
        if (decoded.Frames.Count == 0)
        {
            throw new ArgumentException("MiniMax-H3 control video decoded to zero frames.", nameof(clip));
        }
        byte[] last = decoded.Frames[^1];
        while (decoded.Frames.Count < frames)
        {
            decoded.Frames.Add(last);
        }
        return decoded.Frames;
    }

    /// <summary>Resizes white-is-visible mask values to the control latent grid with continuous temporal
    /// interpolation. Spatial scaling happens in ffmpeg before bytes cross the pipe.</summary>
    private static Tensor DecodeVisibilityLatent(VideoClip clip, int pixelFrames, int latentFrames,
        int latentHeight, int latentWidth, CancellationToken cancel)
    {
        FfmpegProcessDecoder decoder = new FfmpegProcessDecoder();
        FfmpegProcessDecoder.Result decoded = decoder.DecodeAsync(clip.Data, clip.Format,
            maxFrames: pixelFrames, scaleWidth: latentWidth, scaleHeight: latentHeight, cancel)
            .GetAwaiter().GetResult();
        if (decoded.Frames.Count == 0)
        {
            throw new ArgumentException("MiniMax-H3 inpaint visibility video decoded to zero frames.", nameof(clip));
        }

        Tensor visibility = new Tensor(
            new TensorShape([1L, 1, latentFrames, latentHeight, latentWidth]), DType.F32);
        float* output = (float*)visibility.DataPointer;
        int pixels = checked(latentHeight * latentWidth);
        for (int targetFrame = 0; targetFrame < latentFrames; targetFrame++)
        {
            double sourcePosition = latentFrames == 1 ? 0.0
                : targetFrame * (pixelFrames - 1.0) / (latentFrames - 1.0);
            int lowIndex = Math.Min((int)Math.Floor(sourcePosition), decoded.Frames.Count - 1);
            int highIndex = Math.Min(lowIndex + 1, decoded.Frames.Count - 1);
            float mix = (float)(sourcePosition - Math.Floor(sourcePosition));
            byte[] low = decoded.Frames[lowIndex];
            byte[] high = decoded.Frames[highIndex];
            float* frame = output + (long)targetFrame * pixels;
            for (int pixel = 0; pixel < pixels; pixel++)
            {
                int offset = pixel * 3;
                float lowValue = (low[offset] + low[offset + 1] + low[offset + 2]) / (3f * 255f);
                float highValue = (high[offset] + high[offset + 1] + high[offset + 2]) / (3f * 255f);
                frame[pixel] = lowValue + (highValue - lowValue) * mix;
            }
        }
        return visibility;
    }

    private void ValidateControlLatent(Tensor latent, int frames, int height, int width, string label)
    {
        TensorShape expected = new TensorShape([1L, _config.LatentsDim, frames, height, width]);
        if (latent.DType != DType.F32 || latent.Shape != expected)
        {
            throw new HartsyInferenceException(
                $"MiniMax-H3 Fun {label} encoded to {latent.DType} {latent.Shape}, expected F32 {expected}.");
        }
    }

    /// <summary>Interleaved RGB24 to the <c>[3, H, W]</c> tensor in [0, 1] the vision tower takes.</summary>
    private static unsafe Tensor RgbToTensor(byte[] rgb, int width, int height)
    {
        Tensor outT = new Tensor(new TensorShape(3, height, width), DType.F32);
        try
        {
            float* p = (float*)outT.DataPointer;
            long plane = (long)width * height;
            for (long pix = 0; pix < plane; pix++)
            {
                for (int c = 0; c < 3; c++)
                {
                    p[c * plane + pix] = rgb[pix * 3 + c] / 255f;
                }
            }
            return outT;
        }
        catch
        {
            // A fault while the output materializes or fills must not leave it behind.
            outT.Dispose();
            throw;
        }
    }

    /// <summary>Two interleaved-RGB24 frames as the <c>[2, 3, H, W]</c> stack in [0, 1] that fills one temporal patch.</summary>
    private static unsafe Tensor RgbPairToTensor(byte[] first, byte[] second, int width, int height)
    {
        Tensor outT = new Tensor(new TensorShape(2, 3, height, width), DType.F32);
        float* p = (float*)outT.DataPointer;
        long plane = (long)width * height;
        byte[][] pair = [first, second];
        for (int f = 0; f < pair.Length; f++)
        {
            byte[] rgb = pair[f];
            float* frame = p + f * 3 * plane;
            for (long pix = 0; pix < plane; pix++)
            {
                for (int c = 0; c < 3; c++)
                {
                    frame[c * plane + pix] = rgb[pix * 3 + c] / 255f;
                }
            }
        }
        return outT;
    }

    private static unsafe Tensor ConcatRows(IReadOnlyList<Tensor> parts)
    {
        long rows = 0;
        foreach (Tensor p in parts)
        {
            rows += p.Shape[0];
        }
        Tensor outT = new Tensor(new TensorShape(rows, parts[0].Shape[1]), DType.F32);
        float* dst = (float*)outT.DataPointer;
        long cursor = 0;
        foreach (Tensor p in parts)
        {
            long count = p.ElementCount;
            Buffer.MemoryCopy((void*)p.DataPointer, dst + cursor, count * 4, count * 4);
            cursor += count;
        }
        return outT;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        // Disposal can race with cache eviction/shutdown, and the placement backend's FreeWeights path is not an
        // ownership-neutral operation. Guard the complete transitive teardown, not only the inner diffusion
        // pipeline, so a second call cannot release warm-placed encoder weights twice.
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;

        // Warm-placed components skip the per-generation free, so this is the ONLY thing that hands their device
        // weights back. Before the host tensors are disposed, since those tensors are the device cache's keys.
        if (!ReferenceEquals(_textEncoderBackend, _backend))
        {
            _textEncoderBackend.FreeWeights(_textEncoder.EnumerateWeights());
        }
        if (!ReferenceEquals(_vaeBackend, _backend))
        {
            if (_videoVaeEncoder is not null) { _vaeBackend.FreeWeights(_videoVaeEncoder.EnumerateWeights()); }
            if (_audioVaeEncoder is not null) { _vaeBackend.FreeWeights(_audioVaeEncoder.EnumerateWeights()); }
        }
        if (!ReferenceEquals(_textEncoderBackend, _backend) || !ReferenceEquals(_vaeBackend, _backend))
        {
            Logs.Info("[MiniMaxH3RecipePipeline] Released warm-placed component weights from their placement "
                + "backends — those devices are back to baseline.");
        }
        _pipeline.Dispose();
        _textEncoder.Dispose();
        _videoVaeEncoder?.Dispose();
        _audioVaeEncoder?.Dispose();
        _clipSeg.Dispose();
        // After the transformer that reads them: the merged tensors are the DiT's weights, not copies.
        _loraStack?.Dispose();
        _pddLoraStack?.Dispose();
        foreach (IDisposable loader in _loaders)
        {
            loader.Dispose();
        }
    }
}
