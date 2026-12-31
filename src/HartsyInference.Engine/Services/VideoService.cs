using System.Globalization;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Cuda;
using HartsyInference.Vulkan;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;

namespace HartsyInference.Engine.Services;

/// <summary>Video-generation service: resolves the checkpoint's family recipe from the <see cref="VideoRecipeRegistry"/>, constructs (and caches) the pipeline, and returns the decoded frames plus the soundtrack <see cref="VideoAudioResolver"/> selects for them. Composition features are applied by the feature-resolver phase (E-IMG-4); a request that sets one is rejected rather than silently ignored.</summary>
public sealed partial class VideoService : IVideoService, IVideoPlanningService
{
    private readonly InferenceEngine _engine;

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal VideoService(InferenceEngine engine) => _engine = engine;

    /// <summary>Resolves SwarmUI's literal <c>&lt;weight[N]:text&gt;</c>/<c>&lt;alternate:...&gt;</c>/
    /// <c>&lt;fromto[N]:...&gt;</c> tags upstream of every video recipe pipeline, so no pipeline ever sees tag garbage
    /// — the same treatment as <c>ImagesService</c>, and through the same helper. The emphasis grammar survives only
    /// for a family whose recipe declares a <see cref="PromptWeightingMode"/>; no video recipe consumes a multi-variant
    /// <c>ConditioningSchedule</c> yet, so the scheduling tags always collapse to their step-0 value.</summary>
    private static VideoRequest NormalizePromptTags(VideoRequest request, PromptWeightingMode weighting) => request with
    {
        Prompt = PromptFeatureFlattening.Prepare(request.Prompt, weighting),
        NegativePrompt = PromptFeatureFlattening.Prepare(request.NegativePrompt, weighting),
    };

    /// <inheritdoc/>
    /// <exception cref="RecipeNotRegisteredException">The model's family has no video recipe, so there is nothing to plan with.</exception>
    public async Task<VideoPlan> PlanAsync(ModelSpec spec, VideoRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        // Planning may probe sparse attention or checkpoint-specific backend capabilities.
        using InferenceEngine.RecipeOperation planning = _engine.BeginRecipeOperation();
        if (request.Memory is not null || _engine.MemoryPolicy is not null) _engine.ResolvePrimaryMemory(request.Memory);
        VideoRequestExecutionBinding binding = VideoRequestExecutionBinding.Create(spec, request);
        ModelSpec plannedSpec = binding.Model;
        VideoRequest plannedRequest = binding.Request;
        string familyId = RecipeResolution.VideoFamilyIdFor(plannedSpec);
        (IVideoRecipe? recipe, ResolvedModelVariant? variant) = RecipeResolution.ResolveVideo(plannedSpec);
        if (recipe is null)
        {
            throw new RecipeNotRegisteredException(Modality.Video, familyId, VideoRecipeRegistry.RegisteredNames);
        }
        VideoRecipeDeclaration declaration = VideoRecipeDeclaration.For(recipe, familyId, variant,
            RecipeResolution.VideoFeaturesFor(recipe, variant, plannedSpec.LocalPath));
        VideoPlan plan = await VideoProfileResolver.ResolveAsync(plannedSpec, plannedRequest, declaration, cancel)
            .ConfigureAwait(false);
        plan = plan with
        {
            SourceRequest = request,
            RequestBinding = binding,
        };
        plan = ApplyH3VsaReleaseGate(plan);
        plan = ApplyH3ExpansionReleaseGate(plan, plannedRequest);
        plan = ApplySeparateVocalsGate(plan, plannedRequest);
        if (!plan.IsValid)
        {
            return VideoRequestExecutionBinding.BindPlan(plan);
        }
        bool sparseBackendSupported = true;
        string? sparseBackendFailure = null;
        if (plan.Profile.Attention != VideoAttentionKind.Dense)
        {
            // Ask the backend, not the selector's spelling: a backend that implements the native sparse profile
            // answers for itself, and one that does not is refused below whatever it is called.
            try
            {
                sparseBackendSupported = _engine.Backend.SupportsVideoSparseAttention;
            }
            // Left uncaught, a probe failure faults planning instead of producing the video.vsa.backend_unsupported
            // issue this block exists to produce.
            catch (Exception error) when (IsBackendProbeFailure(error))
            {
                RecordSparseBackendFailure(error);
            }
        }

        void RecordSparseBackendFailure(Exception error)
        {
            sparseBackendSupported = false;
            sparseBackendFailure = error.Message;
            Logs.Error("[VideoPlan] Native sparse-attention backend capability probe failed.", error);
        }

        if (plan.Profile.Attention != VideoAttentionKind.Dense && !sparseBackendSupported)
        {
            List<VideoPlanIssue> issues = new List<VideoPlanIssue>(plan.Issues)
            {
                new VideoPlanIssue
                {
                    Code = "video.vsa.backend_unsupported",
                    Severity = VideoPlanIssueSeverity.Error,
                    Message = $"Profile '{plan.Profile.Id}' requires native sparse attention; "
                        + $"backend '{_engine.BackendDescription}' cannot execute it"
                        + (sparseBackendFailure is null ? "." : $": {sparseBackendFailure}"),
                    Field = nameof(VideoRequest.SparseAttentionPolicy),
                },
            };
            plan = plan with { Issues = issues };
        }
        if (plan.IsValid && recipe is IVideoDeviceCheck check)
        {
            plan = ApplyDeviceCheck(plan, check);
        }
        return VideoRequestExecutionBinding.BindPlan(plan);
    }

    /// <summary>What constructing or asking the engine's backend can throw. Constructing the backend is part of a plan-time probe, so its
    /// construction failures are probe failures: a Vulkan loader present with no compatible device throws VulkanException, and an out-of-range
    /// ordinal throws ArgumentOutOfRangeException. Adding a backend package means adding its construction exception here, until the backend
    /// registry makes the probe generic.</summary>
    private static bool IsBackendProbeFailure(Exception error) => error is CudaException or VulkanException or DllNotFoundException
        or EntryPointNotFoundException or BadImageFormatException or PlatformNotSupportedException or NotSupportedException
        or ArgumentOutOfRangeException;

    /// <summary>Adds the recipe's refusal of this engine's device. A checkpoint that is not on disk yet adds nothing, and neither does a backend
    /// that does not construct or a checkpoint whose headers do not read (both logged): generation reports those itself, and the recipe asks
    /// again when it loads.</summary>
    private VideoPlan ApplyDeviceCheck(VideoPlan plan, IVideoDeviceCheck check)
    {
        if (plan.Model.LocalPath is not { Length: > 0 } path || !(File.Exists(path) || Directory.Exists(path)))
        {
            return plan;
        }
        string? refusal;
        try
        {
            refusal = check.DeviceRefusal(_engine.Backend, path);
        }
        catch (Exception error) when (IsBackendProbeFailure(error) || error is IOException or UnauthorizedAccessException
            or InvalidDataException or System.Text.Json.JsonException or HartsyInference.Core.Exceptions.HartsyInferenceException)
        {
            Logs.Warning($"[VideoPlan] The device check of '{plan.Profile.FamilyId}' did not run: {error.Message}");
            return plan;
        }
        if (refusal is null)
        {
            return plan;
        }
        List<VideoPlanIssue> issues = new List<VideoPlanIssue>(plan.Issues)
        {
            new VideoPlanIssue
            {
                Code = "video.memory.weights_do_not_fit",
                Severity = VideoPlanIssueSeverity.Error,
                Message = refusal,
                Field = "backend",
            },
        };
        return plan with { Issues = issues };
    }

    /// <summary>Refuses <see cref="VideoRequest.SeparateDrivingVocals"/> when there is no driving audio to separate.</summary>
    internal static VideoPlan ApplySeparateVocalsGate(VideoPlan plan, VideoRequest request)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(request);
        VideoPlanIssue? issue = SeparateVocalsIssue(request);
        if (issue is null)
        {
            return plan;
        }
        List<VideoPlanIssue> issues = new List<VideoPlanIssue>(plan.Issues) { issue };
        return plan with { Issues = issues };
    }

    /// <summary>The planning error for a vocal-separation request that has no driving audio; null when the request is fine.</summary>
    internal static VideoPlanIssue? SeparateVocalsIssue(VideoRequest request) =>
        request.SeparateDrivingVocals && request.VideoAudioReference is null
            && request.Speakers is not ({ First.Audio: not null } or { Second.Audio: not null })
            ? new VideoPlanIssue
            {
                Code = "video.separate_vocals.no_driving_audio",
                Severity = VideoPlanIssueSeverity.Error,
                Message = "Vocal separation applies to the driving audio, and this request has none.",
                Field = nameof(VideoRequest.SeparateDrivingVocals),
            }
            : null;

    /// <summary>Replaces the driving audio with its separated vocals (44.1 kHz stereo) so the recipe conditions on speech alone.</summary>
    private async Task<VideoRequest> SeparateDrivingVocalsAsync(VideoRequest request, CancellationToken cancel)
    {
        if (request.Speakers is { } speakers)
        {
            // Each speaker is separated on its own, over the same length; the recording stays on the speaker for the soundtrack.
            VideoSpeaker first = await SeparateSpeakerAsync(speakers.First, "first", request, cancel).ConfigureAwait(false);
            VideoSpeaker second = await SeparateSpeakerAsync(speakers.Second, "second", request, cancel).ConfigureAwait(false);
            return request with { Speakers = speakers with { First = first, Second = second }, SeparateDrivingVocals = false };
        }
        AudioClip driving = request.VideoAudioReference
            ?? throw new ArgumentException("SeparateDrivingVocals needs VideoAudioReference.", nameof(request));
        double? seconds = DrivingAudioSeconds(request);
        Logs.Info("[VideoAudio] Separating the driving audio's vocals on the CPU before generation"
            + (seconds is null ? "; this can take minutes." : $" ({seconds.Value:0.0}s of audio); this can take minutes."));
        SeparatedVocals vocals = await _engine.FxInternal.SeparateVocalsClipAsync(driving, seconds, cancel).ConfigureAwait(false);
        return request with { VideoAudioReference = vocals.Stem, SeparatedSpeech16k = vocals.Speech16k, SeparateDrivingVocals = false };
    }

    /// <summary>The speaker with its separated 16 kHz speech beside its recording; a silent speaker comes back as it is.</summary>
    private async Task<VideoSpeaker> SeparateSpeakerAsync(VideoSpeaker speaker, string which, VideoRequest request, CancellationToken cancel)
    {
        if (speaker.Audio is not { } recording)
        {
            return speaker;
        }
        double? seconds = DrivingAudioSeconds(request);
        Logs.Info($"[VideoAudio] Separating the {which} speaker's vocals on the CPU before generation"
            + (seconds is null ? "; this can take minutes." : $" ({seconds.Value:0.0}s of audio); this can take minutes."));
        SeparatedVocals vocals = await _engine.FxInternal.SeparateVocalsClipAsync(recording, seconds, cancel).ConfigureAwait(false);
        return speaker with { SeparatedSpeech16k = vocals.Speech16k };
    }

    /// <summary>Seconds of driving audio the clip can use: its frame total over its rate, plus one second of margin as LongCat adds. Null when either is unknown, which separates the whole track.</summary>
    internal static double? DrivingAudioSeconds(VideoRequest request)
    {
        // A total at or under Frames generates one chunk, so the clip is never shorter than Frames.
        int? total = request.ChainTotalFrames ?? request.AnimateTotalFrames;
        int? frames = total is null ? request.Frames : Math.Max(request.Frames ?? 0, total.Value);
        if (frames is not > 0 || request.Fps is not > 0)
        {
            return null;
        }
        // The one second is LongCat's own margin; the separator also processes one extra chunk past the target when it crops.
        return frames.Value / (double)request.Fps.Value + 1d;
    }

    /// <summary>Blocks VSA execution in published builds until its real-weight, memory, and performance gates pass.
    /// ComfySol64V1 (Kijai's consolidated FastH3 checkpoint, hash 7221ae65...) cleared a real-weight generation
    /// against the exact published artifact — 4-step T2VA clip, coherent frames, finite stereo audio, native
    /// ComfySol64V1 execution path — and is released. Every other sparse profile (FastVideoVsa64V1, any future
    /// reserved 256-token profile) remains gated until it independently clears the same bar; do not widen this
    /// check to "any non-Dense attention" without a fresh real-weight run for that specific profile.</summary>
    internal static VideoPlan ApplyH3VsaReleaseGate(VideoPlan plan)
    {
        ArgumentNullException.ThrowIfNull(plan);
        if (plan.Profile.Attention is VideoAttentionKind.Dense or VideoAttentionKind.ComfySol64V1)
        {
            return plan;
        }
        List<VideoPlanIssue> issues = new List<VideoPlanIssue>(plan.Issues)
        {
            new VideoPlanIssue
            {
                Code = "video.vsa.release_blocked",
                Severity = VideoPlanIssueSeverity.Error,
                Message = $"Profile '{plan.Profile.Id}' requires the validation-pending MiniMax-H3 VSA runtime. "
                    + "Its real-weight, performance, and peak-memory release gates have not passed, so this "
                    + "published build cannot execute it.",
                Field = nameof(VideoRequest.SparseAttentionPolicy),
            },
        };
        return plan with { Issues = issues };
    }

    /// <summary>Prevents structurally implemented expansion paths from becoming release claims before their
    /// operator-provided real-model generation and output-inspection gates have passed.</summary>
    internal static VideoPlan ApplyH3ExpansionReleaseGate(VideoPlan plan, VideoRequest request)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(request);
        if (!string.Equals(plan.Profile.FamilyId, "minimax-h3", StringComparison.OrdinalIgnoreCase))
        {
            return plan;
        }

        List<string> pending = [];
        if (plan.Profile.Acceleration is VideoAccelerationKind.Turbo or VideoAccelerationKind.Pdd)
        {
            pending.Add(plan.Profile.Acceleration.ToString());
        }
        if (plan.Profile.Task == VideoTaskFamily.Hybrid)
        {
            pending.Add("Hybrid");
        }
        if (request.Controls is { Count: > 0 })
        {
            pending.Add("Fun ControlNet");
        }
        if (request.Guides is { Count: > 0 })
        {
            pending.Add("arbitrary guides");
        }
        if (request.VideoDenoiseMask is not null || request.AudioDenoiseMask is not null)
        {
            pending.Add("AV denoise masks");
        }
        // Driving audio cleared this bar on 2026-09-17 against the fp8 FL2VA base. It locks every audio row to a
        // supplied track, so like chaining it builds its mask inside the pipeline and never sets the request
        // objects gated above. Evidence, same seed and prompt with only the locked track differing: the output
        // audio correlates 0.9771 (speech) and 0.9804 (a YuE2 song) with the driving track through the VAE
        // round-trip, against 0.0030 for an undriven run at the same seed; a silence-driven run emits rms 0.00002
        // rather than inventing a soundtrack; and a 243-frame chained run held 0.9818 overall with no per-segment
        // sag (0.9872/0.9777/0.9863/0.9801). Operator-inspected: the mouth tracks both speech and sung lyrics.
        // Long-form chaining cleared this bar on 2026-09-16 against the fp8 FL2VA base: 3 chained segments at
        // 512x288x141f produced one 345-frame clip whose video and audio both ran 14.375 s, and whose seams sat
        // inside the clip's own adjacent-frame SSIM distribution (0.8856 and 0.9202 against a 0.8627 minimum and
        // 0.9492 median) — a busier-than-average step, not a cut. It is released; the entries above are not, and
        // chaining does not carry them, since it never sets the guide or mask request objects.
        if (plan.ComponentFormats.TryGetValue("videoVae", out string? videoVaeFormat)
            && videoVaeFormat.Contains("int8", StringComparison.OrdinalIgnoreCase))
        {
            pending.Add("int8 video VAE");
        }
        if (pending.Count == 0)
        {
            return plan;
        }

        List<VideoPlanIssue> issues = new List<VideoPlanIssue>(plan.Issues)
        {
            new VideoPlanIssue
            {
                Code = "video.h3_expansion.release_blocked",
                Severity = VideoPlanIssueSeverity.Error,
                Message = $"Profile '{plan.Profile.Id}' requires validation-pending {string.Join(", ", pending.Distinct(StringComparer.Ordinal))}. "
                    + "Its operator-provided real-generation and output-inspection release gate has not passed, "
                    + "so this published build cannot execute it.",
                Field = nameof(ModelSpec.ProfileId),
            },
        };
        return plan with { Issues = issues };
    }

    /// <summary>The conditioning <paramref name="request"/> asks for, one bit per object actually set.</summary>
    internal static VideoFeatures RequestedFeatures(VideoRequest request)
    {
        VideoFeatures features = VideoFeatures.None;
        if (request.InitImage is not null)
        {
            features |= VideoFeatures.InitImage;
        }
        if (request.VideoEndFrame is not null)
        {
            features |= VideoFeatures.EndFrame;
        }
        if (request.Loras is not null)
        {
            features |= VideoFeatures.Lora;
        }
        if (request.ReferenceImages is { Count: > 0 })
        {
            features |= VideoFeatures.ReferenceImages;
        }
        if (request.ReferenceVideos is { Count: > 0 })
        {
            features |= VideoFeatures.ReferenceVideos;
        }
        if (request.ReferenceAudios is { Count: > 0 })
        {
            features |= VideoFeatures.ReferenceAudios;
        }
        if (request.VideoAudioReference is not null)
        {
            features |= VideoFeatures.DrivingAudio;
        }
        if (request.Guides is { Count: > 0 })
        {
            features |= VideoFeatures.Guides;
        }
        if (request.VideoDenoiseMask is not null)
        {
            features |= VideoFeatures.VideoDenoiseMask;
        }
        if (request.AudioDenoiseMask is not null)
        {
            features |= VideoFeatures.AudioDenoiseMask;
        }
        if (request.Controls is { Count: > 0 })
        {
            features |= VideoFeatures.VideoControlNet;
            if (request.Controls.Any(control => control.Kind == VideoControlKind.Inpaint))
            {
                features |= VideoFeatures.VideoInpaint;
            }
        }
        if (request.DrivingVideo is not null || request.DrivingPoseVideo is not null || request.DrivingFaceVideo is not null)
        {
            features |= VideoFeatures.DrivingVideo;
        }
        if (request.ChainTotalFrames is not null)
        {
            features |= VideoFeatures.LongFormChain;
        }
        if (request.VideoContinuation is not null)
        {
            features |= VideoFeatures.VideoContinuation;
        }
        if (request.Speakers is not null)
        {
            features |= VideoFeatures.MultiSpeaker;
        }
        return features;
    }

    /// <inheritdoc/>
    public async Task<VideoGenerationResult> GenerateAsync(ModelSpec spec, VideoRequest request, IProgress<StepPreview>? progress = null,
        CancellationToken cancel = default)
    {
        using InferenceEngine.RecipeOperation opening = _engine.BeginRecipeOperation();
        VideoPlan plan = await PlanAsync(spec, request, cancel).ConfigureAwait(false);
        return await GenerateAsync(plan, request, progress, cancel).ConfigureAwait(false);
    }

    /// <inheritdoc/>
    public async Task<VideoGenerationResult> GenerateAsync(VideoPlan plan, VideoRequest request,
        IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(request);
        using InferenceEngine.RecipeOperation opening = _engine.BeginRecipeOperation();
        VideoPlan executionPlan = VideoRequestExecutionBinding.RequirePlannedState(plan);
        VideoRequest executionRequest = VideoRequestExecutionBinding.RequireUnchanged(executionPlan, request);
        LogPlan(executionPlan);
        executionPlan.ThrowIfInvalid();
        VideoRequest effectiveRequest = NormalizePromptTags(executionPlan.EffectiveSettings.Apply(executionRequest),
            InferenceEngine.VideoPromptWeightingFor(executionPlan.Model));
        if (effectiveRequest.Memory is not null || _engine.MemoryPolicy is not null)
        {
            // A caller may execute a previously prepared plan on a different engine.
            _engine.ResolvePrimaryMemory(effectiveRequest.Memory);
            effectiveRequest = effectiveRequest with
            {
                Vram = RecipeMemoryAdmission.Overrides(_engine.MemoryPolicy, effectiveRequest.Memory, effectiveRequest.Vram),
            };
        }
        if (effectiveRequest.SeparateDrivingVocals)
        {
            effectiveRequest = await SeparateDrivingVocalsAsync(effectiveRequest, cancel).ConfigureAwait(false);
        }

        return await Task.Run(
            () =>
            {
                using IDisposable vramScope = VramPolicyScope.Push(
                    effectiveRequest.Vram is null ? null : VramPolicyRegistry.Resolve(_engine.Backend, effectiveRequest.Vram));
                // Same lifetime as the VRAM scope, and for the same reason: settings read DURING the
                // generation would otherwise answer from the machine's configuration, since the pipeline is cached.
                using IDisposable settingsScope = KnobProfileScope.Push(effectiveRequest.Settings?.Resolve());
                VideoArtifactFileBinding.RequireUnchanged(executionPlan);
                LeasedVideoRecipe leased = _engine.GetOrConstructVideoRecipeLeased(
                    executionPlan.Model, effectiveRequest, executionPlan, cancel);
                using IDisposable videoLease = leased.Lease;
                IVideoRecipePipeline pipeline = leased.Pipeline;
                VideoRequest run = GenerationRequest(pipeline, effectiveRequest);
                VideoGenerationResult result = _engine.GenerateWithReservation(
                    reservation => pipeline is MovieRollRecipePipeline movie
                        ? movie.Generate(run, executionPlan.EffectiveSettings, progress, cancel, reservation)
                        : pipeline.Generate(run, executionPlan.EffectiveSettings, progress, cancel),
                    executionPlan.Model, GenerationWork(executionPlan.EffectiveSettings, effectiveRequest, leased), cancel);
                // An explicit request fps always wins; else a pipeline-pinned rate (e.g. a decoded driving clip's,
                // so motion speed matches the driving video); else the family default the resolver applied.
                int? fps = executionRequest.Fps ?? result.Fps ?? effectiveRequest.Fps;
                if (result.Fps != fps)
                {
                    result = result with { Fps = fps };
                }
                double seconds = VideoAudioResolver.VideoSeconds(result.Frames.Count, fps);
                VideoGenerationResult withAudio = VideoAudioResolver.Resolve(result, effectiveRequest, seconds);
                return withAudio with
                {
                    Execution = BuildExecutionSummary(executionPlan),
                    Recipe = executionPlan.Recipe,
                    Provenance = FpsProvenance(executionPlan, executionRequest.Fps, fps),
                };
            },
            cancel).ConfigureAwait(false);
    }

    /// <summary>The plan's provenance with the frame rate the result actually carries: a rate the pipeline pinned from
    /// an input clip replaces the plan's, reported as derived over a default and as normalized over a caller's value.</summary>
    private static IReadOnlyDictionary<string, ResolvedParameter> FpsProvenance(VideoPlan plan, int? requested, int? fps)
    {
        if (fps is not int pinned || pinned == plan.EffectiveSettings.Fps)
        {
            return plan.Provenance;
        }
        string value = pinned.ToString(CultureInfo.InvariantCulture);
        ResolvedParameter entry = requested is int asked
            ? new ResolvedParameter(value, ParameterSource.Normalized,
                $"requested {asked.ToString(CultureInfo.InvariantCulture)}, pinned by the pipeline's input clip")
            : new ResolvedParameter(value, ParameterSource.Derived, "pinned by the pipeline's input clip");
        return ParameterProvenance.With(plan.Provenance, nameof(VideoRequest.Fps), entry);
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<VideoFrame> GenerateFramesAsync(ModelSpec spec, VideoRequest request,
        IProgress<StepPreview>? progress = null, [EnumeratorCancellation] CancellationToken cancel = default)
    {
        using ReleasableLease opening = new(_engine.BeginRecipeOperation());
        VideoPlan plan = await PlanAsync(spec, request, cancel).ConfigureAwait(false);
        VideoPlan executionPlan = VideoRequestExecutionBinding.RequirePlannedState(plan);
        VideoRequest executionRequest = VideoRequestExecutionBinding.RequireUnchanged(executionPlan, request);
        LogPlan(executionPlan);
        executionPlan.ThrowIfInvalid();
        VideoRequest resolved = NormalizePromptTags(executionPlan.EffectiveSettings.Apply(executionRequest),
            InferenceEngine.VideoPromptWeightingFor(executionPlan.Model));
        if (resolved.Memory is not null || _engine.MemoryPolicy is not null)
        {
            _engine.ResolvePrimaryMemory(resolved.Memory);
            resolved = resolved with
            {
                Vram = RecipeMemoryAdmission.Overrides(_engine.MemoryPolicy, resolved.Memory, resolved.Vram),
            };
        }
        VideoArtifactFileBinding.RequireUnchanged(executionPlan);
        using IDisposable vramScope = VramPolicyScope.Push(
            resolved.Vram is null ? null : VramPolicyRegistry.Resolve(_engine.Backend, resolved.Vram));
        using IDisposable settingsScope = KnobProfileScope.Push(resolved.Settings?.Resolve());
        LeasedVideoRecipe leased = _engine.GetOrConstructVideoRecipeLeased(executionPlan.Model, resolved, executionPlan, cancel);
        opening.Release();
        // The stream takes the lease: its producer releases it when it finishes, so eviction waits for the whole stream.
        IDisposable videoLease = leased.Lease;
        IVideoRecipePipeline pipeline = leased.Pipeline;
        VideoRequest run;
        MemoryEstimateRequest work;
        try
        {
            if (!pipeline.SupportsStreaming)
                throw new NotSupportedException(
                    $"Video model family '{InferenceEngine.FamilyIdFor(executionPlan.Model)}' does not support streaming generation.");
            run = GenerationRequest(pipeline, resolved);
            work = GenerationWork(executionPlan.EffectiveSettings, resolved, leased);
        }
        catch
        {
            videoLease.Dispose();
            throw;
        }
        // Frames come from a background producer that owns the lease; see VideoFrameStream.
        await foreach (VideoFrame frame in VideoFrameStream.Produce(pipeline, run, executionPlan.EffectiveSettings, progress,
            videoLease, ct => _engine.EnterRecipeGeneration(executionPlan.Model, work, ct), cancel).ConfigureAwait(false))
        {
            yield return frame;
        }
    }

    /// <summary>The admission gate and the executing phase handoff must see the same server limits.</summary>
    private VideoRequest GenerationRequest(IVideoRecipePipeline pipeline, VideoRequest request) =>
        pipeline is PixVidRecipePipeline or WanVideoRecipePipeline or MovieRollRecipePipeline && (request.Memory is not null || _engine.MemoryPolicy is not null)
            ? request with { Memory = RecipeMemoryAdmission.GenerationMemory(_engine.MemoryPolicy, request.Memory) }
            : request;

    private static MemoryEstimateRequest GenerationWork(VideoEffectiveSettings settings, VideoRequest request, LeasedVideoRecipe leased) =>
        new(settings.Width, settings.Height, settings.Frames, Vram: request.Vram)
        {
            Memory = request.Memory,
            EffectivePlacement = leased.EffectivePlacement,
            WanExperts = leased.WanExperts,
            VideoInput = leased.Pipeline is WanVideoRecipePipeline { InContext: false } ? VideoInputGeometry.From(request) : null,
        };

    /// <summary>Builds an exact H3 execution summary. Generic video families still perform family-specific
    /// geometry/schedule normalization inside their pipelines; reporting their pre-pipeline plan as "actual" would
    /// be false, so they remain null until each family exposes its own final-resolution contract.</summary>
    internal static VideoExecutionSummary? BuildExecutionSummary(VideoPlan plan)
    {
        if (!string.Equals(plan.Profile.FamilyId, "minimax-h3", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }
        VideoEffectiveSettings settings = plan.EffectiveSettings;
        return new VideoExecutionSummary
        {
            ProfileId = plan.Profile.Id,
            Task = plan.Profile.Task,
            Acceleration = plan.Profile.Acceleration,
            Attention = plan.Profile.Attention,
            Width = settings.Width,
            Height = settings.Height,
            Frames = settings.Frames,
            Fps = settings.Fps,
            Seed = settings.Seed,
            Steps = settings.Steps,
            CfgScale = settings.CfgScale,
            FlowShift = settings.FlowShift,
            AudioFlowShift = settings.AudioFlowShift,
            Sampler = settings.Sampler,
            Scheduler = settings.Scheduler,
            ExecutionPath = plan.Profile.Attention != VideoAttentionKind.Dense
                ? plan.Profile.Attention.ToString()
                : plan.Profile.Acceleration.ToString(),
            ComponentFormats = plan.ComponentFormats,
        };
    }

    /// <summary>One line naming where every effective setting came from, then each planning warning.</summary>
    private static void LogPlan(VideoPlan plan)
    {
        Logs.Info($"[VideoPlan] {ParameterProvenance.Describe(plan.Recipe, plan.Provenance)}");
        foreach (VideoPlanIssue issue in plan.Issues)
        {
            if (issue.Severity == VideoPlanIssueSeverity.Warning)
            {
                Logs.Warning($"[VideoPlan][{issue.Code}] {issue.Message}");
            }
        }
    }
}
