using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Services;

/// <summary>Opens Duo conversations on an engine: plans the release's Realization through the video planner and leases its pipeline, opens the Intent
/// (quantized and split as asked) and its protocol stream, encodes the user's still clip once, opens the recogniser, checks the memory plan and
/// returns the session. The phases run one after the other on the engine's device (and the Intent's extra devices); the device slots are held
/// around the Intent's load, its prefix forward and the still encode, and the session holds them for each of its own device steps. The Intent
/// runs on backends of its own on those devices, since its packed route changes settings on the backends it is given. The recogniser's weights are
/// placed on the engine's device right after it opens, so the memory plan counts them. The plan is checked once the recogniser is placed, as soon
/// as the Intent's weights are loaded (before its prefix forward, its context and the still encode), and again with all of it placed.</summary>
public sealed class DuoConversationService(InferenceEngine engine) : IDuoConversationService
{
    /// <summary>Makes the backend the Intent runs on for the engine's device; null makes a fresh one of the device's kind. The seam the tests put a
    /// memory-tracking device behind. The service owns what it returns.</summary>
    internal Func<DeviceKind, IBackend>? IntentBackendFactory { get; init; }

    /// <summary>Opens the resolved recogniser; null opens it on the engine (<see cref="DuoSpeechSelection"/>). The seam the tests put a scripted
    /// recogniser behind to see which selection the service opens. The session owns what it returns.</summary>
    internal Func<DuoSpeechSelection, CancellationToken, Task<IDuoUserSpeechTranscriber>>? TranscriberFactory { get; init; }

    /// <summary>The request's recogniser, resolved, or null for typed turns only.</summary>
    /// <exception cref="ArgumentException">An engine without a model, an unknown engine, or a reference that is not one.</exception>
    /// <exception cref="FileNotFoundException">The recogniser's files are not on disk; nothing is downloaded.</exception>
    internal static DuoSpeechSelection? SpeechSelection(DuoConversationRequest request)
    {
        if (request.SpeechModel is null)
        {
            return string.IsNullOrWhiteSpace(request.SpeechEngine) ? null
                : throw new ArgumentException("A speech engine needs a speech model: the files it opens from.", nameof(request));
        }
        return DuoSpeechSelection.Resolve(request.SpeechEngine, request.SpeechModel);
    }

    /// <summary>The grey still the Intent sees when no user image is given.</summary>
    private const int StillWidth = 96, StillHeight = 72;

    /// <summary>Opens a conversation. Refusals (planning issues, a memory plan that does not fit, a missing Intent folder) throw before any block
    /// runs, and everything opened so far is released.</summary>
    /// <exception cref="ArgumentException">The request or its release does not fit Duo.</exception>
    /// <exception cref="DuoMemoryPlanException">The memory plan does not fit.</exception>
    /// <exception cref="FileNotFoundException">The recogniser's files are not on disk.</exception>
    /// <exception cref="DuoSpeechModelException">The recogniser's files are there but do not open.</exception>
    public async Task<DuoConversationSession> OpenAsync(DuoConversationRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Voice is not null)
        {
            throw new ArgumentException("Duo v1 has no voice input: the assistant's voice comes from the release's audio model and the portrait, "
                + "not from a reference clip. Leave the voice out.", nameof(request));
        }
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Description);
        request.Options.Validate();
        if (request.Refusal() is { } outOfRange)
        {
            throw new ArgumentException(outOfRange, nameof(request));
        }
        string release = request.Model.LocalPath
            ?? throw new ArgumentException("A Duo conversation needs the release folder as the model's local path.", nameof(request));
        string intentDir = Path.Combine(release, "intent"), adapterDir = Path.Combine(release, "intent_adapter");
        if (!Directory.Exists(intentDir) || !Directory.Exists(adapterDir))
        {
            // The message names no server path: it can reach an HTTP client.
            throw new ArgumentException("The release folder has no intent/ and intent_adapter/ folders; a conversation needs the release's Intent.",
                nameof(request));
        }
        if (request.IntentQuant is not null && string.IsNullOrWhiteSpace(request.IntentQuantCache))
        {
            throw new ArgumentException("A quantized Intent needs IntentQuantCache, the file its converted weights are cached in.", nameof(request));
        }
        // Resolved before anything loads, through the resolver the CLI and the HTTP open check with, so all three refuse alike.
        DuoSpeechSelection? speech = SpeechSelection(request);

        VideoRequest video = new()
        {
            Prompt = "", Width = request.Width, Height = request.Height, Steps = request.Steps, Frames = 17,
            Extra = new Dictionary<string, object> { [DuoRecipePipeline.ConversationKey] = "1" },
        };
        VideoPlan plan = VideoRequestExecutionBinding.RequirePlannedState(
            await engine.VideoPlanning.PlanAsync(request.Model, video, cancel).ConfigureAwait(false));
        plan.ThrowIfInvalid();
        VideoEffectiveSettings settings = plan.EffectiveSettings;
        List<IDisposable> owned = [];
        IDuoRealization? realization = null;
        IDuoUserSpeechTranscriber? transcriber = null;
        // The devices whose slots the device work and the teardown take; the Intent's backends join once they exist.
        List<IBackend> slots = [engine.ComputeBackend];
        try
        {
            LeasedVideoRecipe leased = await Task.Run(() => engine.GetOrConstructVideoRecipeLeased(plan.Model,
                settings.Apply(VideoRequestExecutionBinding.RequireUnchanged(plan, video)), plan, cancel), cancel).ConfigureAwait(false);
            owned.Add(leased.Lease);
            DuoRecipePipeline pipeline = leased.Pipeline as DuoRecipePipeline
                ?? throw new ArgumentException($"'{request.Model.Requested}' is not a Duo release.", nameof(request));
            // Opened before the Intent and the recogniser load: it places nothing, and an off-grid step count, a window past the row limit or a
            // Realization that does not fit the device even without the Intent is refused here.
            using (await DeviceGate.AcquireAllAsync(slots, cancel).ConfigureAwait(false))
            {
                realization = pipeline.OpenConversation(new DuoRealizationOptions
                {
                    Width = settings.Width, Height = settings.Height, Steps = settings.Steps, Shift = settings.FlowShift,
                    WindowFrames = request.WindowFrames, Seed = request.Seed, Portrait = request.Portrait, MaxBodyRows = request.MaxNewTokens,
                });
                new DuoConversationMemoryPlan(realization.MemoryNeed(0), []).RequireFits();
            }
            transcriber = speech is null ? null
                : await (TranscriberFactory ?? ((selection, token) => selection.OpenAsync(engine, token)))(speech, cancel).ConfigureAwait(false);
            long recognizerBytes = 0;
            if (transcriber is not null)
            {
                // Placed now, before the Intent's share is measured, so both plan checks count it; at its first decode it would land after them.
                using (await DeviceGate.AcquireAllAsync(slots, cancel).ConfigureAwait(false))
                {
                    long used = Used(engine.ComputeBackend);
                    transcriber.PlaceWeights();
                    recognizerBytes = Math.Max(0, Used(engine.ComputeBackend) - used);
                    Logs.Info($"[DuoConversation] Recogniser ({speech!.Engine}) placed: {recognizerBytes / 1e9:F2} GB on the Realization's device.");
                    new DuoConversationMemoryPlan(realization.MemoryNeed(0) with { RecognizerBytes = recognizerBytes }, []).RequireFits();
                }
            }

            // The Intent's own backends: its packed route turns off cached weight casts on the backends it is given, which must not change the
            // engine's shared one.
            IBackend primary = (IntentBackendFactory ?? OwnBackend)(engine.ComputeBackend.Device);
            owned.Add(primary);
            slots.Add(primary);
            List<IBackend> extra = [];
            foreach (string device in request.IntentExtraDevices)
            {
                IBackend backend = BackendFactory.Create(device);
                extra.Add(backend);
                owned.Add(backend);
                slots.Add(backend);
            }
            IBackend[] gated = [engine.ComputeBackend, primary, .. extra];
            IBackend[] intentBackends = [primary, .. extra];
            long[] before = [.. intentBackends.Select(Used)];
            Stopwatch watch = Stopwatch.StartNew();
            DuoIntentModel intent;
            DuoIntentStream stream;
            DuoIntentVisual visual;
            using (await DeviceGate.AcquireAllAsync(gated, cancel).ConfigureAwait(false))
            {
                intent = await Task.Run(() => DuoIntentModel.Open(intentDir, adapterDir, primary, new Qwen3VlChatModelOptions
                {
                    ProjectionPrecision = request.IntentQuant, QuantCachePath = request.IntentQuantCache,
                    ExtraStageBackends = extra.Count > 0 ? extra : null, StageLayers = request.IntentStageLayers,
                    PlannedTokens = request.MaxIntentTokens,
                }), cancel).ConfigureAwait(false);
                owned.Insert(0, intent);
                Logs.Info($"[DuoConversation] Intent open in {watch.Elapsed.TotalSeconds:F1} s.");
                // The weights are placed; the prefix forward, the context's KV and the still are not. A plan the weights alone already sink is
                // refused here, before any of them; Open checks again with their share added.
                RequireRoomBeforeForward(realization, intent, request.Description, intentBackends, before, recognizerBytes);
                // The whole context's KV is allocated now, so the Intent's measured share is its share for the conversation: a cache that grew
                // later would double by copy beside the Realization's history.
                (stream, Qwen3VlDuoIntentForward forward) = intent.OpenStream(request.Description,
                    new DuoIntentStreamOptions(request.MaxNewTokens, request.MaxIntentTokens), reserveContext: true);
                owned.Insert(0, forward);
                (visual, Qwen3VlEncodedVision encoded) = EncodeStill(intent, request.UserImage);
                owned.Insert(0, encoded);
            }

            IReadOnlyList<DuoDeviceNeed> intentDevices = Shares(intentBackends, before);
            // The session owns these from here, whether it opens or refuses.
            List<IDisposable> handed = [.. owned];
            (IDuoRealization opened, IDuoUserSpeechTranscriber? hearing) = (realization, transcriber);
            owned.Clear();
            (realization, transcriber) = (null, null);
            return DuoConversationSession.Open(stream, intent.Tokens, visual, opened, hearing, intentDevices, request.Options, handed,
                token => DeviceGate.AcquireAll(gated, token), recognizerBytes);
        }
        catch
        {
            // Releasing the Realization and the Intent frees what they placed, so it runs inside the slots.
            using (DeviceGate.AcquireAll(slots, CancellationToken.None))
            {
                realization?.Dispose();
                transcriber?.Dispose();
                foreach (IDisposable item in owned)
                {
                    item.Dispose();
                }
            }
            throw;
        }
    }

    /// <summary>Refuses a conversation the loaded Intent leaves no room for, before the Intent's first forward: with its weights placed, the
    /// Realization device must hold the history (at the system prefix's row count, which the tokenizer gives without a forward) beside one Intent
    /// forward, and the Realization's own peak. The Intent's KV and still are not placed yet, so this is a necessary condition; <see
    /// cref="DuoConversationSession.Open"/> checks the whole. The caller holds the device slots.</summary>
    /// <exception cref="DuoMemoryPlanException">The plan does not fit.</exception>
    private static void RequireRoomBeforeForward(IDuoRealization realization, DuoIntentModel intent, string description, IBackend[] intentBackends,
        long[] before, long recognizerBytes)
    {
        int rows = DuoIntentPrefix.Build(intent.Tokens, intent.Manifest.ChunkToken, description).SelectedRows.Length;
        DuoConversationMemoryPlan plan = DuoConversationMemoryPlan.Measure(realization, rows, Shares(intentBackends, before), recognizerBytes);
        Logs.Info($"[DuoConversation] Memory plan with the Intent's weights loaded: {plan.Describe()}.");
        plan.RequireFits();
    }

    /// <summary>The Intent's share on each of <paramref name="backends"/>: what each holds beyond its use in <paramref name="before"/>.</summary>
    private static IReadOnlyList<DuoDeviceNeed> Shares(IBackend[] backends, long[] before) => [.. backends.Select((b, i) => Share(b, before[i]))];

    /// <summary>Bytes in use on <paramref name="backend"/>'s device, or 0 when it reports no figure.</summary>
    private static long Used(IBackend backend)
    {
        DeviceMemoryUsage memory = backend.GetDeviceMemoryUsage();
        return memory.TotalBytes <= 0 ? 0 : memory.TotalBytes - memory.FreeBytes;
    }

    /// <summary>The Intent's share of <paramref name="backend"/>'s device: what its load, prefix forward and still encode added to the use measured
    /// before them, so the recogniser, other models and other processes are not counted as the Intent.</summary>
    private static DuoDeviceNeed Share(IBackend backend, long usedBefore)
    {
        DeviceMemoryUsage memory = backend.GetDeviceMemoryUsage();
        long added = memory.TotalBytes <= 0 ? 0 : Math.Max(0, memory.TotalBytes - memory.FreeBytes - usedBefore);
        return new DuoDeviceNeed(backend.Capabilities.Name, memory.TotalBytes <= 0 ? -1 : memory.FreeBytes, added, 0, 0) { Kind = backend.Device };
    }

    /// <summary>A backend of the Intent's own on <paramref name="device"/>, the engine's device.</summary>
    private static IBackend OwnBackend(DeviceKind device) => device.Type switch
    {
        DeviceType.Cpu => new Core.Backends.Cpu.CpuBackend(),
        DeviceType.Cuda => BackendFactory.Create($"cuda:{device.Ordinal}"),
        DeviceType.Vulkan => BackendFactory.Create($"vulkan:{device.Ordinal}"),
        _ => throw new NotSupportedException($"The Duo Intent cannot open a backend of its own on {device}."),
    };

    /// <summary>The user's still as a 17-frame Intent chunk, encoded once.</summary>
    private static (DuoIntentVisual, Qwen3VlEncodedVision) EncodeStill(DuoIntentModel intent, ImageData? image)
    {
        int width = image?.Width ?? StillWidth, height = image?.Height ?? StillHeight;
        using Tensor frame = new(new TensorShape(3, height, width), DType.F32);
        Span<float> pixels = frame.AsSpan<float>();
        int plane = width * height;
        for (int i = 0; i < plane; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                pixels[(c * plane) + i] = image is null ? 0.5f : image.Rgb[(i * 3) + c] / 255f;
            }
        }
        return intent.EncodeChunk([.. Enumerable.Repeat(frame, DuoIntentText.FramesPerChunk)]);
    }
}
