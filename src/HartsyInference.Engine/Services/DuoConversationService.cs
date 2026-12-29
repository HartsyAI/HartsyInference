using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Services;

/// <summary>Opens Duo conversations on an engine: plans the release's Realization through the video planner and leases its pipeline, opens the Intent
/// (quantized and split as asked) and its protocol stream, encodes the user's still clip once, opens the recogniser, checks the memory plan and
/// returns the session. The phases run one after the other on the engine's device (and the Intent's extra devices); the device slots are held
/// around the Intent's load, its prefix forward and the still encode, and the session holds them for each of its own device steps. The Intent
/// runs on backends of its own on those devices, since its packed route changes settings on the backends it is given. The recogniser's weights are
/// placed on their devices (the engine's unless the request's speech device names others) right after it opens, so the memory plan counts them
/// where they sit. The plan is checked once the recogniser is placed, as soon as the Intent's weights are loaded (before its prefix forward, its
/// context and the still encode), and again with all of it placed.</summary>
public sealed class DuoConversationService(InferenceEngine engine) : IDuoConversationService
{
    /// <summary>Makes the backend the Intent runs on for the engine's device; null makes a fresh one of the device's kind. The seam the tests put a
    /// memory-tracking device behind. The service owns what it returns.</summary>
    internal Func<DeviceKind, IBackend>? IntentBackendFactory { get; init; }

    /// <summary>Reads the host memory the process can still take (<see cref="HostMemoryInfo.AnonymousRoomBytes"/>: Linux only, so no check
    /// runs elsewhere); null reads the machine's. The seam the tests put a figure behind.</summary>
    internal Func<long?>? HostAvailableBytes { get; init; }

    /// <summary>Opens the resolved recogniser on its placement; null opens it on the engine (<see cref="DuoSpeechSelection"/>). The seam the tests
    /// put a scripted recogniser behind to see which selection the service opens. The session owns what it returns.</summary>
    internal Func<DuoSpeechSelection, DuoSpeechPlacement, CancellationToken, Task<IDuoUserSpeechTranscriber>>? TranscriberFactory { get; init; }

    /// <summary>Makes the backend for a speech device other than the engine's, from its selector (<c>cuda:1</c>, <c>cpu</c>); null checks the
    /// device against the machine, then builds it. The seam the tests put a second memory-tracking device behind. The service owns what it returns.</summary>
    internal Func<string, IBackend>? SpeechBackendFactory { get; init; }

    /// <summary>The request's recogniser, resolved, or null for typed turns only.</summary>
    /// <exception cref="ArgumentException">An engine or a device without a model, an unknown engine, a reference that is not one, or a device that is
    /// not one.</exception>
    /// <exception cref="FileNotFoundException">The recogniser's files are not on disk; nothing is downloaded.</exception>
    internal static DuoSpeechSelection? SpeechSelection(DuoConversationRequest request)
    {
        if (request.SpeechModel is null)
        {
            if (!string.IsNullOrWhiteSpace(request.SpeechEngine))
            {
                throw new ArgumentException("A speech engine needs a speech model: the files it opens from.", nameof(request));
            }
            return request.SpeechDevice is null ? null
                : throw new ArgumentException("A speech device needs a speech model: the recogniser it places.", nameof(request));
        }
        return DuoSpeechSelection.Resolve(request.SpeechEngine, request.SpeechModel, request.SpeechDevice);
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
        // Snapshot caller-owned lists before any await. The Realization's recipe sees neither the
        // speech pair nor the Intent split, so validate their combined placement before opening either.
        string[] intentDevicesToOpen = [.. request.IntentExtraDevices];
        using InferenceEngine.RecipeOperation opening = engine.BeginRecipeOperation();
        if (engine.MemoryPolicy is { } memory)
        {
            PrimaryModelAdmission.Validate(engine, Modality.Video, request: null);
            (intentDevicesToOpen, speech) = ResolveDevices(engine.ComputeBackend.Device, memory, intentDevicesToOpen, speech);
        }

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
            // Built first, so a device the machine lacks is refused before anything loads.
            DuoSpeechPlacement? placement = speech is null ? null : PlaceSpeech(speech, owned, slots);
            ValidateOpenedDevices(slots);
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
            // The Realization is built, so a load-time merge's host copies are already held and the figure below excludes them: refused here,
            // minutes before the Intent's load would take the process past its memory cgroup's limit.
            if (DuoConversationHostPlan.Refusal(request.IntentQuant, (HostAvailableBytes ?? HostMemoryInfo.AnonymousRoomBytes)()) is { } hostRefusal)
            {
                throw new DuoMemoryPlanException(hostRefusal);
            }
            transcriber = speech is null ? null
                : await (TranscriberFactory ?? ((selection, place, token) => selection.OpenAsync(engine, place, token)))(speech, placement!, cancel)
                    .ConfigureAwait(false);
            IReadOnlyList<DuoRecognizerShare> recognizer = [];
            if (transcriber is not null)
            {
                // Placed now, before the Intent's share is measured, so every plan check counts it on its device; at its first decode it would
                // land after them.
                using (await DeviceGate.AcquireAllAsync(slots, cancel).ConfigureAwait(false))
                {
                    recognizer = PlaceRecognizer(transcriber, placement!, speech!.Engine, engine.ComputeBackend.Device);
                    DuoDeviceNeed need = realization.MemoryNeed(0);
                    new DuoConversationMemoryPlan(need with { RecognizerBytes = DuoConversationMemoryPlan.RecognizerOn(recognizer, need) }, [])
                        .RequireFits();
                }
            }

            // The Intent's own backends: its packed route turns off cached weight casts on the backends it is given, which must not change the
            // engine's shared one.
            IBackend primary = (IntentBackendFactory ?? OwnBackend)(engine.ComputeBackend.Device);
            owned.Add(primary);
            slots.Add(primary);
            List<IBackend> extra = [];
            foreach (string device in intentDevicesToOpen)
            {
                IBackend backend = BackendFactory.Create(device);
                extra.Add(backend);
                owned.Add(backend);
                slots.Add(backend);
            }
            ValidateOpenedDevices(slots);
            // Every device the conversation touches, the recogniser's included: the session releases its parts inside these slots.
            IBackend[] gated = [.. slots];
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
                RequireRoomBeforeForward(realization, intent, request.Description, intentBackends, before, recognizer);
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
                token => DeviceGate.AcquireAll(gated, token), recognizer);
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

    /// <summary>Resolve the speech ordinals and the Intent's additional devices once, then validate the union.
    /// An aligner and an Intent stage can violate single-GPU policy even if each would be legal alone.</summary>
    internal static (string[] Intent, DuoSpeechSelection? Speech) ResolveDevices(DeviceKind primary, MemoryPolicy memory,
        IReadOnlyList<string> intentDevices, DuoSpeechSelection? speech)
    {
        string Resolve(string selector)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(selector);
            if (!BackendFactory.IsValidSelector(selector))
                throw new ArgumentException($"Invalid Duo device '{selector}'. Use cpu, cuda:N or vulkan:N.");
            string kind = BackendFactory.Kind(selector);
            bool restricted = memory.Devices is not null || !memory.AllowsMultiGpu || memory.Mode == "gpu";
            if (restricted && (kind == "auto" || kind == "vulkan" && !BackendFactory.HasExplicitOrdinal(selector)))
                throw new ArgumentException($"Duo device '{selector}' selects a GPU automatically. Name an explicit permitted ordinal.");
            string selected = BackendFactory.Resolve(selector);
            if (selected == "cpu" && kind == "auto" && !memory.AllowsCpuFallback)
                throw new ArgumentException("No GPU is available and CPU fallback is disabled.");
            // A bare Vulkan selector ranks devices. Preserve that behavior for unrestricted sessions.
            return selected == "vulkan" && !BackendFactory.HasExplicitOrdinal(selector) ? "vulkan"
                : BackendFactory.IsDeviceKind(selected) ? $"{selected}:{BackendFactory.ParseOrdinal(selector)}" : selected;
        }

        string[] intent = [.. intentDevices.Select(Resolve)];
        List<string> additional = [.. intent];
        if (speech?.RecognizerDevice is { } device)
        {
            string recognizer = Resolve(DuoSpeechSelection.DeviceSelector(device, primary));
            string? aligner = speech.AlignerDevice is { } second ? Resolve(DuoSpeechSelection.DeviceSelector(second, primary)) : null;
            additional.Add(recognizer);
            if (aligner is not null) additional.Add(aligner);
            speech = speech with { RecognizerDevice = recognizer, AlignerDevice = aligner };
        }
        ValidateDevices(primary, memory, additional);
        return (intent, speech);
    }

    private void ValidateOpenedDevices(List<IBackend> slots)
    {
        if (engine.MemoryPolicy is { } policy)
            ValidateDevices(slots[0].Device, policy, [.. slots.Skip(1).Select(static backend => backend.Device.ToString())]);
    }

    private static void ValidateDevices(DeviceKind primary, MemoryPolicy memory, IReadOnlyList<string> additional)
    {
        int gpus = MemoryDevices.ValidatePlacement(memory, primary.ToString(), new PlacementConfig { ShardDevices = additional });
        if (gpus > 0 && memory.ConstrainsVram)
            throw new NotSupportedException("Live Duo cannot verify VRAM limits or reserves for its speech and Intent devices.");
        if (!memory.AllowsStorage)
            throw new NotSupportedException("Live Duo cannot guarantee that all file-backed weights remain in RAM.");
    }

    /// <summary>Refuses a conversation the loaded Intent leaves no room for, before the Intent's first forward: with its weights placed, the
    /// Realization device must hold the history (at the system prefix's row count, which the tokenizer gives without a forward) beside one Intent
    /// forward, and the Realization's own peak. The Intent's KV and still are not placed yet, so this is a necessary condition; <see
    /// cref="DuoConversationSession.Open"/> checks the whole. The caller holds the device slots.</summary>
    /// <exception cref="DuoMemoryPlanException">The plan does not fit.</exception>
    private static void RequireRoomBeforeForward(IDuoRealization realization, DuoIntentModel intent, string description, IBackend[] intentBackends,
        long[] before, IReadOnlyList<DuoRecognizerShare> recognizer)
    {
        int rows = DuoIntentPrefix.Build(intent.Tokens, intent.Manifest.ChunkToken, description).SelectedRows.Length;
        DuoConversationMemoryPlan plan = DuoConversationMemoryPlan.Measure(realization, rows, Shares(intentBackends, before), recognizer);
        Logs.Info($"[DuoConversation] Memory plan with the Intent's weights loaded: {plan.Describe()}.");
        plan.RequireFits();
    }

    /// <summary>The backends <paramref name="speech"/> runs on: the engine's own for its device (and for Whisper, always), else one built for each
    /// other device it names, which <paramref name="owned"/> then holds and <paramref name="slots"/> gates.</summary>
    /// <exception cref="ArgumentException">A device that is not one, or that the machine does not have.</exception>
    private DuoSpeechPlacement PlaceSpeech(DuoSpeechSelection speech, List<IDisposable> owned, List<IBackend> slots)
    {
        IBackend own = engine.ComputeBackend;
        if (speech.RecognizerDevice is not { } recognizerDevice)
        {
            return DuoSpeechPlacement.On(own);
        }
        Dictionary<string, IBackend> built = new(StringComparer.Ordinal);
        IBackend Backend(string device)
        {
            string selector;
            try
            {
                selector = DuoSpeechSelection.DeviceSelector(device, own.Device);
            }
            catch (ArgumentException ex)
            {
                throw new ArgumentException(Unsuffixed(ex), ex);
            }
            if (Names(selector, own.Device))
            {
                return own;
            }
            if (built.TryGetValue(selector, out IBackend? existing))
            {
                return existing;
            }
            IBackend backend;
            try
            {
                backend = (SpeechBackendFactory ?? MachineBackend)(selector);
            }
            catch (ArgumentException ex)
            {
                throw new ArgumentException($"Speech device '{device}': {Unsuffixed(ex)}", ex);
            }
            built[selector] = backend;
            owned.Add(backend);
            slots.Add(backend);
            return backend;
        }
        IBackend recognizerBackend = Backend(recognizerDevice);
        return new DuoSpeechPlacement(recognizerBackend, speech.AlignerDevice is { } aligner ? Backend(aligner) : recognizerBackend);
    }

    /// <summary>Whether <paramref name="selector"/> names <paramref name="device"/>, the engine's own.</summary>
    private static bool Names(string selector, DeviceKind device) => BackendFactory.Kind(selector) switch
    {
        "cpu" => device.IsCpu,
        "cuda" => device.IsCuda && BackendFactory.ParseOrdinal(selector) == device.Ordinal,
        "vulkan" => device.IsVulkan && BackendFactory.HasExplicitOrdinal(selector) && BackendFactory.ParseOrdinal(selector) == device.Ordinal,
        _ => false,
    };

    /// <summary>The exception's own text, without the parameter suffix <see cref="ArgumentException"/> appends to it.</summary>
    private static string Unsuffixed(ArgumentException ex) =>
        ex.ParamName is { } name ? ex.Message.Replace($" (Parameter '{name}')", "", StringComparison.Ordinal) : ex.Message;

    /// <summary>A backend for <paramref name="selector"/>, checked against the machine first so a missing device is a clear refusal. A device the
    /// check cannot bound (a Vulkan ordinal indexes the loader's raw list) and that then fails to open is refused the same way.</summary>
    private static IBackend MachineBackend(string selector)
    {
        BackendFactory.Validate(selector);
        try
        {
            return BackendFactory.Create(selector);
        }
        catch (Exception ex) when (ex is not ArgumentException and not OperationCanceledException and not OutOfMemoryException)
        {
            Logs.Error($"[DuoConversation] The speech device '{selector}' did not open: {ex}");
            throw new ArgumentException($"it did not open ({ex.GetType().Name}: {ex.Message}).", ex);
        }
    }

    /// <summary>Places <paramref name="transcriber"/>'s weights and returns what each of <paramref name="placement"/>'s devices took. The caller
    /// holds their slots.</summary>
    /// <exception cref="DuoMemoryPlanException">A device cannot hold its share (on a device holding only the recogniser, no plan check would
    /// otherwise catch it).</exception>
    private static IReadOnlyList<DuoRecognizerShare> PlaceRecognizer(IDuoUserSpeechTranscriber transcriber, DuoSpeechPlacement placement,
        string speechEngine, DeviceKind realizationDevice)
    {
        IReadOnlyList<IBackend> devices = placement.Devices;
        long[] before = [.. devices.Select(Used)];
        try
        {
            transcriber.PlaceWeights();
        }
        catch (OutOfVramException ex)
        {
            throw new DuoMemoryPlanException($"The speech recogniser ({speechEngine}) does not fit "
                + $"{string.Join(" and ", devices.Select(d => $"{d.Capabilities.Name} ({d.Device})"))}: placing its weights ran out of device memory "
                + $"({ex.Message}). Put it, or its aligner, on another device with the speech device, or free that device.");
        }
        List<DuoRecognizerShare> shares = [];
        for (int i = 0; i < devices.Count; i++)
        {
            DuoRecognizerShare share = new(devices[i].Device, devices[i].Capabilities.Name, Math.Max(0, Used(devices[i]) - before[i]));
            shares.Add(share);
            string where = share.Kind == realizationDevice ? ", the Realization's device" : "";
            Logs.Info($"[DuoConversation] Recogniser ({speechEngine}) placed: {share.Bytes / 1e9:F2} GB on {share.Device} ({share.Kind}{where}).");
        }
        return shares;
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
