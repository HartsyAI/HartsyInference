using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.LLM.DeepSeekV41;
using HartsyInference.LLM.Ernie5;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Maxwell;
using HartsyInference.LLM.Looped;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Kimi;
using HartsyInference.LLM.Kimi.Vision;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Backends.Experts;

namespace HartsyInference.Engine.Services;

/// <summary>Text-generation service: owns per-device model slots, GGUF/SSM loading, chat-template application, sampling, the multimodal VLM path, and token streaming — all against the native <see cref="TextRequest"/> contract. Lifted from SwarmUI's HartsyLocalLLMProvider with the host-app coupling stripped.</summary>
public sealed partial class TextService : ITextService, IDisposable
{
    /// <summary>OpenAI-CLIP normalization for the mllama image processor (splice encoders expose their own).</summary>
    private static readonly float[] MllamaMean = [0.48145466f, 0.4578275f, 0.40821073f];
    private static readonly float[] MllamaStd = [0.26862954f, 0.26130258f, 0.27577711f];

    /// <summary>Minimum free-RAM-to-file-size ratio required before loading a GGUF — load dequantizes tensors the GPU path can't consume onto host buffers atop the mmap, so peak host usage exceeds the file size (~1.5-2x observed); 2.5x is a safety margin so a big model fails cleanly instead of OOM-killing the process.</summary>
    private const double RamHeadroomMultiplier = 2.5;

    /// <summary>Free-RAM-to-file-size ratio for the part of a GGUF a quantized-capable backend keeps compressed: those weights are read through
    /// the mmap, so only the file's own pages plus runtime overhead are needed. Quantized tensors outside the backend's supported set are
    /// dequantized to F32 and are added on top (<see cref="DequantizedHostBytes"/>).</summary>
    internal const double QuantizedResidentHeadroomMultiplier = 1.15;

    /// <summary>How long <see cref="Unload"/> waits for an in-flight generation before giving up on a slot. Long enough to cover a full completion, bounded so a host's "free memory" call can never hang forever.</summary>
    private const int UnloadWaitSeconds = 120;

    /// <summary>Sequences a pool-less scheduled model (the V4.1 host) decodes at once. Its states own their memory and there are no pages to bound them, so the
    /// bound is this count.</summary>
    private const int PoolLessMaxActive = 4;

    private static long _requestCounter;

    /// <summary>The deployments this service has loaded or tried to load, in first-deployed order. Guarded by <see cref="_deploymentsGate"/>.</summary>
    private readonly List<DeploymentRecord> _deployedList = [];
    private readonly object _deploymentsGate = new();

    /// <summary>One deployment's state. The state moves only along <see cref="DeploymentStateMachine"/>'s transitions, under <see cref="_deploymentsGate"/>.</summary>
    private sealed class DeploymentRecord(string deploymentId, ModelSpec spec, string deviceKey)
    {
        public string DeploymentId { get; } = deploymentId;
        public ModelSpec Spec { get; set; } = spec;
        public string DeviceKey { get; set; } = deviceKey;
        public DeploymentState State { get; set; } = DeploymentState.Unloaded;
        public string? Problem { get; set; }

        /// <summary>Counts the loads started under this id. A load completes the record only while it is still the latest (see <see cref="CompleteLoaded"/>).</summary>
        public int Attempt { get; set; }

        /// <summary>The load a deploy asked for while the record still serves the model it had. The record keeps describing that model until the load frees it (see
        /// <see cref="RetireDeploymentsOn"/>), so a load that fails before then leaves the device, and the record, as they were. Null when no such load is pending.</summary>
        public PendingLoad? Pending { get; set; }

        /// <summary>True while this record's own load runs under the device lock, so the free that load performs moves the record on to Loading. The flag is per record, not
        /// per attempt: two loads of one id on different devices can overlap, so a free that finds it clear retires the record like any other free, and the load that completes
        /// it then takes it from Unloaded to Ready (see <see cref="CompleteLoaded"/>).</summary>
        public bool Committing { get; set; }
    }

    /// <summary>A load that a deploy asked for and has not yet started, against a record that served another model; see <see cref="DeploymentRecord.Pending"/>.</summary>
    private sealed record PendingLoad(ModelSpec Spec, string DeviceKey);

    private readonly InferenceEngine _engine;
    private readonly ConcurrentDictionary<string, TextDeviceSlot> _slots = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal TextService(InferenceEngine engine) => _engine = engine;

    /// <summary>How long an unload waits for a slot's scheduled requests before it gives up and leaves the model resident. Tests shorten it.</summary>
    internal TimeSpan UnloadLeaseWait { get; set; } = TimeSpan.FromSeconds(UnloadWaitSeconds);

    /// <inheritdoc/>
    public async Task<DeploymentStatus> DeployAsync(DeploymentRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.DeploymentId);
        TextRequest loadRequest = ResolveAuto(request.Model.LocalPath,
            new TextRequest { Messages = [], IsLoadOnly = true, Device = request.Device, Memory = request.Memory }, preview: false);
        string deviceKey = NormalizeDeviceKey(loadRequest.Device);
        DeploymentRecord record = BeginDeployment(request.DeploymentId, request.Model, deviceKey, out int attempt);
        TextDeviceSlot slot = _slots.GetOrAdd(deviceKey, static _ => new TextDeviceSlot());
        bool holdsDevice = false;
        string? failure = null;
        try
        {
            // Inside the try, so a deploy cancelled while it waits for the device is recorded as Failed rather than left Loading.
            await slot.Lock.WaitAsync(cancel).ConfigureAwait(false);
            holdsDevice = true;
            // A later deploy of this id began while this one waited for the device: that one owns the record, so this one loads nothing; the status it returns is the record as the later deploy left it.
            bool latest;
            lock (_deploymentsGate)
            {
                latest = record.Attempt == attempt;
                if (latest) BeginLoading(record);
            }
            if (latest)
            {
                await WaitForFailedSchedulerAsync(slot, cancel).ConfigureAwait(false);
                // A load that replaces the device's model waits for scheduled requests on it first, as a request does (see PrepareSlot).
                // The wait blocks, so it runs on the pool rather than on this async method's thread; the timeout is the one tests can shorten.
                if (slot.HasLeases && ReplacesLoadedModel(slot, request.Model.LocalPath)
                    && !await Task.Run(() => slot.WaitForLeases(UnloadLeaseWait, cancel), cancel).ConfigureAwait(false))
                {
                    throw new HartsyInferenceException($"Scheduled requests on '{slot.LoadedPath}' did not finish within {UnloadLeaseWait.TotalSeconds:0}s; retry the deployment.");
                }
                // The free of the model this load replaces happens inside LoadInto. Committing lets that free move this record on to Loading for this load.
                lock (_deploymentsGate) record.Committing = true;
                try
                {
                    await Task.Run(() =>
                    {
                        using IDisposable gate = DeviceGate.AcquireAllOrdinals(LoadGateOrdinalsFor(slot, deviceKey, request.Model.LocalPath, loadRequest.Memory), cancel);
                        LoadInto(slot, deviceKey, request.Model, loadRequest, cancel);
                        slot.RecordRetention(loadRequest);
                    }, cancel).ConfigureAwait(false);
                }
                finally
                {
                    lock (_deploymentsGate) record.Committing = false;
                }
                lock (_deploymentsGate)
                {
                    // One deployment holds a device, so the others on it end now that this model is in place. A load that replaced their model already
                    // recorded them in UnloadSlot; this covers one that kept it. This record is not one of them: it is the one completed here.
                    RetireDeploymentsOn(slot, except: record);
                    CompleteLoaded(record, attempt);
                }
            }
        }
        catch (OperationCanceledException)
        {
            failure = "the deployment was cancelled before its model loaded";
            lock (_deploymentsGate) FailLoad(record, attempt, failure);
            throw;
        }
        catch (Exception ex)
        {
            Logs.Error($"[TextService] Deployment '{request.DeploymentId}' did not load: {ex.Message}", ex);
            failure = ex.Message;
            lock (_deploymentsGate) FailLoad(record, attempt, failure);
        }
        finally
        {
            if (holdsDevice)
                slot.Lock.Release();
        }
        lock (_deploymentsGate)
        {
            // A failed load reports its own failure, even when the record still describes the model it kept serving.
            if (failure is not null && record.Attempt == attempt)
                return new DeploymentStatus(request.DeploymentId, request.Model.Requested, deviceKey, DeploymentState.Failed, failure);
            return Snapshot(record);
        }
    }

    /// <inheritdoc/>
    /// <remarks>Read worker health under the registry lock without waiting for the device or its slot.</remarks>
    public IReadOnlyList<DeploymentStatus> Deployments
    {
        get
        {
            lock (_deploymentsGate) return [.. _deployedList.Select(Snapshot)];
        }
    }

    /// <inheritdoc/>
    /// <remarks>Read without the slot lock. A plan is set at load and cleared at unload, so a read during either sees the earlier state or none; the admin view accepts that.</remarks>
    public IReadOnlyList<LoadedModelResidency> LoadedResidency =>
        [.. _slots.Where(entry => entry.Value.ResidencyPlan is not null && entry.Value.LoadedPath is not null)
            .Select(entry => new LoadedModelResidency(entry.Key, entry.Value.LoadedPath!, entry.Value.ResidencyPlan!))];

    /// <inheritdoc/>
    /// <remarks>Read without the slot lock, like <see cref="LoadedResidency"/>. A MOSS-VL model has no planner decision (it loads on the
    /// one device its key names), so it is listed with a placement made for the purpose: <see cref="TextPlacementMode.Gpu"/>,
    /// feasible, zero byte accounts and a reason saying so. A host can then show "loaded, and where" the same way for every model,
    /// and the slot's real planning state is left alone.</remarks>
    public IReadOnlyList<LoadedModelPlacement> LoadedPlacements => PlacementsOf(_slots);

    /// <summary>The placements <see cref="LoadedPlacements"/> reports for <paramref name="slots"/>.</summary>
    internal static IReadOnlyList<LoadedModelPlacement> PlacementsOf(IEnumerable<KeyValuePair<string, TextDeviceSlot>> slots) =>
        [.. slots.Where(entry => entry.Value.LoadedPath is not null && (entry.Value.PlannedPlacement is not null || entry.Value.MossVl is not null || entry.Value.DeepseekOcr is not null))
            .Select(entry => new LoadedModelPlacement(entry.Key, entry.Value.LoadedPath!, entry.Value.PlannedPlacement ?? SingleDevicePlacement(entry.Key)))];

    /// <summary>The placement reported for a model that loads on one device without a planner: it follows the slot's device key.</summary>
    private static TextPlacement SingleDevicePlacement(string deviceKey) =>
        new(TextPlacementMode.Gpu, Feasible: true, Devices: [deviceKey], ExpertBudgetBytes: 0, RequiredBytes: 0, AvailableBytes: 0,
            Reason: "MOSS-VL loads on one device.");

    /// <inheritdoc/>
    public DeploymentCapacity? Capacity(string deploymentId)
    {
        lock (_deploymentsGate)
        {
            DeploymentRecord? record = _deployedList.Find(r => r.DeploymentId == deploymentId);
            if (record is null) return null;
            DeploymentState state = ServingState(record, out TextDeviceSlot? slot);
            if (state is not (DeploymentState.Ready or DeploymentState.Draining))
                return new DeploymentCapacity(state, 0, 0, 0, null, null);
            DynamicBatchScheduler? scheduler = slot?.Scheduler;
            PagedKvPool? pool = slot?.SchedulerPool;
            return new DeploymentCapacity(state, scheduler?.ActiveCount ?? 0, scheduler?.QueuedCount ?? 0,
                scheduler?.MaxActive ?? 0, pool?.FreePageCount, pool?.MaxPages);
        }
    }

    /// <summary>Records a deployment's load of <paramref name="spec"/> under <paramref name="deploymentId"/>, and returns the record it completes and, in
    /// <paramref name="attempt"/>, the number of this load under its id. A record that serves a model keeps describing it, and keeps its state, until the load frees that
    /// model (see <see cref="RetireDeploymentsOn"/>): the load is pending until then. Any other record is retired and recorded as Loading, as before.</summary>
    private DeploymentRecord BeginDeployment(string deploymentId, ModelSpec spec, string deviceKey, out int attempt)
    {
        lock (_deploymentsGate)
        {
            DeploymentRecord? record = _deployedList.Find(r => r.DeploymentId == deploymentId);
            if (record is null)
            {
                record = new DeploymentRecord(deploymentId, spec, deviceKey);
                _deployedList.Add(record);
            }
            attempt = ++record.Attempt;
            if (record.State is DeploymentState.Ready or DeploymentState.Degraded)
            {
                // A later load of this id replaces this pending one. Until a load frees the model, the record still describes the model that serves.
                record.Pending = new PendingLoad(spec, deviceKey);
                return record;
            }
            Retire(record);
            record.Pending = null;
            record.Spec = spec;
            record.DeviceKey = deviceKey;
            record.Problem = null;
            Transition(record, DeploymentState.Loading);
            return record;
        }
    }

    /// <summary>Starts a pending load whose record was freed while the load waited for the device: the model it asked for is loading now. Caller holds
    /// <see cref="_deploymentsGate"/>.</summary>
    private static void BeginLoading(DeploymentRecord record)
    {
        if (record.State != DeploymentState.Unloaded || record.Pending is null) return;
        CommitPending(record);
        Transition(record, DeploymentState.Loading);
    }

    /// <summary>Makes a pending load the record's own: the record now describes the model and device that load asked for. Caller holds <see cref="_deploymentsGate"/>.</summary>
    private static void CommitPending(DeploymentRecord record)
    {
        if (record.Pending is not { } pending) return;
        record.Spec = pending.Spec;
        record.DeviceKey = pending.DeviceKey;
        record.Pending = null;
        record.Problem = null;
    }

    /// <summary>Ends load <paramref name="attempt"/> as loaded. Only the latest load under the id completes the record. A load that kept the model already on the device
    /// completes its pending record here; a load that freed a model completed the record already, when it freed the model (see <see cref="RetireDeploymentsOn"/>).
    /// Caller holds <see cref="_deploymentsGate"/>.</summary>
    private static void CompleteLoaded(DeploymentRecord record, int attempt)
    {
        if (record.Attempt != attempt) return;
        CommitPending(record);
        // Unloaded is reachable when a free on the record's old device retired it while this load ran on another device: the model is loaded now, so it moves on to Ready.
        if (record.State == DeploymentState.Unloaded) Transition(record, DeploymentState.Loading);
        if (record.State is DeploymentState.Loading or DeploymentState.Degraded)
            Transition(record, DeploymentState.Ready);
    }

    /// <summary>Ends load <paramref name="attempt"/> as failed. Only the latest load under the id can fail the record. A load that failed before it freed the model its record
    /// serves changes nothing: that model still serves, and the caller's status carries the failure. Caller holds <see cref="_deploymentsGate"/>.</summary>
    private static void FailLoad(DeploymentRecord record, int attempt, string problem)
    {
        if (record.Attempt != attempt) return;
        if (record.State is DeploymentState.Ready or DeploymentState.Degraded)
        {
            record.Pending = null;
            return;
        }
        // Unloaded -> Loading -> Failed: the state machine has no direct Unloaded -> Failed, and a load that failed still has to be recorded as Failed. A record freed while
        // this load waited names the model that failed, as a failed load always has.
        if (record.State == DeploymentState.Unloaded)
        {
            CommitPending(record);
            Transition(record, DeploymentState.Loading);
        }
        record.Pending = null;
        if (record.State == DeploymentState.Loading) Transition(record, DeploymentState.Failed);
        record.Problem = problem;
    }

    /// <summary>Records that <paramref name="slot"/>'s model is gone: each Ready or Degraded deployment on it becomes Unloaded, except <paramref name="except"/>. A load
    /// that frees the model its own record serves moves that record on to Loading, for the load it is making. A Loading one is a deploy in flight, which completes its
    /// own record.</summary>
    private void RetireDeploymentsOn(TextDeviceSlot slot, DeploymentRecord? except = null)
    {
        lock (_deploymentsGate)
        {
            foreach (DeploymentRecord record in _deployedList)
            {
                if (ReferenceEquals(record, except) || record.State is not (DeploymentState.Ready or DeploymentState.Degraded)
                    || !_slots.TryGetValue(record.DeviceKey, out TextDeviceSlot? held) || !ReferenceEquals(held, slot))
                {
                    continue;
                }
                Retire(record);
                if (record.Committing && record.Pending is not null)
                {
                    CommitPending(record);
                    Transition(record, DeploymentState.Loading);
                }
            }
        }
    }

    /// <summary>Moves a deployment along the allowed transitions to <see cref="DeploymentState.Unloaded"/>; a degraded one drains first.</summary>
    private static void Retire(DeploymentRecord record)
    {
        while (record.State != DeploymentState.Unloaded)
            Transition(record, record.State == DeploymentState.Degraded ? DeploymentState.Draining : DeploymentState.Unloaded);
    }

    /// <summary>Moves a deployment to <paramref name="to"/>, refusing a transition the state machine does not allow.</summary>
    private static void Transition(DeploymentRecord record, DeploymentState to)
    {
        if (!DeploymentStateMachine.CanTransition(record.State, to))
            throw new InvalidOperationException($"Deployment '{record.DeploymentId}' cannot go from {record.State} to {to}.");
        record.State = to;
    }

    private DeploymentState ServingState(DeploymentRecord record, out TextDeviceSlot? slot)
    {
        _slots.TryGetValue(record.DeviceKey, out slot);
        if (record.State != DeploymentState.Ready || slot?.Scheduler is not { } scheduler) return record.State;
        if (scheduler.IsClosed) return DeploymentState.Degraded;
        // The registry still owns the model. A timed-out unload resumes admission on this same worker.
        return scheduler.IsDraining ? DeploymentState.Draining : DeploymentState.Ready;
    }

    private DeploymentStatus Snapshot(DeploymentRecord record)
    {
        DeploymentState state = ServingState(record, out _);
        string? problem = state == DeploymentState.Degraded ? "The batch scheduler has stopped. Retry or redeploy the model." : record.Problem;
        return new DeploymentStatus(record.DeploymentId, record.Spec.Requested, record.DeviceKey, state, problem);
    }

    /// <inheritdoc/>
    public async Task<TextResult> GenerateAsync(ModelSpec spec, TextRequest request, CancellationToken cancel = default)
    {
        try
        {
            GenOutcome outcome = await RunAsync(spec, request, sink: null, cancel).ConfigureAwait(false);
            return new TextResult
            {
                Text = outcome.Text,
                Stop = outcome.Stop,
                PromptTokens = outcome.PromptTokens,
                CompletionTokens = outcome.CompletionTokens,
                ToolCall = outcome.ToolCall,
                ToolCalls = outcome.ToolCalls,
                PrefillMilliseconds = outcome.PrefillMilliseconds,
                DecodeMilliseconds = outcome.DecodeMilliseconds,
                CachedPromptTokens = outcome.CachedPromptTokens,
                Reasoning = outcome.Reasoning,
                TokenScores = outcome.TokenScores,
                RawText = outcome.RawText,
                Removed = outcome.Removed,
                ToolCallTruncated = outcome.ToolCallTruncated,
            };
        }
        catch (OperationCanceledException)
        {
            Logs.Debug("Text generation cancelled.");
            throw;
        }
        catch (Exception ex)
        {
            Logs.Error($"Text generation failed: {ex.Message}", ex);
            throw;
        }
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<TextChunk> StreamAsync(ModelSpec spec, TextRequest request, CancellationToken cancel = default)
        => TextStreamPump.Run(
            async (sink, token) =>
            {
                GenOutcome outcome = await RunAsync(spec, request, sink, token).ConfigureAwait(false);
                return
                [
                    new TextChunk { Kind = TextChunkKind.Result, Text = outcome.Text, RawText = outcome.RawText, Removed = outcome.Removed },
                    new TextChunk { Kind = TextChunkKind.StopReason, Stop = outcome.Stop },
                    new TextChunk { Kind = TextChunkKind.Usage, Usage = outcome.Usage },
                ];
            },
            cancel);

    /// <inheritdoc/>
    public int CountTokens(ModelSpec spec, string text)
    {
        string content = text ?? "";
        // Never load a model just to count: use a loaded slot's tokenizer if one is free, preferring the slot that
        // holds this spec's model, else fall back to a cheap 4-chars-per-token heuristic.
        int? counted = TryCountWith(spec.LocalPath, content) ?? TryCountWith(null, content);
        return counted ?? Math.Max(1, (content.Length + 3) / 4);
    }

    private int? TryCountWith(string? preferredPath, string text)
    {
        foreach (TextDeviceSlot slot in _slots.Values)
        {
            if (preferredPath is not null && !TextDeviceSlot.SameModelPath(slot.LoadedPath, preferredPath))
                continue;
            if (!slot.Lock.Wait(0))
                continue;
            try
            {
                ILlmTokenizer? tokenizer = slot.Model?.Tokenizer ?? slot.SsmModel?.Tokenizer ?? slot.Looped?.Tokenizer
                    ?? slot.Inkling2?.Tokenizer ?? slot.HostReference?.Tokenizer
                    ?? slot.MossVl?.Model.Tokenizer ?? slot.DeepseekOcr?.Tokenizer;
                if (tokenizer is not null)
                    return tokenizer.EncodeOrdinary(text).Length;
            }
            catch (Exception ex)
            {
                Logs.Debug($"CountTokens tokenizer failed on {slot.LoadedPath}: {ex.Message}");
            }
            finally
            {
                slot.Lock.Release();
            }
        }
        return null;
    }

    private async Task<GenOutcome> RunAsync(ModelSpec spec, TextRequest request, Action<TextChunk>? sink, CancellationToken cancel)
    {
        RequireValidRawTokenIds(request);
        ReplyBudget.RequirePositive(request.MaxTokens);
        ValidateForcedTool(request);
        ValidatePenalties(request);
        // Before the slot lock and the load: a request the image-to-SVG model cannot honour is refused without reading its weights.
        RefuseUnsupportedBeforeLoad(spec, request);
        // The tenant comes from the caller's identity when the request names none, so per-tenant state is keyed the same way for every route.
        request = ResolveAuto(spec.LocalPath, request, preview: false) with { TenantId = TenantContext.Resolve(request.TenantId) };
        long diagnosticId = _engine.StartDiagnostics();
        string deviceKey = NormalizeDeviceKey(request.Device);
        TextDeviceSlot slot = _slots.GetOrAdd(deviceKey, static _ => new TextDeviceSlot());
        await slot.Lock.WaitAsync(cancel).ConfigureAwait(false);
        DynamicBatchScheduler? scheduler;
        try
        {
            await WaitForFailedSchedulerAsync(slot, cancel).ConfigureAwait(false);
            // Pick a route under the slot lock. Finish request setup before taking a scheduler lease.
            scheduler = await Task.Run(() => PrepareSlot(slot, deviceKey, spec, request, diagnosticId, cancel), cancel).ConfigureAwait(false);
            // The loaded model decides what an unset thinking switch means; the text and image routes both render the request filled in here.
            request = TextSamplingDefaults.WithDefaultThinking(request, TextSamplingDefaults.ArchitectureOf(slot));
            if (scheduler is null)
            {
                GenOutcome outcome;
                try
                {
                    outcome = await Task.Run(() => RunPipeline(slot, deviceKey, spec, request, sink, diagnosticId, cancel), cancel)
                        .ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (request.AlwaysFreeMemory == true && !slot.HasLeases
                    && TextDeviceSlot.SameModelPath(slot.LoadedPath, spec.LocalPath))
                {
                    // Cancellation can skip the worker or its device gate. A completed pipeline unload already cleared LoadedPath.
                    bool freed;
                    using (DeviceGate.AcquireAllOrdinals(GateOrdinalsFor(slot, deviceKey)))
                        freed = ReleaseSlotModel(slot);
                    if (freed) CollectReleased(reclaim: true);
                    throw;
                }
                slot.RecordRetention(request);
                return LogStats(outcome);
            }
            slot.EnterLease();
        }
        finally
        {
            slot.Lock.Release();
        }
        // The scheduled route runs without the slot lock, so concurrent requests join the same batch.
        try
        {
            GenOutcome outcome = await RunScheduledAsync(scheduler, slot, request, sink, diagnosticId, cancel).ConfigureAwait(false);
            slot.RecordRetention(request);
            return LogStats(outcome);
        }
        finally
        {
            slot.ExitLease();
        }
    }

    /// <summary>Logs one line per finished request: its prompt tokens, time to first token and prompt and decode rates (the figures the
    /// usage frame and the non-streamed reply carry), or only the token counts on a route that does not time them.</summary>
    private static GenOutcome LogStats(GenOutcome outcome)
    {
        TextUsage usage = outcome.Usage;
        Logs.Info(usage.PrefillMilliseconds > 0
            ? string.Create(CultureInfo.InvariantCulture, $"[TextService] Request: prompt_tokens {usage.PromptTokens} (cached {usage.CachedPromptTokens}), "
                + $"ttft_ms {usage.PrefillMilliseconds:F0} (on the model), prompt_tok_s {usage.PromptTokensPerSecond:F1}, completion_tokens {usage.CompletionTokens}, "
                + $"decode_tok_s {usage.DecodeTokensPerSecond:F1}{(outcome.ReuseNote is { } note ? $", reuse: {note}" : "")}{TruncatedNote(usage)}.")
            : $"[TextService] Request: prompt_tokens {usage.PromptTokens}, completion_tokens {usage.CompletionTokens} "
                + "(this route does not time its prefill)"
                + $"{(outcome.ReuseNote is { } untimed ? $", reuse: {untimed}" : "")}{TruncatedNote(usage)}.");
        return outcome;
    }

    /// <summary>The request line's note for a reply that ended inside a tool call (<see cref="TextUsage.ToolCallTruncated"/>); empty
    /// otherwise.</summary>
    internal static string TruncatedNote(TextUsage usage) => usage.ToolCallTruncated ? ", tool_call_truncated" : "";

    /// <summary>Loads the request's model onto <paramref name="slot"/>. Returns the scheduler when the request takes the scheduled route; null when it takes the pipeline route. Caller holds <see cref="TextDeviceSlot.Lock"/>.</summary>
    private DynamicBatchScheduler? PrepareSlot(TextDeviceSlot slot, string deviceKey, ModelSpec spec, TextRequest request, long diagnosticId, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (request.InklingReasoningEffort is double level && spec.LocalPath is { Length: > 0 } path)
        {
            if (level is not (>= 0 and <= 0.99)) throw new ArgumentException("Inkling 2 reasoning effort must be in [0, 0.99].");
            if (request.ReasoningEffort is null && (slot.Inkling2 is null || !TextDeviceSlot.SameModelPath(slot.LoadedPath, path)))
                RequireInklingEffortSupport(path);
        }
        // A load that replaces the model waits for the scheduled requests running on it. This wait happens before the device gate is taken,
        // because those requests' rounds need the gate to finish: waiting under it would deadlock.
        if (slot.HasLeases && ReplacesLoadedModel(slot, spec.LocalPath)
            && !slot.WaitForLeases(TimeSpan.FromSeconds(UnloadWaitSeconds), cancel))
        {
            throw new HartsyInferenceException($"Scheduled requests on '{slot.LoadedPath}' did not finish within {UnloadWaitSeconds}s; retry the request.");
        }
        // Gate BY ORDINAL, before the load: the weight upload must not run concurrently with a same-device
        // sibling's generation either, and resolving the ordinal from the key means a layer-split load doesn't
        // have to construct a throwaway backend just to name its device.
        // Device gate INSIDE slot.Lock (gate is always innermost): an LLM slot and an image generation on the
        // same GPU are two backends on one device, state-isolated but not yet audited for concurrent execution.
        using IDisposable gate = DeviceGate.AcquireAllOrdinals(LoadGateOrdinalsFor(slot, deviceKey, spec.LocalPath, request.Memory), cancel);
        LoadInto(slot, deviceKey, spec, request, cancel);
        _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.ModelReady, backend: slot.Backend);
        // Refused before the route is chosen: the scheduler builds text-only input and would drop a video silently.
        if (slot.MossVl is null) RequireNoVideo(request);
        if (slot.Scheduler is null || !ScheduledRouteAllowed(request, LastImage(request) is not null)) return null;
        // Explicit prefetch choices use the pipeline. Restore the default before the next
        // scheduler cohort, never while any of its sequences can be running.
        if (!slot.HasLeases) ApplyExpertPrefetch(slot, request.Memory);
        return slot.Scheduler;
    }

    /// <summary>The pipeline route: generates on the slot's pipeline under the device gate. Caller holds <see cref="TextDeviceSlot.Lock"/>. Scheduled requests still running on the slot drain first, because the pipeline must not share the model with them.</summary>
    private GenOutcome RunPipeline(TextDeviceSlot slot, string deviceKey, ModelSpec spec, TextRequest request, Action<TextChunk>? sink, long diagnosticId, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (!slot.WaitForLeases(TimeSpan.FromSeconds(UnloadWaitSeconds), cancel))
        {
            throw new HartsyInferenceException($"Scheduled requests on '{slot.LoadedPath}' did not finish within {UnloadWaitSeconds}s; retry the request.");
        }
        GenOutcome outcome = default;
        // The per-request free releases the model under the device gate, inside the lambda; its collection runs after the lambda has returned,
        // since a frame that touched the model can still hold it (see UnloadSlot).
        bool freed = false;
        Action generate = () =>
        {
            // The round gate (when the server sets one) is taken before the device gate, the order scheduled rounds take them in, so the two cannot deadlock.
            using IDisposable gate = DeviceGate.AcquireAllOrdinals(GateOrdinalsFor(slot, deviceKey), cancel);
            bool started = false;
            try
            {
                // PipelineGate may have waited even when the device gate has no GPU ordinals.
                cancel.ThrowIfCancellationRequested();
                ImageData? image = LastImage(request);
                // A text-only request after a quiet period gives back the room an image tower reserved, before it generates, so the cache
                // refills into it. It runs under the device gate because the release trims the device's pool, which other backends share.
                if (slot.HostReference is Ling33FlashTextModel && (image is not null || request.Tools is { Count: > 0 }))
                    throw new NotSupportedException("Ling-3.3-flash accepts text only, without images or tool schemas.");
                if (image is null) slot.Qwen4Tower?.ReleaseIfIdle();
                // Without its tower the text route would drop the image silently, so the request is refused by name.
                if (image is not null && slot.SsmModel?.Architecture == Qwen4GgufArchitecture && slot.Qwen4Tower is null)
                    throw new NotSupportedException(Qwen4NoVisionMessage);
                if (image is not null && slot.HostReference is Qwen4TextModel)
                    throw new NotSupportedException(Qwen4HostReferenceNoVisionMessage);
                bool inklingImages = slot.Inkling2 is not null && request.Messages.Any(m => m.Images is { Count: > 0 });
                if ((request.ForcedTokenIds is not null || request.ReturnTokenScores) && (image is not null || inklingImages || slot.SsmPipeline is not null))
                    throw new HartsyInferenceException("Teacher forcing and token scores are served for text-only transformer models.");
                if (slot.MossVl is null) RequireNoVideo(request);
                using MemoryReservation? running = ReserveTextRun(slot, spec, request, cancel);
                using IDisposable? glmPrefetch = slot.HostReference is GlmLoopTextModel ? GlmLoopPrefetchScope(request.Memory) : null;
                ApplyExpertPrefetch(slot, request.Memory);
                started = true;
                outcome = slot.DeepseekOcr is not null ? RunDeepseekOcr(slot, request, sink, cancel)
                    : slot.MossVl is not null ? RunMossVl(slot, request, sink, cancel)
                    : inklingImages ? RunInklingVision(slot, request, sink, diagnosticId, cancel)
                    : image is not null && slot.HostReference is KimiK31TextModel kimi ? RunKimiVision(kimi, request, sink, cancel)
                    : image is not null && slot.HostReference is Hy4FlashTextModel hy4 ? RunHy4Vision(hy4, request, sink, cancel)
                    : image is not null && slot.HostReference is Mistral5TextModel mistral
                    ? RunMistral5Image(slot, mistral, request, image, sink, diagnosticId, cancel)
                    : image is not null && (slot.SpliceVision is not null || slot.MllamaVision is not null || slot.Qwen4Tower is not null)
                    ? RunVision(slot, request, image, sink, cancel)
                    : RunText(slot, request, sink, diagnosticId, cancel);
                if (Logs.MinLevel <= LogLevel.Debug && slot.PlannedPlacement?.MappedRunHostBytes is long window
                    && slot.ExpertOffloads is [var routed])
                    Logs.Debug($"[TextService] The host forecast includes {MemoryReservation.Size(window)} for mapped reads and scratch. "
                        + $"The CPU reads experts missing from the GPU through the OS file cache. Since load, {DescribeOffload(routed)}");
            }
            finally
            {
                // ReleaseSlotModel throws while scheduled requests hold leases. None can here: this method drained them above, and none start while
                // the caller holds the slot lock.
                if (request.AlwaysFreeMemory == true)
                    freed = ReleaseSlotModel(slot);
                else if (started && OperatingSystem.IsWindows() && slot.PlannedPlacement is { Qwen4MappedRun: not null } mapped
                    && slot.SsmModel?.Model is Qwen4SsmModel qwen4)
                    TrimIdleQwen4Pages(mapped, request.Memory, qwen4.Trunk.EnumerateExpertWeights(), slot.ExpertOffloads,
                        HostMemoryInfo.LoadRoomBytes, cancel);
                else if (started && slot.PlannedPlacement is { Hybrid: not null } admitted && slot.SsmModel?.Model is Qwen35Model hybrid)
                {
                    // Keep the cold plan intact. A warm request can change precision or stop before
                    // reaching the planned capacity. Publish actual storage under the slot lock.
                    string type = hybrid.KvStorageDType.ToString();
                    if (admitted.CurrentKvCacheType != type || admitted.CurrentKvCapacityTokens != hybrid.ContextCapacity)
                        slot.PlannedPlacement = admitted with { CurrentKvCacheType = type, CurrentKvCapacityTokens = hybrid.ContextCapacity };
                }
            }
        };
        // With continuous batching on, the API does not queue text requests itself, so a pipeline request takes the engine's pipeline gate here: the same
        // server-wide queue that image work and the scheduled rounds use.
        // Blocking is safe: RunAsync runs this method on a thread-pool worker (Task.Run) with no synchronization context for the gate's continuation to need.
        try
        {
            if (EngineKnobs.ContinuousBatching.Value && _engine.PipelineGate is { } pipelineGate)
                pipelineGate(generate).GetAwaiter().GetResult();
            else
                generate();
        }
        finally
        {
            // Aggressive, as an explicit unload: the next request reloads the whole model anyway.
            if (freed) CollectReleased(reclaim: true);
        }
        _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.RequestCompleted, outcome.CompletionTokens);
        return outcome;
    }

    /// <summary>The caller holds the slot lock with no outstanding scheduler leases. A split can own several caches.</summary>
    internal static void ApplyExpertPrefetch(TextDeviceSlot slot, MemoryPolicy? policy)
    {
        foreach (MoeExpertOffload offload in slot.ExpertOffloads)
            ExpertOffloadSetup.ApplyPrefetch(offload, policy);
    }

    /// <summary>Only the fixed-cache pipeline admits individual requests against their resolved limits and reserves.
    /// It drains outstanding scheduler leases before allocating. Keep an idle scheduler for later unconstrained requests.</summary>
    internal static bool ScheduledRouteAllowed(TextRequest request, bool hasImage) =>
        request.PrefixCacheKey is not { Length: > 0 } && request.AlwaysFreeMemory != true && !hasImage
        && request.ForcedTokenIds is null && request.PrefixCacheCapacityHint is null && !request.ReturnTokenScores
        && !RequiresRequestAdmission(request.Memory);

    /// <summary>The paged scheduler draws from an independent shared budget. A device preference alone does not constrain its pages.</summary>
    private static bool RequiresRequestAdmission(MemoryPolicy? memory) =>
        memory is not null && (memory.VramLimitBytes.HasValue || memory.RamLimitBytes.HasValue
            || memory.VramReserveBytes.HasValue || memory.RamReserveBytes.HasValue || memory.PinnedRamLimitBytes.HasValue
            || memory.ExpertCacheVramBytes.HasValue || memory.ExpertCacheRamBytes.HasValue || memory.Prefetch is not null);

    // Engine-wide limits apply to every request. Avoid constructing a pool nobody can use.
    private bool SchedulerEnabled => EngineKnobs.ContinuousBatching.Value && !RequiresRequestAdmission(_engine.MemoryPolicy);

    /// <summary>The continuous-batching scheduler for a model just loaded on <paramref name="slot"/>, or null when the knob is off or the model cannot batch its decode (the pipeline serves it then). Rounds take the device gate on <paramref name="gateOrdinals"/>; a host-backed model passes none, and its rounds run ungated.</summary>
    private DynamicBatchScheduler? CreateScheduler(TextDeviceSlot slot, IGenerationModel model, ILlmTokenizer tokenizer,
        IChatTemplate template, PagedKvPool? pool, IReadOnlyList<int> gateOrdinals)
    {
        if (!SchedulerEnabled || !model.Capabilities.SupportsBatchDecode) return null;
        int[] ordinals = [.. gateOrdinals.Where(o => o >= 0)];
        // A device round takes the engine's round gate (the server's shared queue, when one is set) and then the device gate: the order the pipeline
        // uses too, so the two cannot deadlock. A host-backed round takes neither.
        Func<Action, Task>? gate = ordinals.Length == 0 ? null : work => RoundGate(() =>
        {
            using IDisposable held = DeviceGate.AcquireAllOrdinals(ordinals, CancellationToken.None);
            work();
        });
        slot.SchedulerPool = pool;
        // A pool-less model has nothing else to bound its sequences by; a pooled one is bounded by its pages.
        return new DynamicBatchScheduler(model, tokenizer, pool, template, gate,
            maxActiveSequences: pool is null ? PoolLessMaxActive : int.MaxValue);
    }

    // A queued request can fail before the worker releases its active sequences. Wait before taking the device gate that release needs.
    private async Task WaitForFailedSchedulerAsync(TextDeviceSlot slot, CancellationToken cancel)
    {
        if (slot.Scheduler is not { IsClosed: true, IsStopping: false, IsLoopAlive: true } failed) return;
        await failed.Completion.WaitAsync(UnloadLeaseWait, cancel).ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
        cancel.ThrowIfCancellationRequested();
        if (failed.IsLoopAlive) throw new HartsyInferenceException(slot.SchedulerBusy);
    }

    // The slot and device gates exclude other loads. A failed worker owns its pages until its loop has exited.
    private void RecoverScheduler(TextDeviceSlot slot)
    {
        if (slot.Scheduler is not { IsLoopAlive: false, IsStopping: false } failed) return;
        PagedKvPool? oldPool = slot.SchedulerPool;
        DynamicBatchScheduler replacement = failed.CreateReplacement(out PagedKvPool? pool);
        lock (_deploymentsGate)
        {
            slot.SchedulerPool = pool;
            slot.Scheduler = replacement;
        }
        failed.Dispose();
        oldPool?.Dispose();
        Logs.Warning("[TextService] Replaced a failed batch scheduler and reset its KV storage.");
    }

    /// <summary>Runs one unit of device work through the engine's round gate, or directly when the engine has none.</summary>
    private Task RoundGate(Action work)
    {
        if (_engine.GpuRoundGate is { } gate) return gate(work);
        work();
        return Task.CompletedTask;
    }

    /// <summary>The scheduler for a freshly loaded GGUF transformer, drawing from a KV pool sized by the engine's KV budget. Allocates nothing when the knob is off.</summary>
    private DynamicBatchScheduler? CreateGgufScheduler(TextDeviceSlot slot, string deviceKey, GgufLanguageModel model, IBackend backend)
    {
        // A pressure fallback was admitted with one request's KV rows and activation scratch.
        // Keep using the serialized pipeline instead of starting a second paged pool.
        if (!SchedulerEnabled || slot.PlannedPlacement?.SkipProjectionFusion == true
            || slot.PlannedPlacement?.CpuTransformer?.MappedQ4K == true) return null;
        TransformerConfig cfg = model.Config;
        // A looped stack needs a pool sized for every visit, and its decode is not batched: it runs on the sequential pipeline.
        if (cfg.LoopCount > 1) return null;
        int[] headDimPerLayer = new int[cfg.NumLayers];
        for (int i = 0; i < cfg.NumLayers; i++) headDimPerLayer[i] = cfg.HeadDimFor(i);
        EngineOptions options = _engine.Options;
        int maxPages = PagedKvPool.PageCountForBudget(cfg.NumKvHeads, headDimPerLayer, options.KvPageSize, options.KvPoolBytesBudget);
        PagedKvPool pool = new(cfg.NumLayers, cfg.NumKvHeads, headDimPerLayer, options.KvPageSize, maxPages);
        DynamicBatchScheduler? scheduler = CreateScheduler(slot, new GenericTransformerModel(model.Transformer, backend), model.Tokenizer,
            model.Template, pool, [.. GateOrdinalsFor(slot, deviceKey)]);
        if (scheduler is null) pool.Dispose();
        return scheduler;
    }

    /// <summary>The scheduler for a looped model: its page pool holds one slot per attention layer and loop up to the model's maximum, so a
    /// pooled sequence can run any loop count a request asks for.</summary>
    private DynamicBatchScheduler? CreateLoopedScheduler(TextDeviceSlot slot, string deviceKey, LoopedLanguageModel model, IBackend backend)
    {
        if (!SchedulerEnabled) return null;
        LoopedTransformerConfig cfg = model.Config;
        int slots = LoopedSchedule.MaxSlotCount(cfg);
        int[] headDimPerLayer = new int[slots];
        Array.Fill(headDimPerLayer, cfg.HeadDim);
        EngineOptions options = _engine.Options;
        int maxPages = PagedKvPool.PageCountForBudget(cfg.NumKvHeads, headDimPerLayer, options.KvPageSize, options.KvPoolBytesBudget);
        PagedKvPool pool = new(slots, cfg.NumKvHeads, headDimPerLayer, options.KvPageSize, maxPages);
        DynamicBatchScheduler? scheduler = CreateScheduler(slot, new LoopedTransformerModel(model.Transformer, backend), model.Tokenizer,
            model.Template, pool, [.. GateOrdinalsFor(slot, deviceKey)]);
        if (scheduler is null) pool.Dispose();
        return scheduler;
    }

    /// <summary>The GGUF architecture of the Qwen4 trunk. One device loads through the SSM branch; two or more devices load through <see cref="LoadQwen4Split"/>.</summary>
    private const string Qwen4GgufArchitecture = SsmLanguageModel.Qwen4GgufArchitecture;

    /// <summary>Expert-cache budget when the device leaves no room: the smallest positive budget <see cref="CudaExpertCache"/> accepts,
    /// so the offload still attaches and every routed expert runs on the host rather than lazy-uploading until out of memory.</summary>
    private const long HostOnlyExpertCacheBytes = 1;

    /// <summary>Plans the Qwen4 layer split over <paramref name="devices"/> in pipeline order: each stage's share of the layers follows its
    /// budget — its device budget less lm_head on the last stage — walked over the checkpoint's real per-layer bytes, so uneven layers (the
    /// linear-attention blocks are smaller than the full-attention ones) land where the bytes say. Refuses a plan whose stage would not fit its
    /// budget, naming the stage and both sizes, so the engine never hands the trunk a split it would then refuse. Pure: the budgets and the
    /// checkpoint's bytes are the inputs.</summary>
    internal static IReadOnlyList<LlmStagePlan> PlanQwen4Split(IReadOnlyList<string> devices, IReadOnlyList<long> budgetBytes,
        IReadOnlyList<long> perLayerBytes, long headBytes)
    {
        ArgumentNullException.ThrowIfNull(devices);
        ArgumentNullException.ThrowIfNull(budgetBytes);
        ArgumentNullException.ThrowIfNull(perLayerBytes);
        if (budgetBytes.Count != devices.Count)
            throw new ArgumentException($"{budgetBytes.Count} budgets for {devices.Count} devices.", nameof(budgetBytes));
        for (int i = 0; i < devices.Count; i++)
        {
            if (budgetBytes[i] <= 0)
                throw new NotSupportedException($"Qwen4 (qwen4exp) has no memory budget on {devices[i]}: the device reports no free memory.");
        }
        int layers = perLayerBytes.Count;
        long[] prefix = new long[layers + 1];
        for (int i = 0; i < layers; i++) prefix[i + 1] = prefix[i] + perLayerBytes[i];
        long totalLayerBytes = prefix[layers];

        // Each interior boundary goes where the cumulative layer bytes come closest to that stage-prefix's share of the
        // total layer capacity. Every stage keeps at least one layer; the last stage takes whatever remains and the fit
        // check below refuses it when lm_head plus those layers exceed its budget.
        long[] capacity = new long[devices.Count];
        long totalCapacity = 0;
        for (int i = 0; i < devices.Count; i++)
        {
            capacity[i] = Math.Max(0, budgetBytes[i] - (i == devices.Count - 1 ? headBytes : 0));
            totalCapacity += capacity[i];
        }
        long[] suffixCapacity = new long[devices.Count + 1];
        for (int i = devices.Count - 1; i >= 0; i--) suffixCapacity[i] = suffixCapacity[i + 1] + capacity[i];
        List<LlmStagePlan> plan = new(devices.Count);
        int start = 0;
        double cumCapacity = 0;
        for (int s = 0; s < devices.Count; s++)
        {
            cumCapacity += capacity[s];
            int end;
            if (s == devices.Count - 1)
            {
                end = layers;
            }
            else
            {
                int minEnd = start + 1, maxEnd = layers - (devices.Count - s - 1);
                double target = totalCapacity > 0
                    ? totalLayerBytes * (cumCapacity / totalCapacity)
                    : totalLayerBytes * (s + 1) / (double)devices.Count;
                int best = minEnd;
                double bestDistance = double.MaxValue;
                for (int e = minEnd; e <= maxEnd; e++)
                {
                    // A boundary that would put more layer bytes on this stage than its budget holds — or leave the
                    // stages after it more than their summed capacity — is not a candidate; when none qualifies the
                    // stage keeps one layer and the fit check refuses it by name.
                    if (prefix[e] - prefix[start] > capacity[s]
                        || totalLayerBytes - prefix[e] > suffixCapacity[s + 1]) continue;
                    double distance = Math.Abs(prefix[e] - target);
                    if (distance < bestDistance)
                    {
                        bestDistance = distance;
                        best = e;
                    }
                }
                end = best;
            }
            plan.Add(new LlmStagePlan(devices[s], start, end));
            start = end;
        }
        for (int s = 0; s < plan.Count; s++)
        {
            LlmStagePlan stage = plan[s];
            bool last = s == plan.Count - 1;
            long need = last ? headBytes : 0;
            for (int l = stage.StartLayer; l < stage.EndLayer; l++) need += perLayerBytes[l];
            long budget = budgetBytes[s];
            if (need > budget)
            {
                throw new NotSupportedException($"Qwen4 layers [{stage.StartLayer},{stage.EndLayer}){(last ? " and lm_head" : "")} need {need >> 20} MB on "
                    + $"{stage.Device}, but its budget is {budget >> 20} MB. Free memory on the devices, or name a split that fits.");
            }
        }
        return plan;
    }

    /// <summary>Which stages of a dense-planned Qwen4 split must offload their routed experts, and each stage's expert-cache
    /// budget: a stage offloads when its expert bytes exceed the room its device budget leaves after its dense share (and lm_head
    /// on the last stage); the budget is that room, clamped at zero. Pure: the plan, budgets and per-layer byte split are the
    /// inputs.</summary>
    internal static (bool[] Offloaded, long[] ExpertBudgets) PlanQwen4ExpertOffload(IReadOnlyList<LlmStagePlan> plan,
        IReadOnlyList<long> deviceBudgets, IReadOnlyList<long> perLayerDense, IReadOnlyList<long> perLayerExpert, long headBytes)
    {
        bool[] offloaded = new bool[plan.Count];
        long[] expertBudgets = new long[plan.Count];
        for (int s = 0; s < plan.Count; s++)
        {
            LlmStagePlan stage = plan[s];
            long denseNeed = s == plan.Count - 1 ? headBytes : 0, expertNeed = 0;
            for (int l = stage.StartLayer; l < stage.EndLayer; l++) { denseNeed += perLayerDense[l]; expertNeed += perLayerExpert[l]; }
            long room = deviceBudgets[s] - denseNeed;
            if (expertNeed > Math.Max(0, room))
            {
                offloaded[s] = true;
                expertBudgets[s] = Math.Max(0, room);
            }
        }
        return (offloaded, expertBudgets);
    }

    /// <summary>Device bytes the plan keeps back from every stage's budget: the checkpoint's own sizes undercount what a load uploads (a packed
    /// matrix the trunk widens, the backend's scratch), so a stage that only just fits would be refused at placement instead of caching.</summary>
    internal const long Qwen4PlanSlackBytes = 512L << 20;

    /// <summary>The device bytes of a qwen4exp checkpoint, split into each layer's dense weights, each layer's routed experts and lm_head. Skips what never
    /// goes to a device (the token embedding, read by row, and the per-layer table). The gated-residual tensors (<c>hc_*</c>, <c>output_hc_*</c>) are
    /// counted at F32, the width the trunk widens them to before they upload; <c>output_hc_*</c> belongs to the last stage with lm_head.</summary>
    internal static (long[] Dense, long[] Expert, long Head) Qwen4ByteSplit(IEnumerable<GgufTensorDescriptor> descriptors, int layers,
        GgufMetadata? metadata = null)
    {
        Qwen4TensorLayout layout = Qwen4TensorLayout.FromMetadata(metadata);
        long[] dense = new long[layers], expert = new long[layers];
        long head = 0;
        foreach (GgufTensorDescriptor d in descriptors)
        {
            if (d.Name is "token_embd.weight" or "per_layer_token_embd.weight") continue;
            long bytes = layout.Measure(d).Device;
            if (d.Name == "output.weight" || d.Name.StartsWith("output_hc_", StringComparison.Ordinal))
            {
                head += bytes;
                continue;
            }
            if (!d.Name.StartsWith("blk.", StringComparison.Ordinal)) continue;
            int dot = d.Name.IndexOf('.', 4);
            if (dot > 4 && int.TryParse(d.Name.AsSpan(4, dot - 4), System.Globalization.NumberStyles.None, null, out int layer) && layer < layers)
            {
                // The stacked routed experts (ffn_*_exps) are the spillable part; everything else in the layer is dense.
                if (d.Name.Contains("_exps.", StringComparison.Ordinal)) expert[layer] += bytes;
                else dense[layer] += bytes;
            }
        }
        return (dense, expert, head);
    }

    /// <summary>Device bytes one qwen4exp full-attention layer preallocates for <paramref name="contextTokens"/>
    /// (<see cref="Qwen4Config.AttentionLayerReserveBytes"/>), read from the GGUF header.</summary>
    internal static long Qwen4AttentionReserveBytes(GgufMetadata m, int contextTokens)
    {
        string arch = Qwen4GgufArchitecture;
        int ratio = Qwen4Config.GgufIndexerCompressRatio(m);
        int hidden = m.GetInteger($"{arch}.embedding_length"), budget = m.GetInteger($"{arch}.attention.indexer.top_k");
        return Qwen4Config.AttentionLayerReserveBytes(contextTokens, m.GetInteger($"{arch}.attention.head_count_kv"),
            m.GetInteger($"{arch}.attention.key_length"), hidden, budget, ratio, m.GetInteger($"{arch}.attention.indexer.key_length"));
    }

    /// <summary>Device bytes one qwen4exp Gated DeltaNet layer holds for the conversation marks a follow-up turn goes back to
    /// (including active state and prefill rollback, <see cref="Qwen4Config.DeltaNetStateBytes"/>), read from the GGUF header.</summary>
    internal static long Qwen4StateMarkBytes(GgufMetadata m) =>
        TextPlacementDemandReader.Qwen4StateMarkBytes(key => m.GetInteger($"{Qwen4GgufArchitecture}.{key}"));

    /// <summary>Each trunk layer's device cache bytes: <paramref name="kvBytesPerLayer"/> for a full-attention layer (it has an <c>attn_k</c>
    /// projection), <paramref name="linearBytesPerLayer"/> for a Gated DeltaNet layer (its conversation marks).</summary>
    internal static long[] Qwen4KvSplit(IEnumerable<GgufTensorDescriptor> descriptors, int layers, long kvBytesPerLayer, long linearBytesPerLayer = 0)
    {
        long[] kv = new long[layers];
        Array.Fill(kv, linearBytesPerLayer);
        foreach (GgufTensorDescriptor d in descriptors)
        {
            if (!TextPlacementDemandReader.IsQwen4AttentionKey(d.Name)) continue;
            int dot = d.Name.IndexOf('.', 4);
            if (int.TryParse(d.Name.AsSpan(4, dot - 4), System.Globalization.NumberStyles.None, null, out int layer) && layer < layers)
                kv[layer] = kvBytesPerLayer;
        }
        return kv;
    }

    /// <summary>Decides every stage's routed experts from that stage's own budget: the layer ranges, which stages cache their experts
    /// (<see cref="PlanQwen4ExpertOffload"/>), and each such stage's cache budget. A split whose every stage fits all its weights keeps all experts resident;
    /// otherwise the dense weights decide the ranges and each stage keeps its experts resident when they fit the room after its dense share, else caches them.
    /// Pure: budgets and the checkpoint's byte split are the inputs. Refuses, naming the stage, when even a stage's dense weights do not fit.</summary>
    internal static (IReadOnlyList<LlmStagePlan> Plan, bool[] Offloaded, long[] ExpertBudgets) PlanQwen4Residency(IReadOnlyList<string> devices,
        IReadOnlyList<long> budgetBytes, IReadOnlyList<long> perLayerDense, IReadOnlyList<long> perLayerExpert, long headBytes)
    {
        long[] usable = [.. budgetBytes.Select(static b => b <= 0 ? 0 : Math.Max(1, b - Qwen4PlanSlackBytes))];
        long[] perLayerTotal = [.. perLayerDense.Select((d, i) => d + perLayerExpert[i])];
        try
        {
            return (PlanQwen4Split(devices, usable, perLayerTotal, headBytes), new bool[devices.Count], new long[devices.Count]);
        }
        catch (NotSupportedException)
        {
            // The dense weights alone decide the ranges then; each stage's expert bytes are what its leftover room cannot hold.
            IReadOnlyList<LlmStagePlan> plan = PlanQwen4Split(devices, usable, perLayerDense, headBytes);
            (bool[] offloaded, long[] expertBudgets) = PlanQwen4ExpertOffload(plan, usable, perLayerDense, perLayerExpert, headBytes);
            return (plan, offloaded, expertBudgets);
        }
    }

    /// <summary>The split plan of the qwen4exp checkpoint whose header is <paramref name="header"/> over <paramref name="devices"/>: each layer's
    /// dense, attention-cache and expert bytes from the header, lm_head on the last stage, then <see cref="PlanQwen4Residency"/>. Reads nothing
    /// but the header, so a sidecar mmproj beside the model changes nothing here (the image tower loads on the first image).</summary>
    internal static (IReadOnlyList<LlmStagePlan> Plan, bool[] Offloaded, long[] ExpertBudgets, long[] PerLayerDense, long[] PerLayerExpert,
        long HeadBytes) PlanQwen4SplitFor(GgufLoader header, int layers, IReadOnlyList<string> devices, IReadOnlyList<long> budgets, int contextTokens,
        long? attentionBytes = null)
    {
        (long[] perLayerDense, long[] perLayerExpert, long headBytes) = Qwen4ByteSplit(header.Descriptors.Values, layers, header.Metadata);
        long[] perLayerKv = Qwen4KvSplit(header.Descriptors.Values, layers, attentionBytes ?? Qwen4AttentionReserveBytes(header.Metadata, contextTokens),
            Qwen4StateMarkBytes(header.Metadata));
        long[] perLayerResident = [.. perLayerDense.Select((d, l) => d + perLayerKv[l])];
        (IReadOnlyList<LlmStagePlan> plan, bool[] offloaded, long[] expertBudgets) =
            PlanQwen4Residency(devices, budgets, perLayerResident, perLayerExpert, headBytes);
        return (plan, offloaded, expertBudgets, perLayerDense, perLayerExpert, headBytes);
    }

    /// <summary>Architectures that load on one device only: MOSS-VL, the state-space models without a layer split and the looped decoders,
    /// neither of which has a layer-split or tensor-parallel path. <c>qwen4exp</c> is an SSM architecture but splits its layers
    /// (<see cref="SsmLanguageModel.SupportsLayerSplit"/>), so it is not single-device-only.</summary>
    internal static bool SingleDeviceOnly(string architecture) =>
        architecture == LLM.Models.MossVl.MossVlConfig.ModelType
        || (SsmLanguageModel.IsSsmArchitecture(architecture) && !SsmLanguageModel.SupportsLayerSplit(architecture))
        || LoopedLanguageModel.IsLoopedArchitecture(architecture)
        || architecture == Inkling2Config.Architecture
        || GgufConfigFactory.RunsLayersInLoops(architecture);

    private static void LoadInkling2(TextDeviceSlot slot, string path, IBackend backend)
    {
        Inkling2LanguageModel model = Inkling2LanguageModel.Load(path, backend);
        slot.Inkling2 = model;
        if (backend.Device.IsCuda) model.Transformer.PreloadProjections();
        slot.Pipeline = new TextGenerationPipeline(model.Transformer, model.Tokenizer, model.Template)
        {
            Admission = (prompt, generated) => (long)prompt + generated > model.Config.MaxContext
                ? $"Inkling 2 accepts at most {model.Config.MaxContext} tokens including the requested output." : null,
        };
        if (Directory.Exists(path)) slot.SpliceVision = model.Vision;
        else LoadVisionInto(slot, path);
        slot.LoadedPath = path;
        Logs.Info($"[TextService] Loaded Inkling 2 Mini on {backend.DeviceKey}, {model.Config.Passes} core passes.");
    }

    /// <summary>Loads a looped (latent-recurrent) GGUF decoder onto <paramref name="backend"/>: every weight resident, the pipeline over the model's own
    /// generation adapter, and a scheduler whose pool is sized for the model's largest loop count.</summary>
    private void LoadLooped(TextDeviceSlot slot, string deviceKey, string path, TextRequest request, IBackend backend, bool dequantize,
        IReadOnlySet<DType>? keepQuantized)
    {
        bool lowVram = !string.IsNullOrEmpty(request.LowVramQuant);
        slot.Looped = LoopedLanguageModel.Load(path, lowVram, dequantizeToF32: dequantize, keepQuantized);
        backend.PreloadWeights(slot.Looped.Transformer.EnumerateWeights());
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.Pipeline = new TextGenerationPipeline(new LoopedTransformerModel(slot.Looped.Transformer, backend, preloadWeights: true),
            slot.Looped.Tokenizer, slot.Looped.Template);
        slot.PlannedPlacement = null;
        slot.PlacementRequested = null;
        slot.Scheduler = CreateLoopedScheduler(slot, deviceKey, slot.Looped, backend);
        slot.LoadedPath = path;
        LoopedTransformerConfig cfg = slot.Looped.Config;
        Logs.Info($"[TextService] Loaded GGUF looped model '{Path.GetFileName(path)}' ({slot.Looped.Architecture}: "
            + $"{cfg.InputLayers}+{cfg.RecurrentLayers}×loops+{cfg.OutputLayers} layers, default {cfg.Loops} of up to {cfg.EffectiveMaxLoops} loops, "
            + $"{cfg.KvCacheMode} KV cache) on {deviceKey}.");
    }

    private GenOutcome RunText(TextDeviceSlot slot, TextRequest request, Action<TextChunk>? sink, long diagnosticId, CancellationToken cancel,
        int[]? encodedPrompt = null)
    {
        using GenerationRequestWiring run = BeginText(slot, request, sink, diagnosticId, cancel, scheduled: false, encodedPrompt);
        // Opt-in (null key = today's behavior, unchanged): checked OUT of the slot's store so a second concurrent
        // request on the same busy key finds nothing and falls back to this same uncached path, and checked back
        // IN from `finally` below whatever the outcome; success, a filter stop, or a genuine exception all leave
        // `reuse` in a state TextGenerationPipeline.Generate already decided is safe to store (see its doc).
        // Scoped by tenant and by the model the device holds, so one tenant's prefix never serves another's (see PrefixCacheScope.TryKey).
        RetainedSequence? reuse = PrefixCacheScope.TryKey(slot, request, out string? scopedKey)
            ? (slot.PrefixCache ??= NewPrefixCacheStore()).Checkout(scopedKey) ?? new RetainedSequence()
            : null;
        // A recurrent model that keeps its own last conversation (Qwen4) reuses it under the request's scope instead of the store.
        string? ssmKey = slot.SsmPipeline is not null && PrefixCacheScope.TrySsmKey(slot, request, out string? scoped) ? scoped : null;
        GenerationResult result;
        try
        {
            result = slot.SsmPipeline is not null ? slot.SsmPipeline.Generate(run.Request, ssmKey, run.OnToken, run.Generation)
                : slot.Pipeline!.Generate(run.Request, reuse, run.OnToken, run.Generation);
        }
        catch (OperationCanceledException) when (run.Halted && !cancel.IsCancellationRequested)
        {
            return run.HaltedOutcome(null);
        }
        finally
        {
            if (reuse is not null)
            {
                slot.PrefixCache!.CheckIn(scopedKey!, reuse);
            }
        }
        return run.Finish(result);
    }

    /// <summary>Submits one request to the shared scheduler. Cancellation and filter stops take effect at the next round.</summary>
    private async Task<GenOutcome> RunScheduledAsync(DynamicBatchScheduler scheduler, TextDeviceSlot slot, TextRequest request,
        Action<TextChunk>? sink, long diagnosticId, CancellationToken cancel)
    {
        using GenerationRequestWiring run = BeginText(slot, request, sink, diagnosticId, cancel, scheduled: true);
        GenOutcome outcome;
        try
        {
            GenerationResult result = await scheduler.SubmitAsync(run.Request, run.OnToken, run.Generation).ConfigureAwait(false);
            outcome = run.Finish(result);
        }
        catch (OperationCanceledException) when (run.Halted && !cancel.IsCancellationRequested)
        {
            outcome = run.HaltedOutcome(null);
        }
        _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.RequestCompleted, outcome.CompletionTokens);
        return outcome;
    }

    /// <summary>The wiring both routes share for one text request: the request the engine sees, the callback that feeds token ids to the parser and out as chunks, and the filter that can stop generation early.</summary>
    private GenerationRequestWiring BeginText(TextDeviceSlot slot, TextRequest request, Action<TextChunk>? sink, long diagnosticId,
        CancellationToken cancel, bool scheduled, int[]? encodedPrompt = null)
    {
        ILlmTokenizer tokenizer = slot.SsmModel is not null ? slot.SsmModel.Tokenizer
            : slot.Looped is not null ? slot.Looped.Tokenizer
            : slot.Inkling2 is not null ? slot.Inkling2.Tokenizer
            : slot.HostReference is not null ? slot.HostReference.Tokenizer
            : slot.TpCheckpoint is not null ? slot.TpCheckpoint.Tokenizer : slot.Model!.Tokenizer;
        IChatTemplate template = slot.SsmModel is not null ? slot.SsmModel.Template
            : slot.Looped is not null ? slot.Looped.Template
            : slot.Inkling2 is not null ? slot.Inkling2.Template
            : slot.HostReference is not null ? slot.HostReference.Template
            : slot.TpCheckpoint is not null ? slot.TpCheckpoint.Template : slot.Model!.Template;
        bool rawCompletion = NeedsRawCompletion(template, tokenizer);
        bool injectToolPrompt = ShouldInjectToolPrompt(request, rawCompletion, template);
        GenerationRequest genRequest = BuildRequest(request, rawCompletion, tokenizer, injectToolPrompt, TextSamplingDefaults.ArchitectureOf(slot));
        if (encodedPrompt is not null)
            genRequest = genRequest with { RawTokenIds = encodedPrompt, SpeculativeDecode = false };
        Logs.Info($"[TextService] Sampling: {DescribeSampling(genRequest.Sampling)}");
        if (request.Loops is { } loops && slot.Looped is null && slot.Inkling2 is null)
            Logs.Debug($"[TextService] Loops={loops} requested, but '{Path.GetFileName(slot.LoadedPath)}' is not a looped model; the field is ignored.");
        long requestId = Interlocked.Increment(ref _requestCounter);
        bool structured = HasStructuredParser(template, tokenizer, genRequest, rawCompletion);
        ITextStreamFilter? filter = _engine.CreateTextStreamFilter(new TextStreamFilterContext
        {
            Request = request,
            RequestId = requestId,
            TemplateName = template.Name,
            ChatTemplateSource = template.Source,
            Architecture = slot.Model?.Architecture ?? slot.SsmModel?.Architecture ?? slot.Looped?.Architecture
                ?? slot.Inkling2?.Architecture ?? slot.TpCheckpoint?.Architecture,
            ModelPath = slot.LoadedPath,
            HasStructuredParser = structured,
            ToolPromptInjected = injectToolPrompt,
            ForcedToolName = request.ForceToolId,
        });
        IReadOnlySet<int>? literalIds = ResolveLiteralIds(filter, tokenizer);
        // A filter stops generation through its own linked source so the stop maps to ToolCall, not Cancelled.
        // A stop string uses the same source: its match ends decoding before the next token.
        IReadOnlyList<string> stopStrings = StopStrings(request);
        CancellationTokenSource? stopSource = filter is null && stopStrings.Count == 0 ? null : CancellationTokenSource.CreateLinkedTokenSource(cancel);
        GenerationRequestWiring run = new() { Request = genRequest, Generation = stopSource?.Token ?? cancel, StopSource = stopSource, ForcedToolName = request.ForceToolId };
        if (diagnosticId != 0 || filter is not null || stopStrings.Count > 0)
        {
            run.Request = genRequest with { OnPrefillCompleted = count =>
            {
                run.PromptTokens = count;
                _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.PrefillCompleted, count);
            } };
        }
        if (filter is not null || stopStrings.Count > 0)
        {
            // The route ends a halted reply as at a stop token, so its outcome keeps the timings, cached tokens and scores (see Finish).
            run.Request = run.Request with { Halted = () => run.Halted };
        }
        if (scheduled && sink is { } emitStatus)
        {
            // A request that waits behind others says where it stands, as a status chunk.
            run.Request = run.Request with { OnQueued = position => emitStatus(new TextChunk { Kind = TextChunkKind.Status, Status = new TextStatus("queued", position) }) };
        }
        IOutputParser? parser = ParserFor(template, tokenizer, run.Request, request, rawCompletion, streamed: sink is not null || filter is not null || stopStrings.Count > 0, literalIds);
        if (parser is not null)
        {
            run.Parser = parser;
            Action<TextChunk> chunkSink = sink ?? (_ => { });
            if (filter is not null)
            {
                run.FilterSink = new TextFilterSink(filter, sink, stopSource!.Cancel);
                chunkSink = run.FilterSink.Handle;
            }
            run.Translator = new ParsedEventTranslator(chunkSink, requestId);
            run.Emit = run.Translator.Handle;
            if (stopStrings.Count > 0)
            {
                run.Stops = new StopSequenceGate(stopStrings, run.Translator.Handle, stopSource!.Cancel);
                run.Emit = run.Stops.Handle;
            }
            run.OnToken = id =>
            {
                if (run.Generation.IsCancellationRequested)
                {
                    // The pipeline stops a cancelled request by throwing here; a scheduled one must not throw (see RunScheduledAsync).
                    if (!scheduled) run.Generation.ThrowIfCancellationRequested();
                    return;
                }
                _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.TokenGenerated, ++run.Count);
                run.Parser!.Push(id, run.Emit!);
            };
        }
        else if (diagnosticId != 0)
        {
            run.OnToken = _ => _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.TokenGenerated, ++run.Count);
        }
        return run;
    }

    /// <summary>The request's non-empty stop strings.</summary>
    internal static IReadOnlyList<string> StopStrings(TextRequest request) => request.StopSequences is { Count: > 0 } stops ? [.. stops.Where(static s => s.Length > 0)] : [];

    /// <summary>Refuses stop strings on a route that does not search for them, by name, instead of generating past them.</summary>
    /// <exception cref="NotSupportedException">The request has stop strings.</exception>
    internal static void RequireNoStopStrings(TextRequest request, string route)
    {
        if (StopStrings(request).Count > 0)
            throw new NotSupportedException($"Stop strings are not supported on {route} yet; remove 'stop'.");
    }

    /// <summary>One text request's wiring, shared by the pipeline and scheduler routes (see <see cref="BeginText"/>). Disposes its filter's linked cancellation source.</summary>
    private sealed class GenerationRequestWiring : IDisposable
    {
        public GenerationRequest Request { get; set; } = null!;
        public CancellationToken Generation { get; init; }
        public CancellationTokenSource? StopSource { get; init; }
        public TextFilterSink? FilterSink { get; set; }
        public StopSequenceGate? Stops { get; set; }
        public ParsedEventTranslator? Translator { get; set; }

        /// <summary>True once the filter or a stop string has ended the reply.</summary>
        public bool Halted => FilterSink is { Stopped: true } || Stops is { Matched: true };
        public IOutputParser? Parser { get; set; }
        public Action<ParsedEvent>? Emit { get; set; }
        public Action<int>? OnToken { get; set; }
        public int PromptTokens { get; set; }
        public int Count { get; set; }

        /// <summary>The tool a request forced (<see cref="TextRequest.ForceToolId"/>); a completed call to any other tool is not reported.</summary>
        public string? ForcedToolName { get; init; }

        /// <summary>The outcome of a completed request: the parser is flushed, then the filter's text and any tool call replace the raw decode when a filter is present.</summary>
        public GenOutcome Finish(GenerationResult result)
        {
            if (Halted) return HaltedOutcome(result);
            if (Parser is not null) Parser.Finish(Emit!);
            Stops?.Flush();
            StopReason stop = result.StoppedOnStopToken || Stops is { Matched: true } ? StopReason.Stop : StopReason.Length;
            // End drains calls the filter still queues, so the call list is read after it.
            FilterSink?.End();
            // Calls from the filter, else from a structured parser (DeepSeek-V4.1): either one ends the turn as a tool call.
            IReadOnlyList<NativeToolCall> calls = FilterSink?.ToolCalls ?? Array.Empty<NativeToolCall>();
            if (calls.Count == 0 && Translator is not null) calls = Translator.Calls;
            if (ForcedToolName is { Length: > 0 } forced) calls = calls.Where(c => c.Name == forced).ToList();
            StopReason resolved = calls.Count > 0 ? StopReason.ToolCall : stop;
            string text = FilterSink is null ? Stops?.Text ?? FinalText(Parser, result.Text) : FilterSink.Text;
            GenOutcome outcome = new GenOutcome(text, resolved, result.PromptTokens, result.TokenIds.Count, calls,
                result.PrefillMilliseconds, result.DecodeMilliseconds, Parser?.Result.Reasoning ?? "", ToLogProbs(result.TokenScores))
                { CachedPromptTokens = result.ReusedPromptTokens, ReuseNote = result.PrefixReuseNote };
            return WithTruncatedToolCall(outcome, Translator, Parser?.Result.ToolCallTruncated == true);
        }

        /// <summary>The outcome of a request the filter or a stop string ended: ToolCall only when a call was completed, a bare stop being a natural end of the turn.
        /// The parser is not flushed, so nothing after the stop is reported. <paramref name="result"/> is the route's own result, whose timings, cached tokens
        /// and scores it keeps; null from a route that ended the reply by cancelling it, which reports none of them.</summary>
        public GenOutcome HaltedOutcome(GenerationResult? result)
        {
            IReadOnlyList<NativeToolCall> calls = FilterSink?.ToolCalls ?? Translator?.Calls ?? Array.Empty<NativeToolCall>();
            if (ForcedToolName is { Length: > 0 } forced) calls = calls.Where(c => c.Name == forced).ToList();
            StopReason stop = calls.Count == 0 ? StopReason.Stop : StopReason.ToolCall;
            return new GenOutcome(FilterSink?.Text ?? Stops?.Text ?? "", stop, result?.PromptTokens ?? PromptTokens, result?.TokenIds.Count ?? Count, calls,
                result?.PrefillMilliseconds ?? 0, result?.DecodeMilliseconds ?? 0, Parser?.Result.Reasoning ?? "", ToLogProbs(result?.TokenScores))
                { CachedPromptTokens = result?.ReusedPromptTokens ?? 0, ReuseNote = result?.PrefixReuseNote };
        }

        public void Dispose() => StopSource?.Dispose();
    }

    /// <summary>Marks <paramref name="outcome"/> when the parser returned an unclosed tool call as text and logs the one warning line for it;
    /// any other outcome is returned unchanged.</summary>
    /// <param name="parserTruncated">The parser's own flag (<c>ParsedAssistant.ToolCallTruncated</c>), which holds even when an event filter
    /// between the parser and <paramref name="translator"/> dropped the truncation event.</param>
    internal static GenOutcome WithTruncatedToolCall(GenOutcome outcome, ParsedEventTranslator? translator, bool parserTruncated = false)
    {
        if (translator is not { ToolCallTruncated: true } && !parserTruncated) return outcome;
        Logs.Warning(TruncatedToolCallWarning(translator?.TruncatedToolName, outcome.CompletionTokens, outcome.Stop));
        return outcome with { ToolCallTruncated = true };
    }

    /// <summary>The warning for a reply that ended inside a tool call; <paramref name="stop"/> is reported in the API's
    /// <c>finish_reason</c> words.</summary>
    internal static string TruncatedToolCallWarning(string? name, int completionTokens, StopReason stop)
    {
        string call = name is null ? "no function name yet" : $"'{name}'";
        string finish = stop switch { StopReason.Length => "length", StopReason.ToolCall => "tool_calls", _ => "stop" };
        return string.Create(CultureInfo.InvariantCulture,
            $"Reply ended inside a tool call ({call}, {completionTokens} tokens generated, finish_reason {finish}): "
            + $"returned as text, not executed.");
    }

    /// <summary>The terminal text of a request without a filter: the parser's content, which is what streamed and holds no reasoning or call markup; the raw decode only when no parser ran.</summary>
    internal static string FinalText(IOutputParser? parser, string decoded) => parser is null ? decoded : parser.Result.Content;

    /// <summary>The parser a request's tokens go through, or null when the raw decode is the answer. A structured parser always runs, streamed or not:
    /// it is what splits reasoning from the answer (a prompt that ends inside a think block starts the reply in reasoning) and what reports tool calls.
    /// A plain template runs the passthrough parser for a stream, or without one when its prompt ends inside a think block.</summary>
    internal static IOutputParser? ParserFor(IChatTemplate template, ILlmTokenizer tokenizer, GenerationRequest genRequest, TextRequest request,
        bool rawCompletion, bool streamed, IReadOnlySet<int>? literalIds)
    {
        bool structured = HasStructuredParser(template, tokenizer, genRequest, rawCompletion);
        int? reasoningClose = structured ? null : OpenReasoningCloseId(template, tokenizer, genRequest, request, rawCompletion);
        if (!streamed && !structured && reasoningClose is null) return null;
        return CreateParser(template, tokenizer, genRequest, request, rawCompletion, literalIds, reasoningClose);
    }

    /// <summary>True when the template's replies have a structured parser: an encoder's own format, Muse Spark's message headers, or the control
    /// tokens a model's <c>tokenizer_config.json</c> names. A raw completion has none.</summary>
    private static bool HasStructuredParser(IChatTemplate template, ILlmTokenizer tokenizer, GenerationRequest genRequest, bool rawCompletion)
    {
        if (rawCompletion) return false;
        if (template is ChatTemplateEncoderAdapter) return true;
        return genRequest.EffectiveMessages() is not null
            && (template is Inkling2ChatTemplate || MuseSparkOutputParser.Handles(template, tokenizer)
                || ControlTokenOutputParser.Handles(template.ResponseMarkers, tokenizer));
    }

    /// <summary>The structured parser when the model's template exposes one, else the passthrough that keeps plain-decode streaming.</summary>
    private static IOutputParser CreateParser(IChatTemplate template, ILlmTokenizer tokenizer, GenerationRequest genRequest,
        TextRequest request, bool rawCompletion, IReadOnlySet<int>? literalSpecialIds, int? reasoningClose)
    {
        if (!rawCompletion && template is Inkling2ChatTemplate && genRequest.EffectiveMessages() is not null)
            return new Inkling2OutputParser(tokenizer, includeReasoning: TextSamplingDefaults.IsThinking(request, Inkling2Config.Architecture));
        if (!rawCompletion && genRequest.EffectiveMessages() is not null && MuseSparkOutputParser.Handles(template, tokenizer))
        {
            bool direct = template is MuseGlimmerChatTemplate && MuseGlimmerChatTemplate.DirectAnswer(genRequest.EnableThinking, genRequest.Tools);
            return new MuseSparkOutputParser(tokenizer, genRequest.Tools, startsInContent: direct);
        }
        if (!rawCompletion && genRequest.EffectiveMessages() is { } controlMessages && template.ResponseMarkers is { } markers && ControlTokenOutputParser.Handles(markers, tokenizer))
        {
            // The prompt the template renders decides whether the reply starts inside a reasoning block.
            bool reasoningOpen = template is JinjaChatTemplate jinjaTemplate
                && jinjaTemplate.ResolveParserState(tokenizer, controlMessages, request.EnableThinking, genRequest.Tools, [markers.ReasoningOpen, markers.ReasoningClose]).ReasoningOpen;
            return new ControlTokenOutputParser(tokenizer, markers, reasoningOpen ? OutputParserState.Reasoning : OutputParserState.Content);
        }
        // The parser's initial state must come from the message list the template renders (system prompt included).
        if (!rawCompletion && template is ChatTemplateEncoderAdapter adapter && genRequest.EffectiveMessages() is { } messages)
        {
            try
            {
                return adapter.CreateParser(tokenizer, messages, request.EnableThinking, genRequest.Tools, request.ReasoningEffort);
            }
            // With tools offered, plain text would drop every call the model makes: the failure stands instead.
            catch (Exception ex) when (ex is not OperationCanceledException && genRequest.Tools is not { Count: > 0 })
            {
                Logs.Warning($"Structured output parser unavailable, streaming plain text: {ex.Message}");
            }
        }
        return new PassthroughOutputParser(tokenizer, literalSpecialIds, reasoningClose);
    }

    // TODO: this renders the template a second time per request for tokenizers with think tokens. Reuse the encode render (follow-up).
    /// <summary>The reasoning close token when the prompt a model's own Jinja template renders ends inside a think block (its
    /// generation prompt prefills <c>&lt;think&gt;</c>), else null. The passthrough parser then reports the text before that token
    /// as reasoning, not as the answer.</summary>
    internal static int? OpenReasoningCloseId(IChatTemplate template, ILlmTokenizer tokenizer, GenerationRequest genRequest, TextRequest request,
        bool rawCompletion)
    {
        if (rawCompletion || genRequest.EffectiveMessages() is not { } messages) return null;
        IReadOnlyList<string> markers;
        ParserInitialState state;
        switch (template)
        {
            case JinjaChatTemplate jinja:
                markers = SpecialLiteralEscaper.ReasoningMarkers;
                state = jinja.ResolveParserState(tokenizer, messages, request.EnableThinking, genRequest.Tools);
                break;
            case Hy4FlashChatTemplate hy4:
                markers = Hy4FlashChatTemplate.ReasoningMarkers;
                state = hy4.ResolveParserState(tokenizer, messages, request.EnableThinking, genRequest.Tools, request.ReasoningEffort);
                break;
            default:
                return null;
        }
        if (tokenizer.AddedTokenId(markers[1]) is not int close) return null;
        return state.ReasoningOpen ? close : null;
    }

    /// <summary>The special-token ids the passthrough parser decodes as text: the control-token literals a filter asked to see, plus the reasoning markers so a thinking model's <c>&lt;think&gt;</c> tags stay in the stream. A literal the tokenizer does not know as a special token is already plain text, so it needs no mapping.</summary>
    private static IReadOnlySet<int>? ResolveLiteralIds(ITextStreamFilter? filter, ILlmTokenizer tokenizer)
    {
        HashSet<int> ids = [];
        if (filter is not null)
        {
            foreach (string literal in filter.MarkerLiterals)
            {
                if (tokenizer.SpecialId(literal) is { } id) ids.Add(id);
            }
        }
        foreach (string marker in SpecialLiteralEscaper.ReasoningMarkers)
        {
            if (tokenizer.AddedTokenId(marker) is { } id) ids.Add(id);
        }
        return ids.Count == 0 ? null : ids;
    }

    private static GenOutcome RunVision(TextDeviceSlot slot, TextRequest request, ImageData image, Action<TextChunk>? sink, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (slot.SsmModel?.Model is not Qwen4SsmModel || slot.Qwen4Tower is null)
            RequireNoStopStrings(request, "this model's image route");
        string question = VisionQuestion(request);
        SamplingOptions sampling = BuildVisionSampling(request);
        int maxTokens = request.MaxTokens;
        VisionGeneration gen;
        bool reasoningOpen = false;   // only the SSM template path can open a reasoning block the answer is split on
        if (slot.MllamaVision is not null)
        {
            using Tensor px = VlmImagePreprocessor.Preprocess(image.Rgb, image.Width, image.Height,
                slot.MllamaVision.ImageSize, MllamaMean, MllamaStd);
            gen = new MllamaGenerator(slot.Model!, slot.MllamaVision, slot.Backend!, slot.Placement).Generate(px, question, maxTokens, sampling);
        }
        else if (slot.SsmModel?.Model is Qwen4SsmModel qwen4 && slot.Qwen4Tower is { } tower)
        {
            // The tower loads and is placed here, on the first image. Single-threaded by construction: this runs inside RunPipeline, under
            // slot.Lock (taken in RunAsync, TextService.cs:457) and the device gate, the same lock every generation on the slot holds.
            IReadOnlyList<ChatMessage> messages = Qwen4VisionMessages(request);
            // The tower runs before the generator, so its time is added to the generator's prefill: the image's encoding is part of it.
            long encodeStarted = System.Diagnostics.Stopwatch.GetTimestamp();
            Qwen4ImageFeatures features = tower.Encode(image.Rgb, image.Width, image.Height);
            double encodeMs = System.Diagnostics.Stopwatch.GetElapsedTime(encodeStarted).TotalMilliseconds;
            // The reply's parser is the text route's, so its deltas stream as the tokens decode, and the result is those deltas joined.
            ParsedEventTranslator translator = new(sink ?? (static _ => { }), requestId: 0);
            IReadOnlyList<string> stopStrings = StopStrings(request);
            StopSequenceGate? gate = stopStrings.Count > 0 ? new StopSequenceGate(stopStrings, translator.Handle) : null;
            gen = new Qwen4VlGenerator(qwen4, slot.SsmModel.Tokenizer, slot.Backend!)
                .Generate(features, messages, request.EnableThinking, request.ReasoningEffort, maxTokens, sampling, out reasoningOpen,
                    ToToolSpecs(request.Tools), gate is null ? translator.Handle : gate.Handle, gate is null ? null : () => gate.Matched, cancel);
            gen = gen with { PrefillMilliseconds = encodeMs + gen.PrefillMilliseconds };
            if (gate is not null)
            {
                gate.Flush();
                gen = gen with { Text = gate.Text };
            }
            // A call the reply made ends the turn as a tool call, as on the text route; a forced tool keeps only its own calls.
            IReadOnlyList<NativeToolCall> calls = request.ForceToolId is { Length: > 0 } forced ? [.. translator.Calls.Where(c => c.Name == forced)] : translator.Calls;
            GenOutcome parsed = VisionOutcome(gen, reasoningOpen, sink);
            return WithTruncatedToolCall(calls.Count == 0 ? parsed : parsed with { ToolCalls = calls, Stop = StopReason.ToolCall }, translator);
        }
        else if (slot.SsmModel is not null)
        {
            // Qwen3.5-VL rides the SSM Qwen35Model backbone (slot.SsmModel), which MultimodalGenerator (typed to
            // GenericTransformer) can't drive — use the dedicated SSM VLM generator. Its tower is Qwen3-VL, and it takes the
            // aspect-preserving resize (the grid is read from the resized pixels), not the square squash below.
            Qwen3VlEncoder vision = slot.SpliceVision as Qwen3VlEncoder ?? throw new InvalidOperationException("The SSM backbone's vision tower must be Qwen3-VL; LoadVisionInto refuses any other projector.");
            using Tensor px = vision.PreprocessImage(image.Rgb, image.Width, image.Height);
            // The turn tail comes from the loaded model's own template, so its switch decides the think prefix (no constant here).
            string turnTail = VisionTail(slot.SsmModel.Template, slot.SsmModel.Tokenizer, request);
            reasoningOpen = Qwen35VlGenerator.ReasoningOpen(turnTail);
            gen = new Qwen35VlGenerator((Qwen35Model)slot.SsmModel.Model, slot.SsmModel.Tokenizer, vision, slot.Backend!)
                .Generate(px, question, maxTokens, sampling, turnTail);
        }
        else
        {
            IVlmImageEncoder vision = slot.SpliceVision!;
            // LLaVA-NeXT's unpad merge step needs the ORIGINAL image aspect ratio, which the shared fixed-square
            // VlmImagePreprocessor would destroy — it gets the raw native-resolution tensor instead and does its
            // own resize/pad/tile internally (see LlavaNextEncoder.Encode).
            using Tensor px = vision switch
            {
                MuseGlimmerVisionEncoder muse => muse.PreprocessImage(image.Rgb, image.Width, image.Height),
                LlavaNextEncoder => LlavaNextImagePreprocessor.RawToNativeTensor(image.Rgb, image.Width, image.Height),
                _ => VlmImagePreprocessor.Preprocess(image.Rgb, image.Width, image.Height, vision.ImageSize, vision.ImageMean, vision.ImageStd),
            };
            gen = new MultimodalGenerator(slot.Model!, vision, slot.Backend!, slot.Placement)
                .Generate(px, question, maxTokens, sampling, cancel, noThinking: request.EnableThinking == false);
            if (vision is MuseGlimmerVisionEncoder)
            {
                if (gen.Reasoning is { Length: > 0 } reasoning)
                    sink?.Invoke(new TextChunk { Kind = TextChunkKind.Reasoning, Text = reasoning });
                if (gen.Text.Length > 0) sink?.Invoke(new TextChunk { Kind = TextChunkKind.Chunk, Text = gen.Text });
            }
        }
        return VisionOutcome(gen, reasoningOpen, sink);
    }

    /// <summary>The turn's outcome for a finished vision generation: the reply split into reasoning and content (<see cref="SplitVisionReasoning"/>),
    /// the reasoning in <see cref="GenOutcome.Reasoning"/> for a non-streamed caller and as a reasoning chunk, then the content chunk, for a streamed one.
    /// Completion tokens are everything generated, reasoning included. The generator's prefill and decode times carry over, so the usage reports rates.</summary>
    internal static GenOutcome VisionOutcome(VisionGeneration gen, bool reasoningOpen, Action<TextChunk>? sink)
    {
        // A generator that parsed its reply streamed it as it decoded; the split and the chunks below are for the ones that return raw text.
        if (gen.Reasoning is { } parsed)
            return new GenOutcome(gen.Text, VisionStopReason(gen.StoppedOnToken), gen.PromptTokens, gen.Tokens,
                PrefillMilliseconds: gen.PrefillMilliseconds, DecodeMilliseconds: gen.DecodeMilliseconds, Reasoning: parsed);
        (string reasoning, string answer) = SplitVisionReasoning(gen.Text, reasoningOpen, gen.StoppedOnToken);
        if (reasoning.Length > 0) sink?.Invoke(new TextChunk { Kind = TextChunkKind.Reasoning, Text = reasoning });
        sink?.Invoke(new TextChunk { Kind = TextChunkKind.Chunk, Text = answer });
        return new GenOutcome(answer, VisionStopReason(gen.StoppedOnToken), gen.PromptTokens, gen.Tokens,
            PrefillMilliseconds: gen.PrefillMilliseconds, DecodeMilliseconds: gen.DecodeMilliseconds, Reasoning: reasoning);
    }

    /// <summary>Maps a vision generator's stop flag to the turn's stop reason: a stop token is a natural stop, a spent token budget is a length stop.</summary>
    internal static StopReason VisionStopReason(bool stoppedOnToken) => stoppedOnToken ? StopReason.Stop : StopReason.Length;

    /// <summary>Splits a vision answer into reasoning and content, as the text path does, for a prompt that opened a reasoning block
    /// (<paramref name="reasoningOpen"/>). Without one, the whole text is content: a non-reasoning model that spends its budget keeps its answer.
    /// With one, the text before the first closing think marker is reasoning and the rest is content; with no marker, it is content when
    /// decoding stopped on a token, and reasoning when the budget ran out inside the reasoning block.</summary>
    /// <param name="open">The open think literal the reasoning block is written with; <c>&lt;think&gt;</c> unless the template writes its own.</param>
    /// <param name="close">The close think literal.</param>
    internal static (string Reasoning, string Content) SplitVisionReasoning(string raw, bool reasoningOpen, bool stoppedOnToken,
        string open = "<think>", string close = "</think>")
    {
        if (!reasoningOpen) return ("", raw);
        int at = raw.IndexOf(close, StringComparison.Ordinal);
        if (at < 0) return stoppedOnToken ? ("", raw) : (raw.Replace(open, "", StringComparison.Ordinal).Trim(), "");
        string reasoning = raw[..at].Replace(open, "", StringComparison.Ordinal).Trim();
        return (reasoning, raw[(at + close.Length)..].TrimStart());
    }

    /// <summary>Loads a Hugging Face text directory: a host reference model (DeepSeek-V4.1, ERNIE-5.5, Kimi K3.1), a stateful family, or
    /// MiniMax-M3. DeepSeek-V4.1 keeps its weights on the host, so its slot gets a CPU backend whatever device was asked for.</summary>
    private void LoadHfDirectory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path, MemoryPolicy limits,
        long? hy4Budget, TextRequest request, CancellationToken cancel)
    {
        if (checkpoint.ModelType == GlmLoopTextModel.ModelType)
        {
            LoadGlmLoop(slot, checkpoint, path, limits, request, cancel);
            return;
        }
        if (checkpoint.ModelType == Ling33FlashTextModel.ModelType)
        {
            LoadLing33Flash(slot, deviceKey, checkpoint, path, limits, request, cancel);
            return;
        }
        bool deepSeek = checkpoint.ModelType == DeepSeekV41Config.ModelType;
        HfTextDirectoryLoader.RequireSupported(checkpoint, hy4Budget.HasValue);
        if (KeepsLoadedModel(slot, path, hfDirectory: true))
        {
            if (slot.HostReference is Hy4FlashTextModel hy4)
            {
                if (hy4.Streaming != hy4Budget.HasValue)
                    throw new NotSupportedException("Unload Hy4 Flash before changing its streaming mode.");
                if (hy4Budget is long fresh)
                    Hy4FlashHostPlanner.Assess(path, fresh, limits, hy4.StreamingProfile, _engine.HostMemoryProbe, cancel).RequireFit();
            }
            if (deviceKey == "cpu" && slot.HostReference is MaxwellTextModel warmMaxwell)
            {
                using MemoryReservation check = MaxwellCpuMemory.Reserve(_engine.HostMemoryProbe,
                    warmMaxwell.Model.CpuHead.ProjectionBytes, "projection", cancel);
            }
            if (deepSeek && slot.ResidencyPlan is null && (limits.RamLimitBytes.HasValue || limits.RamReserveBytes.HasValue || !limits.AllowsStorage))
                throw new NotSupportedException("The loaded DeepSeek-V4.1 host plan is unknown. Unload it before imposing RAM or storage limits.");
            if (deepSeek && slot.ResidencyPlan is { } warm)
            {
                DeepSeekV41HostPlanner.ApplyStoragePolicy(warm, limits);
                if (warm.WorkingSetBytes + warm.HeadroomBytes + (limits.AllowsStorage ? 0 : warm.MappedBytes) > limits.RamLimitBytes
                    || limits.RamReserveBytes > warm.HeadroomBytes)
                    throw new HartsyInferenceException("The loaded DeepSeek-V4.1 host plan exceeds the new RAM limits. Unload it before replanning.");
            }
            return;
        }
        // Validate a replacement before unloading. The actual claim below rechecks the live reading.
        ResidencyPlan? deepSeekPlan = deepSeek ? EnsureRamHeadroomForDeepSeekV41(checkpoint.Root, limits) : null;
        StreamedTextMemory.Admission? hy4Admission = hy4Budget is long budget
            ? Hy4FlashHostPlanner.Assess(checkpoint.Root, budget, limits, null, _engine.HostMemoryProbe, cancel) : null;
        using MemoryReservation? hy4Claim = hy4Admission?.Acquire(_engine.HostMemoryProbe, cancel);
        // Before the unload, so a refused placement leaves the slot's model in place; only a load that will happen reads the config.
        if (HfTextDirectoryLoader.IsKimiK31(checkpoint))
        {
            KimiK31Refusals.RequireRunnablePlacement(deviceKey, ResolveShardDevices(deviceKey), _engine.Placement.TensorParallelDegree,
                _engine.Placement.ShardRatios, HfTextDirectoryLoader.ReadKimiK31Config(checkpoint));
        }
        bool ernie = string.Equals(checkpoint.ModelType, Ernie5Config.ModelType, StringComparison.Ordinal);
        if (ernie)
            RequireRunnableErnie5Placement(ResolveShardDevices(deviceKey), _engine.Placement.TensorParallelDegree);
        bool maxwell = string.Equals(checkpoint.ModelType, MaxwellConfig.ModelType, StringComparison.Ordinal);
        if (maxwell && deviceKey == "cpu")
        {
            MaxwellCpuMemory minimum = MaxwellCpuMemory.Read(checkpoint);
            // Check before replacement. The projection itself takes a fresh lease after prefill.
            using MemoryReservation check = MaxwellCpuMemory.Reserve(_engine.HostMemoryProbe, minimum.ProjectionBytes, "projection", cancel);
        }
        if (HfTextDirectoryLoader.IsGlm5Next(checkpoint))
            RequireRunnableGlm5NextPlacement(ResolveShardDevices(deviceKey), _engine.Placement.TensorParallelDegree);
        // Planned from the checkpoint's bytes and each device's free memory, and refused by name when it does not fit. An empty slot is planned before anything changes; a slot that holds a model is
        // unloaded first, because the free figures would otherwise count the memory of the model being replaced and refuse a load that fits once it is gone (so a refusal there leaves the slot empty).
        // A looped stack has no split placement: refuse before the slot's current model is unloaded.
        if (HfTextDirectoryLoader.IsNanbeige(checkpoint)) RequireSingleDeviceNanbeige(deviceKey);
        bool ergoCheckpoint = HfTextDirectoryLoader.IsErgo(checkpoint);
        bool slotOccupied = slot.LoadedPath is not null;
        ErgoLoadPlan? ergoPlan = ergoCheckpoint && !slotOccupied ? PlanErgo(deviceKey, checkpoint) : null;
        UnloadSlot(slot, reclaim: true);
        if (checkpoint.ModelType == Inkling2Config.Architecture)
        {
            IBackend inklingBackend = SingleDeviceBackend(slot, deviceKey);
            MemoryDevices.ValidateBackend(inklingBackend, limits);
            ApplySingleDeviceCasts(slot, inklingBackend, request, null);
            LoadInkling2(slot, path, inklingBackend);
            return;
        }
        if (ergoCheckpoint && ergoPlan is null) ergoPlan = PlanErgo(deviceKey, checkpoint);
        if (ergoPlan is not null)
        {
            LoadErgoDirectory(slot, ergoPlan, checkpoint, path);
            return;
        }
        if (HfTextDirectoryLoader.IsNanbeige(checkpoint))
        {
            LoadNanbeigeDirectory(slot, deviceKey, checkpoint, path);
            return;
        }
        if (HfTextDirectoryLoader.IsStatefulFamily(checkpoint))
        {
            LoadStatefulDirectory(slot, deviceKey, checkpoint, path);
            return;
        }
        if (string.Equals(checkpoint.ModelType, MiniMaxM3HfConfigReader.ModelType, StringComparison.Ordinal))
        {
            LoadMiniMaxM3Directory(slot, deviceKey, checkpoint, path);
            return;
        }
        if (HfTextDirectoryLoader.IsKimiK31(checkpoint))
        {
            LoadKimiK31Directory(slot, deviceKey, checkpoint, path);
            return;
        }
        if (ernie)
        {
            LoadErnie5Directory(slot, deviceKey, checkpoint, path);
            return;
        }
        if (HfTextDirectoryLoader.IsHy4Flash(checkpoint))
        {
            ResidencyPlan? hy4Plan = hy4Admission?.Plan;
            LoadHostReferenceInto(slot, checkpoint, path, ReplaceWithHostBackend(slot, deviceKey, "Hy4 Flash"), gateOrdinals: [], plan: hy4Plan,
                hy4WorkingSet: hy4Plan?.WorkingSetBytes);
            string mode = hy4Plan is null ? "resident" : "layer streaming, text only";
            Logs.Info($"[TextService] Loaded Hy4 Flash '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' on CPU ({mode}).");
            return;
        }
        if (HfTextDirectoryLoader.IsQwen4(checkpoint))
        {
            // A host reference on the CPU, as Hy4 Flash runs. An oversize or tiktoken-less checkpoint is refused before the unload (RequireSupported).
            LoadHostReferenceInto(slot, checkpoint, path, ReplaceWithHostBackend(slot, deviceKey, "Qwen4"), gateOrdinals: [], plan: null);
            Logs.Info($"[TextService] Loaded Qwen4 '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' on the CPU host reference.");
            return;
        }
        if (maxwell)
        {
            LoadMaxwellDirectory(slot, deviceKey, checkpoint, path);
            return;
        }
        if (HfTextDirectoryLoader.IsGlm5Next(checkpoint))
        {
            LoadGlm5NextDirectory(slot, deviceKey, checkpoint, path);
            return;
        }
        const string modelName = "DeepSeek-V4.1";
        ResidencyPlan? plan = deepSeekPlan;
        using MemoryReservation? claim = plan is null ? null : MemoryReservation.Acquire(
            [new MemoryClaim("host", checked(plan.WorkingSetBytes + plan.HeadroomBytes + (limits.AllowsStorage ? 0 : plan.MappedBytes)),
                HostMemoryInfo.LoadRoomBytes())], cancel);
        if (plan is not null)
            ResidencyPlanner.RequireAdmitted(plan);
        // Host-backed and CPU-only: its rounds run ungated.
        LoadHostReferenceInto(slot, checkpoint, path, ReplaceWithHostBackend(slot, deviceKey, modelName), gateOrdinals: [], plan);
        if (plan?.Verdict == MemoryFitVerdict.Streamed)
            Logs.Info($"[TextService] {modelName} '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' is streamed: {plan.Reason}");
        Logs.Info($"[TextService] Loaded {modelName} '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' on the host reference model (CPU).");
    }

    /// <summary>Loads a host reference directory onto <paramref name="backend"/> and makes it the slot's model: pipeline, scheduler (gated on
    /// <paramref name="gateOrdinals"/>, no KV pool since the sequence states own their storage) and load fields. The slot owns the backend from
    /// here; a failed load disposes it.</summary>
    private void LoadHostReferenceInto(TextDeviceSlot slot, HfCheckpointInfo checkpoint, string path, IBackend backend, IReadOnlyList<int> gateOrdinals,
        ResidencyPlan? plan, Ernie5LoadOptions? ernie5 = null, long? hy4WorkingSet = null)
    {
        try
        {
            slot.HostReference = HfTextDirectoryLoader.LoadHostReference(checkpoint, backend, ernie5, hy4WorkingSet);
        }
        catch
        {
            backend.Dispose();
            throw;
        }
        BindHostReference(slot, path, backend, gateOrdinals, plan);
    }

    private void BindHostReference(TextDeviceSlot slot, string path, IBackend backend, IReadOnlyList<int> gateOrdinals, ResidencyPlan? plan)
    {
        slot.Backend = backend;
        slot.Pipeline = new TextGenerationPipeline(slot.HostReference!.Generation, slot.HostReference.Tokenizer, slot.HostReference.Template)
        {
            Admission = slot.HostReference switch
            {
                GlmLoopTextModel => GlmLoopHostPlanner.Refusal,
                Ling33FlashTextModel => Ling33FlashHostPlanner.Context.Refusal,
                Hy4FlashTextModel { Streaming: true } => Hy4FlashHostPlanner.Context.Refusal,
                _ => null,
            },
        };
        slot.Scheduler = CreateScheduler(slot, slot.HostReference.Generation, slot.HostReference.Tokenizer, slot.HostReference.Template, pool: null,
            gateOrdinals: gateOrdinals);
        slot.CacheWeightCastsApplied = null;
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.LoadedPath = path;
        slot.ResidencyPlan = plan;
    }

    /// <summary>Disposes the slot's stage and primary backends and clears its placement, before a load builds its own backend.</summary>
    private static void DisposeSlotBackends(TextDeviceSlot slot)
    {
        if (slot.ExtraStageBackends is not null)
        {
            foreach (IBackend stage in slot.ExtraStageBackends)
            {
                try { stage.Dispose(); }
                catch (Exception ex) { Logs.Debug($"[TextService] Disposing stale stage backend failed: {ex.Message}"); }
            }
            slot.ExtraStageBackends = null;
        }
        if (slot.Backend is not null)
        {
            try { slot.Backend.Dispose(); }
            catch (Exception ex) { Logs.Debug($"[TextService] Disposing stale backend failed: {ex.Message}"); }
            slot.Backend = null;
        }
        slot.Placement = null;
    }

    /// <summary>Drops the slot's backends and placement and returns a fresh CPU backend, for a model whose weights live on the host whatever device was asked for.</summary>
    private IBackend ReplaceWithHostBackend(TextDeviceSlot slot, string deviceKey, string modelName)
    {
        DisposeSlotBackends(slot);
        if (!string.Equals(BackendFactory.Kind(deviceKey), "cpu", StringComparison.OrdinalIgnoreCase))
            Logs.Warning($"[TextService] {modelName} runs on the host only; '{deviceKey}' is ignored and the model loads on the CPU.");
        return CreateBackendFor("cpu");
    }

    /// <summary>Refuses an ERNIE-5.5 placement the model cannot run: tensor parallelism (it has none; several devices split its layers instead),
    /// a layer split that names a device that is not a GPU (the split exists to hold every weight in device memory), or one that mixes GPU kinds
    /// (the stages hand off through host memory, which should work, but no mixed split has been run).</summary>
    /// <param name="shardDevices">The devices the request splits the layers over; empty when it names one device.</param>
    /// <param name="tensorParallelDegree">The engine's tensor-parallel degree.</param>
    /// <exception cref="NotSupportedException">The engine's tensor-parallel degree is above 1, or a split names a non-GPU device or mixes GPU kinds.</exception>
    internal static void RequireRunnableErnie5Placement(IReadOnlyList<string> shardDevices, int tensorParallelDegree)
    {
        if (tensorParallelDegree > 1)
            throw new NotSupportedException($"ERNIE-5.5 has no tensor-parallel path; the engine's tensor-parallel degree is {tensorParallelDegree}. "
                + "Name several devices without tensor parallelism to split its layers over them.");
        if (shardDevices.Count >= 2)
            foreach (string device in shardDevices)
                if (!BackendFactory.IsDeviceKind(BackendFactory.Kind(device)))
                    throw new NotSupportedException($"An ERNIE-5.5 layer split holds every weight in device memory, so each stage must be a GPU; "
                        + $"'{device}' is not ({string.Join(" + ", shardDevices)}).");
        if (shardDevices.Count >= 2 && shardDevices.Select(BackendFactory.Kind).Distinct(StringComparer.OrdinalIgnoreCase).Count() > 1)
            throw new NotSupportedException($"An ERNIE-5.5 layer split over mixed GPU kinds has not been run; name devices of one kind ({string.Join(" + ", shardDevices)}).");
    }

    /// <summary>Plans an ERNIE-5.5 layer split over <paramref name="shardDevices"/> by the checkpoint's bytes per layer (explicit engine ratios win,
    /// else free memory), with the LM head charged to the last stage.</summary>
    private IReadOnlyList<LlmStagePlan> PlanErnie5Split(string deviceKey, string root, string[] shardDevices)
    {
        Ernie5Config config = Ernie5Config.Load(Path.Combine(root, "config.json"));
        long checkpointBytes = Directory.EnumerateFiles(root, "*.safetensors").Sum(LinkedFileLength.Of);
        // BF16 LM head; the MTP layer and the embedding stay in the average, which errs toward more room per stage.
        long headBytes = 2L * config.VocabSize * config.HiddenSize;
        long perLayer = Math.Max(1, (checkpointBytes - headBytes) / Math.Max(1, config.NumHiddenLayers));
        IReadOnlyList<float>? ratios = deviceKey.Contains('+') ? null : _engine.Placement.ShardRatios;
        return PlacementPlanner.LlmSplitPlan(shardDevices, ratios, config.NumHiddenLayers, perLayer, headBytes);
    }

    /// <summary>Loads a qwen4exp GGUF across <paramref name="shardDevices"/>. The engine reads the layer count and each layer's bytes from the header —
    /// dense and routed-expert bytes apart — charges lm_head to the last stage, takes each device's budget from its backend's free memory, and plans the
    /// ranges and every stage's experts from that stage's own budget (<see cref="PlanQwen4Residency"/>). A stage whose weights all fit uploads them,
    /// routed experts grouped per projection, during the load and keeps them for the model's lifetime. A stage whose experts do not fit keeps its dense
    /// weights resident and attaches one <see cref="MoeExpertOffload"/> sized from its budget: the experts fill the VRAM the dense weights leave, the rest
    /// run on the host from the mapped checkpoint (page cache, so host RAM first, then storage). No expert is ever uploaded per call. Each stage also
    /// keeps room for its full-attention layers' caches, which every new sequence preallocates for <paramref name="contextTokens"/>.</summary>
    private void LoadQwen4Split(TextDeviceSlot slot, string path, string[] shardDevices, int contextTokens, MemoryPolicy policy,
        TextRequest request, TextPlacement? selected, MemoryReservation? reservation, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        DisposeStageBackends(slot);
        using GgufLoader header = new();
        header.Load(path);
        EnsureRamHeadroomForQwen4(Qwen4TrunkDescriptors(header.Descriptors.Values, Qwen4MtpLayout.TrunkLayers(header.Metadata)), path, header.Metadata);
        int layers = Qwen4MtpLayout.TrunkLayers(header.Metadata);
        if (layers < shardDevices.Length)
            throw new NotSupportedException($"A Qwen4 split over {shardDevices.Length} devices needs at least that many layers; the checkpoint has {layers}.");
        // The budgets come from live backends, so a context's own memory is already out of the free figure the plan reads.
        List<IBackend> backends = new(shardDevices.Length);
        IReadOnlyList<LlmStagePlan> plan;
        List<LlmStage> stages = new(shardDevices.Length);
        LlmPlacement placement;
        bool[] offloaded;
        long[] expertBudgets, budgets, perLayerDense, perLayerExpert;
        long headBytes;
        try
        {
            foreach (string device in shardDevices)
            {
                cancel.ThrowIfCancellationRequested();
                backends.Add(CreateBackendFor(device));
            }
            if (selected?.Qwen4Stages is { } stagesSelected)
            {
                ArgumentNullException.ThrowIfNull(reservation);
                (plan, offloaded, expertBudgets, perLayerDense, perLayerExpert, headBytes) = stagesSelected;
                budgets = new long[backends.Count];
                for (int i = 0; i < budgets.Length; i++)
                {
                    DeviceMemoryUsage usage = backends[i].GetDeviceMemoryUsage();
                    long free = MemoryDeviceInventory.ConstrainFree(backends[i], usage.FreeBytes);
                    TextPlacementDevice live = new(shardDevices[i], free) { TotalBytes = usage.TotalBytes };
                    budgets[i] = Qwen4StagePlacement.RecheckBudget(selected.DeviceBudgets![i], live, policy,
                        selected.Qwen4PrefillBytes, reservation);
                }
                reservation.Recheck("host", HostMemoryInfo.LoadRoomBytes());
                if (OperatingSystem.IsWindows()) reservation.Recheck("commit", HostMemoryInfo.AvailableCommitBytes());
            }
            else
            {
                if (policy.ConstrainsVram)
                    throw new NotSupportedException("A Qwen4 split needs a stage forecast to enforce a VRAM limit or reserve.");
                budgets = BudgetsFor(backends);
                (plan, offloaded, expertBudgets, perLayerDense, perLayerExpert, headBytes) = PlanQwen4SplitFor(header, layers, shardDevices, budgets, contextTokens);
                if (request.CacheWeightCasts == true && offloaded.Any(static b => b))
                    throw new NotSupportedException("Qwen4 expert offload requires CacheWeightCasts set to false or Auto.");
            }
            ApplyCacheWeightCastsOverride(slot, request, backends, request.CacheWeightCasts.HasValue, Qwen4PlanSlackBytes);
            if (offloaded.Any(static b => b))
            {
                if (!policy.AllowsCpuOffload || !policy.AllowsCpuCompute || !policy.AllowsStorage)
                    throw new NotSupportedException("These Qwen4 stages require mapped expert offload with CPU misses.");
                // Fail before any weight is read: the planner's route refuses this combination, and an explicit device
                // list must not discover it at the first host miss, after a multi-GB load across every card.
                string? hostReason = TextPlacementDemandReader.ExpertsHostReason(
                    header.Descriptors.Values.Where(static d => d.Name.Contains("_exps.", StringComparison.Ordinal)).Select(static d => d.DType),
                    header.Metadata.GetInteger($"{Qwen4GgufArchitecture}.embedding_length"),
                    header.Metadata.GetInteger($"{Qwen4GgufArchitecture}.expert_feed_forward_length"));
                if (hostReason is not null)
                    throw new NotSupportedException($"Qwen4 expert offload on '{path}': {hostReason}");
                for (int s = 0; s < plan.Count; s++)
                {
                    if (offloaded[s] && backends[s] is not CudaBackend)
                        throw new NotSupportedException($"Qwen4 expert offload needs a CUDA stage; {plan[s].Device} is "
                            + $"{BackendFactory.Kind(plan[s].Device)}. The offload caches experts on the device and runs misses on the host.");
                }
            }
            cancel.ThrowIfCancellationRequested();
            for (int s = 0; s < plan.Count; s++) stages.Add(new LlmStage(backends[s], plan[s].StartLayer, plan[s].EndLayer));
            placement = new([.. stages]);
        }
        catch
        {
            foreach (IBackend backend in backends) DisposeFailedStage(backend);
            throw;
        }
        bool expertsOffloaded = offloaded.Any(static b => b);

        slot.Placement = placement;
        slot.Backend = placement.LastBackend;
        slot.ExtraStageBackends = [.. stages.Select(s => s.Backend).Where(b => !ReferenceEquals(b, placement.LastBackend))];
        // PreloadExperts uploads each resident stage's weights now, the experts grouped per projection so the MoE layers route on the device.
        Qwen4LoadOptions options = new()
        {
            ResidentWeights = true, PreloadExperts = true, OffloadedStages = expertsOffloaded ? offloaded : null,
            AllowDeviceEmbedding = selected?.AllowQwen4DeviceEmbedding ?? !policy.ConstrainsVram,
            HostExpertMissesOnly = policy.ConstrainsVram,
            ReservedContextTokens = contextTokens, ContextSetByUser = ContextSetByUser,
        };
        try
        {
            cancel.ThrowIfCancellationRequested();
            SsmLanguageModel ssm = SsmLanguageModel.LoadQwen4Gguf(path, placement, options);
            slot.SsmModel = ssm;
            cancel.ThrowIfCancellationRequested();
            Logs.Info($"[TextService] {((Qwen4SsmModel)ssm.Model).Trunk.DescribeContextReserve()}");
            slot.SsmPipeline = new SsmGenerationPipeline(ssm.Model, ssm.Tokenizer, placement.LastBackend, ssm.Template);

            MoeExpertOffload?[] stageOffloads = new MoeExpertOffload?[plan.Count];
            if (expertsOffloaded)
            {
                Qwen4Model trunk = ((Qwen4SsmModel)ssm.Model).Trunk;
                for (int s = 0; s < plan.Count; s++)
                {
                    cancel.ThrowIfCancellationRequested();
                    if (!offloaded[s]) continue;
                    LlmStagePlan stagePlan = plan[s];
                    LlmStage stage = stages[s];
                    if (expertBudgets[s] < TextPlacementPlanner.MinExpertBudgetBytes)
                        Logs.Warning($"[TextService] Qwen4 stage {stagePlan.Device} expert cache is {expertBudgets[s] >> 20} MB, under the "
                            + $"{TextPlacementPlanner.MinExpertBudgetBytes >> 20} MB floor; cache misses all run on the host.");
                    stageOffloads[s] = ExpertOffloadSetup.AttachPlannedStage(stage.Backend, trunk,
                        trunk.EnumerateStageDenseGroups(stagePlan.StartLayer, stagePlan.EndLayer, s == plan.Count - 1),
                        Math.Max(HostOnlyExpertCacheBytes, StableExpertBudget(expertBudgets[s])), stagePlan.StartLayer, stagePlan.EndLayer,
                        $"[TextService] Qwen4 stage {stagePlan.Device}", policy, cancel);
                    slot.ExpertOffloads.Add(stageOffloads[s]!);
                }
                LimitQwen4Copies(slot, selected?.ExpertHostBudgetBytes ?? 0, selected?.Qwen4Stages);
                slot.CacheWeightCastsApplied = backends.Any(static b => b.CacheWeightCasts) ? null : false;
            }

            cancel.ThrowIfCancellationRequested();
            slot.PreloadRedundantWeightSplitsApplied = null;
            AttachQwen4Tower(slot, path, [.. stages.Select((stage, s) => TowerDevice(stage.Backend, stageOffloads[s]))]);
            cancel.ThrowIfCancellationRequested();
            slot.LoadedPath = path;
        }
        catch
        {
            RollbackQwen4Split(slot);
            throw;
        }

        string[] stageLines = Qwen4StageLines(plan, offloaded, expertBudgets, budgets, perLayerDense, perLayerExpert, headBytes, out long cacheBytes,
            out long requiredBytes);
        foreach (string line in stageLines) Logs.Info($"[TextService] Qwen4 {line}");
        slot.PlannedPlacement = selected ?? new TextPlacement(TextPlacementMode.Split, Feasible: true, shardDevices, cacheBytes, requiredBytes, budgets.Sum(),
            $"Split across {string.Join(" and ", shardDevices)}: {string.Join("; ", stageLines)}.")
        {
            CpuExperts = expertsOffloaded, StorageBacked = expertsOffloaded, Stages = plan, ContextTokens = contextTokens,
            CacheWeightCasts = request.CacheWeightCasts,
        };
        string ranges = string.Join(", ", plan.Select(s => $"{s.Device} [{s.StartLayer},{s.EndLayer})"));
        Logs.Info($"[TextService] Loaded GGUF Qwen4 '{Path.GetFileName(path)}' split across {ranges}"
            + (expertsOffloaded ? ", resident stages routed on the device, others with per-stage expert offload." : ", every routed expert resident."));
    }

    /// <summary>Drain partially seeded caches before closing their stages, even when no trunk reached the slot.</summary>
    internal void RollbackQwen4Split(TextDeviceSlot slot)
    {
        try { UnloadSlot(slot); }
        catch (Exception error) { Logs.Debug($"[TextService] Releasing an incomplete Qwen4 split failed: {error.Message}"); }
        finally { DisposeStageBackends(slot); }
    }

    /// <summary>One line per planned stage for the load log and the slot's placement: its layers, the dense bytes it holds, and either the routed-expert
    /// bytes resident on the device or the expert cache's size, with the bytes that stay on the host. <paramref name="cacheBytes"/> sums the caches;
    /// <paramref name="requiredBytes"/> sums what the stages keep on their devices.</summary>
    internal static string[] Qwen4StageLines(IReadOnlyList<LlmStagePlan> plan, bool[] offloaded, long[] expertBudgets, long[] deviceBudgets,
        long[] perLayerDense, long[] perLayerExpert, long headBytes, out long cacheBytes, out long requiredBytes)
    {
        string[] lines = new string[plan.Count];
        cacheBytes = 0;
        requiredBytes = 0;
        for (int s = 0; s < plan.Count; s++)
        {
            LlmStagePlan stage = plan[s];
            long dense = s == plan.Count - 1 ? headBytes : 0, expert = 0;
            for (int l = stage.StartLayer; l < stage.EndLayer; l++) { dense += perLayerDense[l]; expert += perLayerExpert[l]; }
            long cache = offloaded[s] ? Math.Min(expert, StableExpertBudget(expertBudgets[s])) : expert;
            if (offloaded[s]) cacheBytes += cache;
            requiredBytes += dense + cache;
            lines[s] = $"stage {stage.Device} layers [{stage.StartLayer},{stage.EndLayer}): {dense >> 20} MB dense, "
                + (offloaded[s] ? $"expert cache {cache >> 20} MB" : $"{expert >> 20} MB of experts resident")
                + $", {(expert - cache) >> 20} MB on the host (device budget {deviceBudgets[s] >> 20} MB)";
        }
        return lines;
    }

    /// <summary>Each backend's budget for weights that all upload during the load, from its live free and total memory
    /// (<see cref="LlmPlacement.DeviceBudget"/> with every weight preloaded — the same figure the trunk checks). A device that reports none gets zero,
    /// which the planner refuses by name.</summary>
    private static long[] BudgetsFor(IReadOnlyList<IBackend> backends) =>
        [.. backends.Select(static backend =>
        {
            DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
            return LlmPlacement.DeviceBudget(usage.FreeBytes, usage.TotalBytes, allWeights: true);
        })];

    /// <summary>Loads a glm5_next directory (Sage S2.1 Flash) on the one device the request names. Weights are mapped and read per layer, so host memory
    /// and VRAM are not checked before the load.</summary>
    private void LoadGlm5NextDirectory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        DisposeSlotBackends(slot);
        IBackend backend = CreateBackendFor(deviceKey);
        LoadHostReferenceInto(slot, checkpoint, path, backend, [.. GateOrdinalsFor(slot, deviceKey)], plan: null);
        string name = Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar));
        Logs.Warning("[TextService] Sage S2.1 Flash has no memory guard yet: the host reference model reads each layer from the mapped checkpoint on every forward and keeps the dense weights as F32 host copies, so neither host RAM nor VRAM is checked before the load.");
        Logs.Info($"[TextService] Loaded Sage S2.1 Flash '{name}' on {deviceKey}.");
    }

    /// <summary>The Sage S2.1 Flash Text path runs on one device, without tensor parallelism.</summary>
    internal static void RequireRunnableGlm5NextPlacement(IReadOnlyList<string> shardDevices, int tensorParallelDegree)
    {
        if (tensorParallelDegree > 1)
            throw new NotSupportedException($"Sage S2.1 Flash has no tensor-parallel path; the engine's tensor-parallel degree is {tensorParallelDegree}.");
        if (shardDevices.Count >= 2)
            throw new NotSupportedException($"Sage S2.1 Flash runs on one device; {shardDevices.Count} were named ({string.Join(" + ", shardDevices)}).");
    }

    /// <summary>Loads an ERNIE-5.5 directory on the device the request names. On a GPU the layers are built once and each layer's per-token
    /// weights are preloaded while the device has room; the routed experts stay mapped and are uploaded as tokens pick them. On the CPU each
    /// layer is read and dequantized on every forward. Scheduler rounds take the device gate, so a GPU run does not share the card with
    /// another generation.</summary>
    private void LoadErnie5Directory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        DisposeSlotBackends(slot);
        string[] shardDevices = ResolveShardDevices(deviceKey);
        if (shardDevices.Length >= 2)
        {
            LoadErnie5Split(slot, deviceKey, checkpoint, path, shardDevices);
            return;
        }
        IBackend backend = CreateBackendFor(deviceKey);
        LoadHostReferenceInto(slot, checkpoint, path, backend, [.. GateOrdinalsFor(slot, deviceKey)], plan: null);
        string name = Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar));
        Logs.Warning(backend.Device.IsGpu
            ? "[TextService] ERNIE-5.5 has no memory guard yet; every layer stays built on the host and the routed experts are uploaded on demand, so neither host RAM nor VRAM is checked before the load."
            : "[TextService] ERNIE-5.5 has no host memory guard yet; its weights are mapped and dequantized one layer at a time, so the peak is not checked against free RAM.");
        if (slot.HostReference is Ernie5TextModel ernie)
        {
            try
            {
                MoeExpertOffload? ernieOffload = AttachErnie5ExpertCache(backend, ernie);
                if (ernieOffload is not null) slot.ExpertOffloads.Add(ernieOffload);
            }
            catch
            {
                // Without the cache the experts would be uploaded on every forward, so a half-attached model is unloaded rather than kept.
                UnloadSlot(slot);
                throw;
            }
        }
        Logs.Info($"[TextService] Loaded ERNIE-5.5 '{name}' on {deviceKey}{(backend.Device.IsGpu ? " with resident layers" : "")}.");
    }

    /// <summary>Device memory kept free after the expert cache is sized: the activations of a prefill and the cuBLAS and kernel workspace.</summary>
    private const long MaxwellDeviceHeadroomBytes = 2L << 30;

    /// <summary>Refuses a Maxwell placement the engine cannot run, before the slot unloads its current model. A GPU other than CUDA is refused: the
    /// device expert cache is CUDA-only, and without it the whole checkpoint would have to fit in device memory. The kind is read from the key
    /// (<see cref="NormalizeDeviceKey"/> resolves <c>auto</c>; it is resolved again here so a raw key cannot slip past).</summary>
    /// <exception cref="NotSupportedException">The device is a GPU other than CUDA.</exception>
    internal static void RequireMaxwellPlacement(string deviceKey)
    {
        string kind = BackendFactory.Kind(deviceKey);
        if (kind == "auto")
            kind = BackendFactory.Resolve(deviceKey);
        if (BackendFactory.IsDeviceKind(kind) && kind != "cuda")
            throw new NotSupportedException($"Maxwell on a GPU needs CUDA for its device expert cache; '{deviceKey}' is not CUDA. Load it on cuda:0 or cpu.");
    }

    /// <summary>Loads a Maxwell directory on one device, as a host reference model. On CUDA the dense weights are preloaded to the device and the
    /// routed experts sit behind a device expert cache sized from the free memory that remains; the cache is device-only, so a miss uploads the
    /// expert for that call. On the CPU every weight is read on the host. A GPU other than CUDA is refused: the expert cache is CUDA-only, and
    /// without it the whole checkpoint would have to fit in device memory.</summary>
    private void LoadMaxwellDirectory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        DisposeSlotBackends(slot);
        IBackend backend = CreateBackendFor(deviceKey);
        // Logged before the load, so it still shows when the load runs out of memory.
        Logs.Warning(backend.Device.IsCpu
            ? "[TextService] Maxwell CPU rereads mapped layers on each forward. Generation can be slow and the full RAM peak is unknown."
            : "[TextService] Maxwell GPU placement has no host or device peak forecast.");
        LoadHostReferenceInto(slot, checkpoint, path, backend, [.. GateOrdinalsFor(slot, deviceKey)], plan: null);
        string name = Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar));
        if (backend.Device.IsGpu)
        {
            try
            {
                MaxwellModel model = ((MaxwellTextModel)slot.HostReference!).Model;
                backend.PreloadWeightGroups(model.EnumerateDenseWeightGroups());
                long budget = Math.Max(0, backend.GetDeviceMemoryUsage().FreeBytes - MaxwellDeviceHeadroomBytes);
                MoeExpertOffload? maxwellOffload = ExpertOffloadSetup.AttachDeviceOnly(backend, model, budget, "[TextService]");
                slot.ExpertOffloads.Add(maxwellOffload);
            }
            catch
            {
                // Without the cache the experts would be uploaded on every forward, so a half-attached model is unloaded rather than kept.
                UnloadSlot(slot);
                throw;
            }
            Logs.Info($"[TextService] Loaded Maxwell-V1.0-Flash '{name}' on {deviceKey} with dense weights resident and a device expert cache.");
            return;
        }
        MaxwellModel cpu = ((MaxwellTextModel)slot.HostReference!).Model;
        cpu.ReserveCpuForward = bytes =>
        {
            MemoryReservation lease = MaxwellCpuMemory.Reserve(_engine.HostMemoryProbe, bytes, "decoder forward", CancellationToken.None);
            return (lease, written =>
            {
                lease.Materialized("host", written);
                lease.Materialized("commit", written);
            });
        };
        cpu.ReserveCpuProjection = bytes => MaxwellCpuMemory.Reserve(_engine.HostMemoryProbe, bytes, "projection", CancellationToken.None);
        Logs.Info($"[TextService] Loaded Maxwell-V1.0-Flash '{name}' on {deviceKey}.");
    }

    /// <summary>Attaches a device expert cache to a single-device ERNIE-5.5 load, sized to the VRAM its dense weights left free. Null when
    /// <c>vram.ernieExpertCache</c> is off, the device is not CUDA, or the room left cannot hold one expert.</summary>
    private static MoeExpertOffload? AttachErnie5ExpertCache(IBackend backend, Ernie5TextModel model)
    {
        if (!EngineKnobs.ErnieExpertCache.Value || backend is not CudaBackend) return null;
        Ernie5Model ernie = model.Generation.Model;
        DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
        long budget = ernie.ExpertCacheBudget(usage.FreeBytes, usage.TotalBytes);
        if (budget == 0)
        {
            // Attaching takes the experts out of auto-promotion, so a cache too small to hold one would only cost.
            Logs.Warning("[TextService] ERNIE-5.5 expert cache not attached: the VRAM left after the dense weights cannot hold one expert.");
            return null;
        }
        return ExpertOffloadSetup.AttachDeviceOnly(backend, ernie, budget, "[TextService] ERNIE-5.5");
    }

    /// <summary>Loads an ERNIE-5.5 directory with its layers split over <paramref name="shardDevices"/>, one backend per stage, every weight (routed
    /// experts and block-scale grids included) preloaded on its stage's device, so no forward reads the checkpoint. A stage whose weights do not fit
    /// its device refuses the load by name. The stages run one after another (a pipeline), so this speeds up one sequence by taking the weight
    /// reads off its path; it does not overlap requests.</summary>
    private void LoadErnie5Split(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path, string[] shardDevices)
    {
        IReadOnlyList<LlmStagePlan> plan = PlanErnie5Split(deviceKey, checkpoint.Root, shardDevices);
        List<IBackend> backends = [];
        try
        {
            foreach (LlmStagePlan stage in plan)
            {
                IBackend stageBackend = CreateBackendFor(stage.Device);
                backends.Add(stageBackend);
                // Every weight is preloaded, so only the small headroom PreloadBudget keeps is left; a cached 16-bit copy of a weight would
                // spend it. Recomputing the cast per call keeps the device's use to the preloaded weights and each op's buffers.
                stageBackend.CacheWeightCasts = false;
            }
        }
        catch
        {
            foreach (IBackend b in backends) b.Dispose();
            throw;
        }
        LlmPlacement placement = new([.. plan.Select((p, i) => new LlmStage(backends[i], p.StartLayer, p.EndLayer))]);
        Ernie5LoadOptions options = HfTextDirectoryLoader.Ernie5OptionsFor(backends[^1].Device) with { Placement = placement, PreloadExperts = true };
        try
        {
            // Owns the last backend from here, and disposes it on a failed load.
            LoadHostReferenceInto(slot, checkpoint, path, backends[^1], [.. GateOrdinalsFor(slot, deviceKey)], plan: null, ernie5: options);
        }
        catch
        {
            foreach (IBackend b in backends.Take(backends.Count - 1)) b.Dispose();
            throw;
        }
        slot.ExtraStageBackends = backends.Take(backends.Count - 1).ToList();
        string name = Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar));
        Logs.Info($"[TextService] Loaded ERNIE-5.5 '{name}' split over "
            + string.Join(" + ", plan.Select(p => $"{p.Device}[{p.StartLayer},{p.EndLayer})")) + " with every weight preloaded.");
    }

    /// <summary>Loads a Kimi K3.1 directory onto the devices the request names. One device loads the whole decoder; two or more (a request-level
    /// composite or the engine's shard devices) shard it, one rank per device, over the collective those devices support. A device that cannot be
    /// created throws; the load never falls back to fewer devices or to the CPU. Requests take the pipeline route, which gates the device they name,
    /// because the decoder has no batched decode.</summary>
    private void LoadKimiK31Directory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        DisposeSlotBackends(slot);
        string[] rankDevices = ResolveShardDevices(deviceKey);
        bool sharded = rankDevices.Length >= 2;
        List<IBackend> backends = [];
        ICollectiveComm? comm = null;
        try
        {
            foreach (string device in sharded ? rankDevices : new[] { deviceKey }) backends.Add(CreateBackendFor(device));
            comm = sharded ? CollectiveComm.Create(backends) : null;
            slot.HostReference = sharded
                ? HfTextDirectoryLoader.LoadKimiK31Sharded(checkpoint, backends, comm)
                : HfTextDirectoryLoader.LoadHostReference(checkpoint, backends[0]);
        }
        catch
        {
            comm?.Dispose();
            foreach (IBackend backend in backends) backend.Dispose();
            throw;
        }
        slot.TpComm = comm;
        slot.Backend = backends[0];
        slot.ExtraStageBackends = backends.Skip(1).ToList();
        slot.Pipeline = new TextGenerationPipeline(slot.HostReference.Generation, slot.HostReference.Tokenizer, slot.HostReference.Template);
        slot.Scheduler = null;
        slot.ResidencyPlan = null;
        slot.CacheWeightCastsApplied = null;
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.LoadedPath = path;
        string name = Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar));
        Logs.Warning("[TextService] Kimi K3.1 has no host memory guard yet; each rank's share is read at load and is not checked against free RAM.");
        Logs.Info(sharded
            ? $"[TextService] Loaded Kimi K3.1 '{name}' sharded over {rankDevices.Length} ranks ({string.Join(" + ", rankDevices)}) on the {comm!.Transport} collective."
            : $"[TextService] Loaded Kimi K3.1 '{name}' on {deviceKey}.");
    }

    /// <summary>Loads a MiniMax-M3 directory as a transformer model on the CPU backend: its block-sparse indexer selects on the host, so other backends refuse it. Batched decode refuses it too, so the slot has no scheduler.</summary>
    private void LoadMiniMaxM3Directory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        long availableKb = ReadAvailableMemoryKb();
        if (availableKb < 0)
            Logs.Warning("[TextService] Free host memory is unknown, so the MiniMax-M3 memory guard is off; a load larger than RAM will not be refused.");
        // The loader reads a budget of 0 as no limit, so a known, exhausted budget is passed as one byte: every load is then refused.
        long availableBytes = availableKb < 0 ? 0 : Math.Max(1, availableKb * 1024);
        IBackend backend = ReplaceWithHostBackend(slot, deviceKey, "MiniMax-M3");
        GgufLanguageModel? model = null;
        try
        {
            // Everything that can throw is built before the slot is touched, so a failed load leaves nothing half-assigned.
            model = HfTextDirectoryLoader.LoadMiniMaxM3(checkpoint, backend, availableBytes);
            slot.Pipeline = new TextGenerationPipeline(model.Transformer, model.Tokenizer, backend, model.Template);
        }
        catch
        {
            model?.Dispose();
            backend.Dispose();
            throw;
        }
        slot.Model = model;
        slot.Backend = backend;
        slot.Scheduler = null;
        slot.PlannedPlacement = null;
        slot.PlacementRequested = null;
        slot.CacheWeightCastsApplied = null;
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.LoadedPath = path;
        Logs.Info($"[TextService] Loaded MiniMax-M3 '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' on the CPU backend.");
    }

    private void RequireSingleDeviceNanbeige(string deviceKey)
    {
        if (ResolveShardDevices(deviceKey).Length >= 2)
            throw new NotSupportedException("Nanbeige runs its layer stack more than once per token and has no split placement: load it on one device.");
    }

    /// <summary>Refuses a CPU load whose widened (F32) weights, twice the size of the BF16 shards in <paramref name="directory"/>, do not fit in free host RAM.</summary>
    private static void EnsureRamHeadroomForWidenedShards(string directory)
    {
        long availableKb = ReadAvailableMemoryKb();
        if (availableKb < 0) return;
        long shardBytes = Directory.GetFiles(directory, "*.safetensors").Sum(static f => LinkedFileLength.Of(f));
        RequireHostRam(availableKb * 1024.0, shardBytes * 2.0 + (1L << 29), shardBytes, shardBytes, directory, dequantizesEverything: true, expandQuantizedToF32: false);
    }

    /// <summary>Loads a Nanbeige directory on one device as a looped-stack transformer. It decodes through the sequential pipeline only (a looped stack has no batched or graph decode), so the slot has no scheduler.</summary>
    private void LoadNanbeigeDirectory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        RequireSingleDeviceNanbeige(deviceKey);
        IBackend backend = SingleDeviceBackend(slot, deviceKey);
        // The CPU path widens the BF16 weights to F32, which is twice the shards' size in host memory.
        if (backend.Device.IsCpu) EnsureRamHeadroomForWidenedShards(path);
        GgufLanguageModel model = HfTextDirectoryLoader.LoadNanbeige(checkpoint, widenToF32: backend.Device.IsCpu);
        try
        {
            backend.PreloadWeightGroups(model.Transformer.EnumerateWeightGroups(includeRedundantSplits: false));
            slot.Pipeline = new TextGenerationPipeline(model.Transformer, model.Tokenizer, backend, model.Template);
        }
        catch
        {
            model.Dispose();
            throw;
        }
        slot.Model = model;
        slot.Scheduler = null;
        slot.PlannedPlacement = null;
        slot.PlacementRequested = null;
        slot.CacheWeightCastsApplied = null;
        slot.PreloadRedundantWeightSplitsApplied = false;
        slot.LoadedPath = path;
        Logs.Info($"[TextService] Loaded Nanbeige '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' ({model.Transformer.Config.LoopCount} loops) on {deviceKey}.");
    }

    /// <summary>Loads a stateful-family directory (LFM3, Spark-X) into the slot's SSM-style model, which carries its own state and KV cache, on the requested device.</summary>
    private void LoadStatefulDirectory(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        IBackend backend = SingleDeviceBackend(slot, deviceKey);
        slot.SsmModel = HfTextDirectoryLoader.LoadStateful(checkpoint);
        slot.SsmPipeline = new SsmGenerationPipeline(slot.SsmModel.Model, slot.SsmModel.Tokenizer, backend, slot.SsmModel.Template);
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.LoadedPath = path;
        Logs.Info($"[TextService] Loaded {checkpoint.ModelType} '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' on {deviceKey}.");
    }

    /// <summary>Refuses a V4.1 load that would not fit: the weights stay as mapped checkpoint bytes the kernel can drop and re-read, so what must fit in RAM is the working set (sequence state, prefill activations, small widened tensors and Engram row caches) plus a fixed margin.</summary>
    private static ResidencyPlan? EnsureRamHeadroomForDeepSeekV41(string directory, MemoryPolicy limits)
    {
        long? free = MemoryReservation.Available("host", HostMemoryInfo.LoadRoomBytes());
        if (free is null)
        {
            if (limits.RamLimitBytes.HasValue || limits.RamReserveBytes.HasValue || !limits.AllowsStorage)
                throw new NotSupportedException("Cannot verify DeepSeek-V4.1 RAM or storage limits without free host memory.");
            Logs.Warning("[TextService] Free host memory is unknown. DeepSeek-V4.1 host admission is unverified.");
            return null;
        }
        return RequireDeepSeekFit(directory, DeepSeekV41HostPlanner.Plan(directory, free.Value, limits));
    }

    /// <summary>The guard with the free host RAM supplied, so a test can judge synthetic memory. Plans from the checkpoint headers only, before any weight is mapped.</summary>
    /// <param name="availableKb">Free host RAM in KiB; below zero means unknown, and the plan is not made and the load is not refused. Zero is a
    /// known, exhausted budget.</param>
    /// <returns>The residency plan, or null when the free memory is unknown.</returns>
    internal static ResidencyPlan? EnsureRamHeadroomForDeepSeekV41(string directory, long availableKb)
    {
        if (availableKb < 0)
            return null;
        return RequireDeepSeekFit(directory, DeepSeekV41HostPlanner.Plan(directory, checked(availableKb * 1024)));
    }

    private static ResidencyPlan RequireDeepSeekFit(string directory, ResidencyPlan plan)
    {
        if (plan.Verdict == MemoryFitVerdict.Infeasible)
        {
            throw new HartsyInferenceException(
                $"Not enough free host RAM to safely load DeepSeek-V4.1 '{directory}': {plan.Reason} "
                + "Free RAM, then retry — loading anyway risks crashing the whole process.");
        }
        return plan;
    }

    private void LoadInto(TextDeviceSlot slot, string deviceKey, ModelSpec spec, TextRequest request, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        MemoryPolicy policy = request.Memory ?? MemoryPolicy.Resolve(_engine.MemoryPolicy, null);
        request = request with { Memory = policy };
        foreach (string key in ResolveShardDevices(deviceKey)) MemoryDevices.RequireAllowed(BackendFactory.CanonicalDeviceKey(key), policy);
        foreach (string key in deviceKey.Split('+')) MemoryDevices.RequireAllowed(BackendFactory.CanonicalDeviceKey(key), policy);
        if (!policy.AllowsMultiGpu && ResolveShardDevices(deviceKey).Length > 1)
            throw new ArgumentException("The requested placement uses multiple devices while multi-GPU is disabled.");
        // A timed-out shutdown keeps the complete slot alive, but the closed queue cannot serve a warm hit.
        if (!string.IsNullOrEmpty(spec.LocalPath) && slot.Scheduler is { IsStopping: true }) UnloadSlot(slot, reclaim: true);
        if (spec.LocalPath is string location)
        {
            if (slot.CollectiveReuseRefusal(location) is string refusal)
                throw new NotSupportedException(refusal);
            bool warm = KeepsLoadedModel(slot, location, hfDirectory: Directory.Exists(location));
            if (IsGgufCheckpoint(location))
                GgufRouteAdmission.ValidateCurrent(location, PeekArchitecture(location), deviceKey, ResolveShardDevices(deviceKey),
                    _engine.Placement.TensorParallelDegree, request, warm ? slot : null);
            if (warm && slot.Backend is { } active && slot.ExtraStageBackends is null)
                MemoryDevices.ValidateBackend(active, policy);
            if (warm && slot.PlannedPlacement is { } loaded)
            {
                ValidateReuse(loaded, policy, request);
                if (slot.SsmModel?.Model is Qwen4SsmModel)
                {
                    cancel.ThrowIfCancellationRequested();
                    TextPlacement checkedPlan = ReuseQwen4Casts(slot, loaded, request, preview: false);
                    if (!checkedPlan.Feasible) throw new HartsyInferenceException(checkedPlan.Reason);
                }
            }
        }
        MemoryPolicy originalPolicy = policy;
        string? retryReason = null;
        for (int attempt = 0; ; attempt++)
        {
            (TextPlacement? Plan, bool Qwen4Resident) attempted = default;
            try
            {
                cancel.ThrowIfCancellationRequested();
                LoadCore(slot, deviceKey, spec, request, policy, cancel, ref attempted);
                RecoverScheduler(slot);
                if (retryReason is not null && slot.PlannedPlacement is { } actual)
                    slot.PlannedPlacement = PublishUploadRetry(actual, originalPolicy, retryReason);
                return;
            }
            catch (Exception error)
            {
                // Nothing has generated a token yet. Refuse to retry a warm model or a scheduler with outstanding work.
                if (slot.LoadedPath is not null || slot.HasLeases) throw;
                UnloadSlot(slot, reclaim: true);
                // Resident upload can fail before slot.SsmModel is assigned. In that case UnloadSlot
                // has no model to free, so retire this slot's backend before measuring the retry.
                if (attempted.Qwen4Resident) DisposeStageBackends(slot);
                cancel.ThrowIfCancellationRequested();
                if (attempt != 0) throw;
                if (attempted.Qwen4Resident)
                {
                    if (Qwen4OffloadRetry(request, policy, error) is not { } offload) throw;
                    request = offload;
                    retryReason = "Qwen4 resident upload ran out of VRAM. Replanning once for expert offload.";
                    Logs.Warning($"[TextService] {retryReason}");
                    continue;
                }
                if (HybridOffloadRetry(attempted.Plan, request, policy, error) is { } hybrid)
                {
                    DisposeStageBackends(slot);
                    CollectReleased(reclaim: true);
                    request = hybrid;
                    policy = hybrid.Memory!;
                    retryReason = "Resident expert upload ran out of VRAM. Replanning once for a bounded expert cache.";
                    Logs.Warning($"[TextService] {retryReason}");
                    continue;
                }
                if (SmallerExpertCache(attempted.Plan, policy, error) is not { } retry) throw;
                policy = retry;
                request = request with { Memory = retry };
                retryReason = $"Expert upload ran out of VRAM. Replanning once with {retry.ExpertCacheVramBytes >> 20} MiB of expert cache.";
                Logs.Warning($"[TextService] {retryReason}");
            }
        }
    }

    /// <summary>The retry ceiling sizes the actual cache. Only the original user or deployment policy
    /// can lock a mapped cache against later reclamation.</summary>
    internal static TextPlacement PublishUploadRetry(TextPlacement actual, MemoryPolicy originalPolicy, string reason) => actual with
    {
        UploadRetryReason = reason,
        AdmissionPolicy = actual.Qwen4MappedRun.HasValue ? originalPolicy : actual.AdmissionPolicy,
    };

    /// <summary>Resolve before choosing a slot, and use the same selection for request-aware previews.</summary>
    internal static TextRequest ResolveMemory(TextRequest request, MemoryPolicy? server, string primary)
    {
        if (request.Device is { } selection && selection.Contains('+') && selection.Split('+').Any(string.IsNullOrWhiteSpace))
            throw new ArgumentException("A composite needs a device on each side of every '+'.");
        if (request.Memory is null && server is null) return request;
        MemoryPolicy policy = MemoryPolicy.Resolve(server, request.Memory);
        string device = request.Device ?? policy.PrimaryDevice
            ?? (policy.Devices is null ? primary : BackendFactory.CanonicalDeviceKey(MemoryDevices.Primary(primary, policy)));
        string[] devices = device.Split('+').Select(BackendFactory.CanonicalDeviceKey).ToArray();
        foreach (string key in devices) MemoryDevices.RequireAllowed(key, policy);
        if (devices.Length > 1 && (!policy.AllowsMultiGpu || policy.Mode == "gpu"))
            throw new ArgumentException("A composite device conflicts with single-GPU placement.");
        if (policy.PrimaryDevice is not null && policy.PrimaryDevice != devices[0])
            throw new ArgumentException("Device selection conflicts with the requested primary GPU.");
        if (request.AlwaysFreeMemory is bool free && (free && policy.Retention == "keep" || !free && policy.Retention == "unload"))
            throw new ArgumentException("AlwaysFreeMemory conflicts with the requested retention policy.");
        string? mode = policy.Mode;
        if (policy.SplitRatios is not null || policy.SplitMode == "layer") mode = "split";
        if (mode is not null && request.Placement is not null && TextPlacementModes.Parse(request.Placement) != TextPlacementMode.Auto
            && TextPlacementModes.Parse(request.Placement) != TextPlacementModes.Parse(mode))
            throw new ArgumentException("The requested placement conflicts with the memory policy.");
        return request with
        {
            Memory = policy,
            Device = device,
            Placement = mode ?? request.Placement,
            AlwaysFreeMemory = policy.Retention switch { "unload" => true, "keep" => false, _ => request.AlwaysFreeMemory },
        };
    }

    internal static void ValidateReuse(TextPlacement loaded, MemoryPolicy policy, TextRequest request)
    {
        foreach (string key in loaded.Devices) MemoryDevices.RequireAllowed(BackendFactory.CanonicalDeviceKey(key), policy);
        ExpertOffloadSetup.CheckPrefetch(loaded, policy);
        TextPlacementMode mode = TextPlacementModes.Parse(request.Placement ?? policy.Mode ?? EngineKnobs.TextPlacement.Value);
        if (request.CacheWeightCasts is bool requested && loaded.CacheWeightCasts is bool retaining && requested != retaining)
            throw new HartsyInferenceException("The loaded model has a different GPU weight cast policy. Unload it before changing CacheWeightCasts.");
        MemoryPolicy previous = loaded.AdmissionPolicy ?? new MemoryPolicy();
        bool offload = loaded.Mode == TextPlacementMode.Offload || loaded.CpuExperts;
        bool split = loaded.Mode == TextPlacementMode.Split;
        if (policy.SplitMode is "expert" or "component" or "tensor")
            throw new NotSupportedException($"This GGUF planner has no {policy.SplitMode} split executor.");
        if (policy.SplitRatios is { } ratios && (!split || policy.Devices is null || !loaded.Devices.SequenceEqual(policy.Devices)
            || previous.SplitRatios is not { } applied || !SameRatios(applied, ratios)))
            throw new HartsyInferenceException("The loaded split has different devices or ratios. Unload it before changing the split.");

        // Warm hybrid and fixed text requests reprice KV, scratch, casts and headroom under the slot
        // lock before generation. Keep cold limits for deployment-only calls and unprofiled routes.
        bool fixedCache = loaded.Transformer is not null && (loaded.CpuTransformer is not null || loaded.DeviceBudgets?.Count == loaded.Devices.Count)
            && (LastImage(request) is null || loaded.CpuTransformer?.MappedQ4K == true);
        bool reforecast = HasTransformerWork(request) && (loaded.Hybrid is not null || fixedCache);
        bool profiled = loaded.Hybrid is not null || reforecast;
        long fixedReserve = loaded.Qwen4Stages is null ? TextPlacementPlanner.ReserveBytes : Qwen4PlanSlackBytes;
        long requestedReserve = loaded.Mode == TextPlacementMode.Cpu ? 0 : policy.VramReserveBytes ?? 0;
        long admittedReserve = Math.Max(fixedReserve, previous.VramReserveBytes ?? 0);
        long extra = loaded.Qwen4Stages is null ? UnpricedReserve(loaded, policy) : 0;
        bool exceedsDevice = policy.VramLimitBytes is long cap && loaded.Mode != TextPlacementMode.Cpu
            && (loaded.DeviceBudgets is { } budgets ? budgets.Any(b => b.RequiredBytes > cap - extra) : loaded.RequiredBytes > cap - extra);
        long copies = loaded.ExpertHostBudgetBytes ?? (offload ? long.MaxValue : 0);
        if ((!policy.AllowsMultiGpu && loaded.Devices.Count > 1) || (!policy.AllowsCpuCompute && loaded.CpuExperts)
            || (!policy.AllowsCpuOffload && offload) || (!policy.AllowsStorage && loaded.StorageBacked)
            || (policy.PrimaryDevice is { } primary && loaded.Devices[0] != primary) || (policy.SplitMode == "layer" && !split)
            || (mode != TextPlacementMode.Auto && mode != loaded.Mode) || loaded.ExpertBudgetBytes > policy.ExpertCacheVramBytes
            || (!reforecast && (loaded.HostRequiredBytes > policy.RamLimitBytes || exceedsDevice))
            || (!profiled && (requestedReserve > admittedReserve || (policy.RamReserveBytes ?? 0) > (previous.RamReserveBytes ?? 0)))
            || copies > policy.PinnedRamLimitBytes || copies > policy.ExpertCacheRamBytes)
            throw new HartsyInferenceException("The loaded placement conflicts with this request. Unload the idle model before changing placement.");

        static bool SameRatios(IReadOnlyList<float> a, IReadOnlyList<float> b)
        {
            if (a.Count != b.Count) return false;
            for (int i = 1; i < a.Count; i++)
                if ((double)a[i] * b[0] != (double)b[i] * a[0]) return false;
            return true;
        }
    }

    /// <summary>Retry a failed Qwen4 resident upload through the ordinary planner, admission and loader with all original limits.</summary>
    internal static TextRequest? Qwen4OffloadRetry(TextRequest request, MemoryPolicy policy, Exception error)
    {
        if (request.CacheWeightCasts == true || policy.AllowFallback == false || !policy.AllowsCpuOffload || !policy.AllowsCpuCompute || !policy.AllowsStorage
            || policy.Mode is not null || policy.SplitMode is not null || policy.SplitRatios is not null
            || TextPlacementModes.Parse(request.Placement ?? EngineKnobs.TextPlacement.Value) != TextPlacementMode.Auto
            || !RecoverableUpload(error)) return null;
        return request with { Placement = "offload", Memory = policy };
    }

    /// <summary>Retry a packed MoE preload only on its selected CUDA device. The planner prices misses,
    /// mapped pages and commit again with fresh readings before attaching any expert cache.</summary>
    internal static TextRequest? HybridOffloadRetry(TextPlacement? plan, TextRequest request, MemoryPolicy policy, Exception error)
    {
        if (plan is not { Feasible: true, Mode: TextPlacementMode.Gpu, Hybrid: { } model, Devices.Count: 1 }
            || model.Experts <= TextPlacementPlanner.MinExpertBudgetBytes || !plan.DeviceKey.StartsWith("cuda:", StringComparison.Ordinal)
            || !policy.AllowsCpuOffload || policy.AllowFallback == false || request.CacheWeightCasts == true
            || policy.Mode is not null || policy.SplitMode is not null || policy.SplitRatios is not null
            || TextPlacementModes.Parse(request.Placement ?? EngineKnobs.TextPlacement.Value) != TextPlacementMode.Auto
            || !RecoverableUpload(error)) return null;
        if (policy.ExpertCacheVramBytes is long cap)
        {
            if (cap < TextPlacementPlanner.MinExpertBudgetBytes || cap >= model.Experts) return null;
        }
        else
        {
            long limit = Math.Max(TextPlacementPlanner.MinExpertBudgetBytes, model.Experts / 2);
            policy = policy with { ExpertCacheVram = limit.ToString(CultureInfo.InvariantCulture) };
        }
        return request with { Placement = "offload", Memory = policy };
    }

    private static bool RecoverableUpload(Exception failure) => failure switch
    {
        OutOfVramException oom => !oom.RetryCannotHelp,
        OperationCanceledException or InvalidDataException or NotSupportedException or OutOfMemoryException => false,
        AggregateException aggregate => aggregate.InnerExceptions.Count > 0 && aggregate.InnerExceptions.All(RecoverableUpload),
        _ => failure.InnerException is { } inner && RecoverableUpload(inner),
    };

    internal static MemoryPolicy? SmallerExpertCache(TextPlacement? plan, MemoryPolicy policy, Exception error)
    {
        if (policy.AllowFallback == false || policy.ExpertCacheVram is not null
            || plan is not { Mode: TextPlacementMode.Offload, Feasible: true }) return null;
        if (plan.Qwen4MappedRun.HasValue && error is OutOfVramException { IsAdmissionRefusal: true } admission)
        {
            // Repeating the same claim cannot help. Only retry a smaller claim that can cover the shortfall.
            long deficit = admission.RequestedBytes - admission.AvailableBytes;
            if (deficit <= 0 || deficit > plan.ExpertBudgetBytes) return null;
            // Mapped Qwen4 can give up its last cache step and execute all experts on the host.
            long room = plan.ExpertBudgetBytes - deficit;
            long reduced = room - room % ExpertBudgetStepBytes;
            return policy with { ExpertCacheVram = reduced.ToString(CultureInfo.InvariantCulture) };
        }
        if (plan.ExpertBudgetBytes <= TextPlacementPlanner.MinExpertBudgetBytes || !RecoverableUpload(error)) return null;
        long limit = Math.Max(TextPlacementPlanner.MinExpertBudgetBytes, plan.ExpertBudgetBytes / 2);
        return policy with { ExpertCacheVram = limit.ToString(CultureInfo.InvariantCulture) };
    }

    private void LoadCore(TextDeviceSlot slot, string deviceKey, ModelSpec spec, TextRequest request, MemoryPolicy policy,
        CancellationToken cancel, ref (TextPlacement? Plan, bool Qwen4Resident) attempted)
    {
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
            throw new HartsyInferenceException(
                $"No checkpoint found for model '{spec.Requested}'. Pass a .gguf file via the model spec " +
                $"(looked under '{RepoPaths.ModelsRoot()}').");
        if (Mistral5Checkpoint.Recognizes(path))
        {
            LoadMistral5(slot, deviceKey, path, policy, request, cancel);
            return;
        }
        if (ProbeHfDirectory(path) is { } hfCheckpoint)
        {
            long? hy4Budget = HfTextDirectoryLoader.IsHy4Flash(hfCheckpoint) ? _engine.Options.Hy4FlashStreamingBudgetBytes : null;
            HfTextDirectoryLoader.ValidateDirectoryPolicy(hfCheckpoint, policy, deviceKey, request.Placement,
                ResolveShardDevices(deviceKey), BackendFactory.CudaKernelRefusal, _engine.Placement.TensorParallelDegree,
                streamedRequest: HfTextDirectoryLoader.UsesCpuStream(hfCheckpoint, hy4Budget) ? request : null);
            if (hy4Budget.HasValue)
                Hy4FlashHostPlanner.CheckPrompt(hfCheckpoint.Root, request,
                    KeepsLoadedModel(slot, path, hfDirectory: true) ? slot.HostReference as Hy4FlashTextModel : null);
            if (string.Equals(hfCheckpoint.ModelType, LLM.Models.DeepseekOcr.DeepseekOcrConfig.ModelType, StringComparison.Ordinal) && DeepseekOcrRuntime.Recognizes(path))
            {
                if (KeepsLoadedModel(slot, path, hfDirectory: true))
                {
                    LogLoadTimeSettingMismatch(slot, deviceKey, "CacheWeightCasts", request.CacheWeightCasts, slot.CacheWeightCastsApplied);
                    return;
                }
                UnloadSlot(slot, reclaim: true);
                LoadDeepseekOcr(slot, deviceKey, path, request);
                return;
            }
            if (string.Equals(hfCheckpoint.ModelType, LLM.Models.MossVl.MossVlConfig.ModelType, StringComparison.Ordinal))
            {
                if (KeepsLoadedModel(slot, path, hfDirectory: true))
                {
                    LogLoadTimeSettingMismatch(slot, deviceKey, "CacheWeightCasts", request.CacheWeightCasts, slot.CacheWeightCastsApplied);
                    LogMossVlLowVramMismatch(slot, deviceKey, request);
                    return;
                }
                UnloadSlot(slot, reclaim: true);
                LoadMossVl(slot, deviceKey, path, request);
                return;
            }
            LoadHfDirectory(slot, deviceKey, hfCheckpoint, path, policy, hy4Budget, request, cancel);
            return;
        }
        if (KeepsLoadedModel(slot, path, hfDirectory: false))
        {
            LogLoadTimeSettingMismatch(slot, deviceKey, "CacheWeightCasts", request.CacheWeightCasts, slot.CacheWeightCastsApplied);
            LogLoadTimeSettingMismatch(slot, deviceKey, "PreloadRedundantWeightSplits", request.PreloadRedundantWeightSplits, slot.PreloadRedundantWeightSplitsApplied);
            LogPlacementMismatch(slot, deviceKey, request.Placement);
            LogMossVlLowVramMismatch(slot, deviceKey, request);
            return;
        }
        string[] shardDevices = ResolveShardDevices(deviceKey);
        ValidateShardDevices(shardDevices);
        string architecture0 = PeekArchitecture(path);
        bool hybrid = HybridMemoryProfile.Handles(architecture0, deviceKey == "cpu");
        bool qwen4 = string.Equals(architecture0, Qwen4GgufArchitecture, StringComparison.Ordinal);
        bool singleDeviceOnly = SingleDeviceOnly(architecture0);
        if (hybrid && (shardDevices.Length > 1 || _engine.Placement.TensorParallelDegree > 1))
            throw new NotSupportedException($"{architecture0} has no multi-device executor.");
        if (qwen4 && (shardDevices.Length > 1 || policy.Mode == "split")
            && (policy.SplitRatios is not null || policy.ExpertCacheRam is not null || policy.ExpertCacheVram is not null || policy.PinnedRamLimit is not null))
            throw new NotSupportedException("The Qwen4 stage planner sizes its own expert caches and layer ratios.");
        bool genericSplit = !singleDeviceOnly && shardDevices.Length >= 2
            && _engine.Placement.TensorParallelDegree <= 1 && shardDevices.All(static d => BackendFactory.Kind(d) == "cuda");
        long replaceable = genericSplit ? 0 : ReplaceableWeights(slot, deviceKey, path);
        TextPlacement? placement = null;
        // Reject absolute constraints and unsupported routes before retiring the old Vulkan slot.
        // A live shortage alone is conditional. Only the post-release plan can authorize a load.
        if (hybrid && deviceKey.StartsWith("vulkan:", StringComparison.Ordinal) && slot.LoadedPath is not null
            && slot.Backend is { } current && current.Device.ToString() == deviceKey)
            CheckVulkanSwitch(PlanPlacement(deviceKey, path, request, current), policy);
        if (genericSplit)
            placement = PlanFixedSplit(path, request, shardDevices, deviceKey.Contains('+') ? null : _engine.Placement.ShardRatios);
        else if (deviceKey == "cpu" && !hybrid && CpuTransformerAdmission.Supports(architecture0, path, request))
        {
            try
            {
                placement = PlanPlacement(deviceKey, path, request, replaceable: replaceable);
            }
            catch (NotSupportedException unsupported) when (request.AutoFallbackReason is null
                && policy.AllowsStorage && policy.RamLimitBytes is null && policy.RamReserveBytes is null)
            {
                // Unprofiled variants of an otherwise supported family keep the original CPU guard.
                Logs.Debug($"[TextService] CPU memory profile unavailable. {unsupported.Message}");
            }
        }
        else if ((hybrid && deviceKey == "cpu") || ((hybrid || !singleDeviceOnly) && PlacementApplies(deviceKey, path)))
            placement = PlanPlacement(deviceKey, path, request, replaceable: replaceable,
                liveCudaF16: hybrid ? LiveCudaKvSupport(slot, deviceKey) : null);
        if (placement is { Feasible: false }) throw new HartsyInferenceException(placement.Reason);
        TextPlacement? hybridPlan = hybrid ? placement : null;
        if (!qwen4 && placement?.Mode == TextPlacementMode.Offload) attempted = (placement, false);
        bool cpuMoss = deviceKey == "cpu" && architecture0 == LLM.Models.MossVl.MossVlConfig.ModelType;
        using MemoryReservation? mossCopies = cpuMoss ? MossVlCpuProfile.Reserve(path, _engine.HostMemoryProbe(), policy, cancel) : null;
        // The decoder minimum excludes the tower and nonquantized weights. Preflight the
        // remaining legacy check too, so a predictable refusal preserves the previous slot.
        if (cpuMoss) EnsureRamHeadroomFor(path, dequantizesEverything: true);
        cancel.ThrowIfCancellationRequested();
        UnloadSlot(slot, reclaim: true);
        if (placement is not null && replaceable > 0)
        {
            // The previous estimate was conditional on releasing this slot. The driver may keep
            // allocations or another process may take the freed memory. Only live readings can admit.
            cancel.ThrowIfCancellationRequested();
            placement = PlanPlacement(deviceKey, path, request, liveCudaF16: hybrid ? LiveCudaKvSupport(slot, deviceKey) : null);
            if (!placement.Feasible) throw new HartsyInferenceException(placement.Reason);
            if (hybrid) hybridPlan = placement;
            if (!qwen4) attempted = (placement.Mode == TextPlacementMode.Offload ? placement : null, false);
        }
        // MOSS-VL's cross-attention decoder and in-file vision tower have their own loader; it runs on one device.
        if (string.Equals(architecture0, LLM.Models.MossVl.MossVlConfig.ModelType, StringComparison.Ordinal))
        {
            if (mossCopies is not null)
            {
                HostMemoryReading machine = _engine.HostMemoryProbe();
                mossCopies.Recheck("host", machine.LoadRoom(allowStorage: true));
                mossCopies.Recheck("commit", machine.AvailableCommitBytes);
            }
            LoadMossVl(slot, deviceKey, path, request);
            return;
        }
        // TP claims ShardDevices as its rank list (ValidatePlacement enforces Count == degree and excludes
        // every other multi-device mode). This branch MUST come before the layer-split one — without it a
        // TP config would silently layer-split, pass token parity AND the both-cards VRAM check, and read
        // as green while testing nothing (the DiT-mosaic lesson).
        int tpDegree = _engine.Placement.TensorParallelDegree;
        if (tpDegree > 1 && !deviceKey.Contains('+') && shardDevices.Length == tpDegree && !singleDeviceOnly
            && !SsmLanguageModel.IsSsmArchitecture(architecture0))
        {
            EnsureRamHeadroomFor(path, dequantizesEverything: true);
            LoadTensorParallel(slot, path, request, shardDevices, CreateBackendFor, CollectiveComm.Create, cancel);
            return;
        }
        if (shardDevices.Length >= 2 && qwen4 && !genericSplit)
        {
            LoadQwen4Split(slot, path, shardDevices, PlannedContextTokens(request), policy, request, null, null, cancel);
            return;
        }
        if (shardDevices.Length >= 2 && tpDegree <= 1 && !singleDeviceOnly && !genericSplit)
        {
            EnsureRamHeadroomFor(path, dequantizesEverything: false);
            LoadSharded(slot, deviceKey, path, request, shardDevices, cancel);
            return;
        }
        // The placement planner decides a GGUF on one CUDA device before any backend is built, so a split or a refusal never
        // creates a backend it then throws away.
        if (placement is not null)
        {
            Logs.Info($"[TextService] Placement for '{Path.GetFileName(path)}': {placement.Mode} on {placement.DeviceKey}. {placement.Reason}");
            if (!placement.Feasible)
                throw new HartsyInferenceException($"Cannot load '{Path.GetFileName(path)}': {placement.Reason}");
            if (placement.CacheWeightCasts is bool retain)
            {
                if (!qwen4 && !retain && request.CacheWeightCasts is null && placement.Mode != TextPlacementMode.Offload)
                    Logs.Warning($"[TextService] {placement.Reason}");
                request = request with { CacheWeightCasts = retain };
            }
            if (placement.Mode == TextPlacementMode.Split)
            {
                using MemoryReservation splitReservation = ReserveSplit(placement, policy, cancel);
                if (qwen4)
                {
                    if (placement.CpuExperts) Logs.Warning($"[TextService] Qwen4 may read cold experts from storage. {placement.Reason}");
                    LoadQwen4Split(slot, path, [.. placement.Devices], placement.ContextTokens ?? PlannedContextTokens(request),
                        policy, request, placement, splitReservation, cancel);
                }
                else
                {
                    LoadSharded(slot, placement.DeviceKey, path, request, [.. placement.Devices], cancel,
                        placement, splitReservation);
                }
                if (!qwen4) slot.PlannedPlacement = placement;
                slot.PlacementRequested = request.Placement;
                return;
            }
        }
        // Ranking is complete before the slot and gate are chosen. Always build on that ordinal.
        string buildSelector = deviceKey;
        if (shardDevices.Length >= 2)
        {
            // SSM recurrent state has no per-layer-crossing story, so layer-split isn't offered for it — this
            // used to fall back with no signal at all that the rest of the device list was being ignored.
            // A request-level composite key ("cuda:2+cuda:3") additionally hits a real footgun below: plain
            // CreateBackendFor(deviceKey) naively splits on the FIRST colon, so it reads "2+cuda:3" as the
            // ordinal, fails to parse, and silently defaults to ordinal 0 — NOT shardDevices[0]. Resolve the
            // fallback device explicitly (first requested device for a composite key; unchanged otherwise, since
            // an engine-placement-driven deviceKey here is already a single valid device) and log THAT value,
            // so the warning always describes where the load actually lands.
            string fallbackDevice = deviceKey.Contains('+') ? shardDevices[0] : deviceKey;
            Logs.Warning($"[TextService] '{deviceKey}' requests a {shardDevices.Length}-way split, but "
                + $"'{architecture0}' is an SSM or looped (latent-recurrent) architecture — layer-split isn't supported for it. "
                + $"Loading on '{fallbackDevice}' only; the rest of the device list is ignored.");
            deviceKey = fallbackDevice;
            buildSelector = fallbackDevice;
        }
        IBackend backend = SingleDeviceBackend(slot, buildSelector);
        MemoryDevices.ValidateBackend(backend, policy);
        if (hybrid && (hybridPlan is null && deviceKey.StartsWith("vulkan:", StringComparison.Ordinal)
            || hybridPlan is not null && backend.Device.IsCuda
                && HybridKvChanged(hybridPlan, backend.SupportsF16KvCache, EngineKnobs.TextKvF16.Value)))
        {
            placement = hybridPlan = PlanPlacement(deviceKey, path, request, backend);
            if (!hybridPlan.Feasible) throw new HartsyInferenceException(hybridPlan.Reason);
            attempted = (hybridPlan.Mode == TextPlacementMode.Offload ? hybridPlan : null, false);
        }
        if (architecture0 == Inkling2Config.Architecture)
        {
            // Expert banks remain mapped. The generic dense model's all-F32 expansion estimate does not apply.
            // Avoid filling a small card with duplicate widened copies of the first routed experts.
            if (backend.Device.IsCuda && request.CacheWeightCasts is null && new FileInfo(path).Length > backend.FreeMemoryBytes())
                request = request with { CacheWeightCasts = false };
            ApplySingleDeviceCasts(slot, backend, request, placement);
            LoadInkling2(slot, path, backend);
            return;
        }
        ApplySingleDeviceCasts(slot, backend, request, placement);
        // A backend that cannot read quantized weights needs them dequantized on the way in. Asking the backend
        // what it supports rather than what class it is means Vulkan gets the right answer the moment it publishes
        // SupportsQuantized, instead of silently paying an F32 expansion forever because it is not CUDA.
        // A backend that reads only some block formats (Vulkan) loads widened except for those, which stay packed.
        IReadOnlySet<DType>? keepQuantized = backend.Capabilities.SupportsQuantized ? backend.Capabilities.QuantizedTypes : null;
        bool dequantize = !backend.Capabilities.SupportsQuantized || keepQuantized is not null;
        // Such a backend decodes from the packed blocks, so a widened copy would only serve prefill: make it per call.
        if (keepQuantized is not null) backend.CacheQuantizedWeightCasts = false;
        string architecture = architecture0;
        bool ssm = SsmLanguageModel.IsSsmArchitecture(architecture);
        // The SSM CPU route expands every quantized weight to F32, so its headroom is that expansion read from the header, not 2.5x the file.
        bool ssmCpuExpansion = ssm && !backend.Capabilities.SupportsQuantized;
        // The Qwen4 trunk keeps its quantized matrices packed on a CUDA device and its PLE table packed on the host, so it is not dequantized
        // on the way in: only the CPU route expands it, and that expansion is what the guard reads.
        if (placement?.Qwen4MappedRun is not null && EngineKnobs.Qwen4ExpertCacheMb.Value < 0)
            attempted = (placement, false);
        using MemoryReservation? reservation = placement is null ? null : ReserveSingle(placement, policy, backend, cancel);
        if (placement is not null)
        {
            if (placement.Mode == TextPlacementMode.Offload || placement.SkipProjectionFusion || placement.DeviceBudgetEstimated)
                Logs.Warning($"[TextService] {placement.Reason}");
        }
        else if (qwen4 && !ssmCpuExpansion) EnsureRamHeadroomForQwen4(path);
        else EnsureRamHeadroomFor(path, dequantizesEverything: (dequantize && keepQuantized is null) || (ssm && !ssmCpuExpansion), keepQuantized, expandQuantizedToF32: ssmCpuExpansion);
        if (LoopedLanguageModel.IsLoopedArchitecture(architecture))
        {
            LoadLooped(slot, deviceKey, path, request, backend, dequantize, keepQuantized);
            return;
        }
        if (ssm)
        {
            // A backend with no quantized multiply (the CPU) takes the F32 expansion; quantized backends keep the packed weights.
            // A device load preallocates each sequence's attention caches for the planned context; the CPU grows them as it goes.
            int reservedContext = qwen4 && !backend.Device.IsCpu ? placement?.ContextTokens ?? PlannedContextTokens(request) : 0;
            bool qwen4Resident = qwen4 && UsesResidentQwen4Experts(placement?.Mode, EngineKnobs.Qwen4ExpertCacheMb.Value, backend is CudaBackend);
            if (qwen4Resident)
            {
                attempted = (placement, true);
                slot.SsmModel = SsmLanguageModel.LoadQwen4Gguf(path, backend, Qwen4ResidentLoadOptions(reservedContext) with
                {
                    AllowDeviceEmbedding = placement?.AllowQwen4DeviceEmbedding ?? false,
                });
                attempted = default;
                Logs.Info("[TextService] Qwen4 load: resident weights, device-routed experts (no expert offload).");
            }
            else
            {
                slot.SsmModel = qwen4
                    ? SsmLanguageModel.LoadQwen4Gguf(path, backend, new Qwen4LoadOptions
                    {
                        ReservedContextTokens = reservedContext, ContextSetByUser = ContextSetByUser,
                        HostExpertMissesOnly = policy.ConstrainsVram || placement?.Qwen4MappedRun is not null,
                        ReadTablesOnDemand = placement?.Qwen4MappedRun is not null,
                    })
                    : SsmLanguageModel.Load(path, architecture, !backend.Capabilities.SupportsQuantized, backend,
                        packedGather: hybridPlan?.Hybrid is { EagerDecodeOnly: true, PackedGatherBytes: > 0 });
            }
            if (slot.SsmModel.Model is Qwen4SsmModel qwen4Model) Logs.Info($"[TextService] {qwen4Model.Trunk.DescribeContextReserve()}");
            if (hybridPlan is not null && !backend.Device.IsCpu && slot.SsmModel.Model is Qwen35Model trunk)
            {
                if (hybridPlan.Mode == TextPlacementMode.Offload)
                {
                    slot.CacheWeightCastsApplied = false;
                    slot.ExpertOffloads.Add(AttachPlannedExperts(backend, trunk, trunk.EnumerateWeightGroups(false), hybridPlan, cancel));
                }
                else
                {
                    attempted = (hybridPlan, false);
                    backend.PreloadWeightGroups(trunk.EnumerateWeightGroups());
                    attempted = default;
                }
            }
            slot.SsmPipeline = new SsmGenerationPipeline(slot.SsmModel.Model, slot.SsmModel.Tokenizer, backend,
                slot.SsmModel.Template, preload: hybridPlan is null)
            {
                EagerDecodeOnly = hybridPlan?.Hybrid?.EagerDecodeOnly == true,
            };
            // SSM has its own loader with no EnumerateWeights/redundant-split concept at all.
            slot.PreloadRedundantWeightSplitsApplied = null;
            // qwen35 ships a Qwen3-VL mmproj sidecar it loads now; qwen4exp's loads on the first image, so its placement is the text-only one.
            if (qwen4)
            {
                if (!qwen4Resident) AttachQwen4ExpertOffload(slot, backend, placement, cancel);
                MoeExpertOffload? towerOffload = slot.ExpertOffloads.Count > 0 ? slot.ExpertOffloads[^1] : null;
                AttachQwen4Tower(slot, path, [TowerDevice(backend, towerOffload)]);
            }
            else
            {
                LoadVisionInto(slot, path, ssmBackbone: true);
            }
            slot.PlannedPlacement = placement;
            slot.PlacementRequested = placement is null ? null : request.Placement;
            slot.LoadedPath = path;
            Logs.Info($"[TextService] Loaded GGUF SSM model '{Path.GetFileName(path)}' ({architecture}) on {deviceKey}."
                + (slot.VisionPath is not null ? $" + vision '{Path.GetFileName(slot.VisionPath)}'." : "."));
            return;
        }
        // The engine's on-disk quant is honored as-is; LowVramQuant here is the "keep quant compressed on-device"
        // toggle (any non-empty value enables it) — the loader takes a bool, not a target quant string.
        bool lowVram = !string.IsNullOrEmpty(request.LowVramQuant);
        if (placement?.SkipProjectionFusion == true && (!backend.Device.IsCpu
            || placement is not { Mode: TextPlacementMode.Cpu, CpuTransformer: not null }))
            throw new InvalidOperationException("Separate F32 projections require a profiled CPU placement.");
        slot.Model = GgufLanguageModel.LoadCore(path, lowVram, dequantize, keepQuantized,
            trackCpuExpertStacks: backend.Device.IsCpu && placement is { Mode: TextPlacementMode.Cpu, CpuTransformer: not null },
            skipProjectionFusion: placement?.SkipProjectionFusion == true,
            mappedCpuQ4K: backend.Device.IsCpu && placement?.CpuTransformer?.MappedQ4K == true);
        // Unconditional: PreloadWeights is a no-op on a backend with no device memory, and a backend that HAS
        // device memory wants its weights resident — gating on the class meant Vulkan re-uploaded every weight
        // over PCIe on every op.
        // includeRedundantSplits defaults true here (unlike LoadSharded below and PreloadDecodeWeights, which
        // always pass false) to preserve this path's long-standing behavior for every existing caller; a request
        // can opt out via PreloadRedundantWeightSplits — see its doc comment on TextRequest for the measured cost.
        bool preloadRedundantSplits = request.PreloadRedundantWeightSplits ?? true;
        if (placement?.Mode == TextPlacementMode.Offload)
        {
            MoeExpertOffload? transformerOffload = AttachExpertOffload(slot, backend, placement, preloadRedundantSplits, cancel);
            if (transformerOffload is not null)
            {
                slot.ExpertOffloads.Add(transformerOffload);
                if (placement.Transformer is not null && transformerOffload.CacheBase is CudaExpertCache cache)
                {
                    // Miss copies are lazy and optional. Do not let the CUDA auto cap exceed this placement's remaining room.
                    long cap = TransformerCopyBudget(placement, cache.HostCopyCapBytes);
                    cache.LimitHostCopies(cap);
                    placement = placement with { ExpertHostBudgetBytes = cap };
                }
            }
        }
        else
        {
            // Grouped so a MoE model's routed experts land in one device allocation per layer and projection instead of
            // one per expert, which the driver rounds up (18-62% on Qwen3-30B-A3B's experts).
            backend.PreloadWeightGroups(slot.Model.Transformer.EnumerateWeightGroups(preloadRedundantSplits));
        }
        slot.PreloadRedundantWeightSplitsApplied = preloadRedundantSplits;
        slot.AutomaticProjectionSplits = placement?.Mode == TextPlacementMode.Gpu && AllowsProjectionTrim(request);
        slot.Pipeline = new TextGenerationPipeline(slot.Model.Transformer, slot.Model.Tokenizer, backend, slot.Model.Template);
        slot.PlannedPlacement = placement;
        slot.PlacementRequested = placement is null ? null : request.Placement;
        slot.Scheduler = CreateGgufScheduler(slot, deviceKey, slot.Model, backend);
        slot.LoadedPath = path;
        LoadVisionInto(slot, path);
        Logs.Info($"[TextService] Loaded GGUF model '{Path.GetFileName(path)}' ({slot.Model.Architecture}) on {deviceKey}"
            + (slot.VisionPath is not null ? $" + vision '{Path.GetFileName(slot.VisionPath)}'." : "."));
    }

    /// <summary>Whether a load of <paramref name="path"/> keeps the model <paramref name="slot"/> holds. Every load path reloads by this rule, and the lease wait
    /// before a load uses it too (<see cref="ReplacesLoadedModel"/>), so the wait and the reload cannot disagree. A Hugging Face directory keeps only a host reference model
    /// loaded from it; a GGUF keeps any model loaded from it. Paths compare ordinally, since a case-only difference names another file on a case-sensitive filesystem.</summary>
    private static bool KeepsLoadedModel(TextDeviceSlot slot, string path, bool hfDirectory) =>
        slot.Scheduler is not { IsStopping: true } && TextDeviceSlot.SameModelPath(slot.LoadedPath, path)
        && (slot.MossVl is not null || slot.DeepseekOcr is not null || slot.Inkling2 is not null || (hfDirectory
            ? slot.HostReference is not null || slot.SsmModel is not null || slot.Model is not null
            : slot.Model is not null || slot.SsmModel is not null || slot.Looped is not null || slot.TpTransformer is not null || slot.HostReference is not null));

    /// <summary>Whether loading <paramref name="path"/> onto <paramref name="slot"/> frees the model it holds, decided as <see cref="LoadInto"/> decides it. A missing
    /// path frees nothing: the load refuses it first.</summary>
    private static bool ReplacesLoadedModel(TextDeviceSlot slot, string? path) =>
        !string.IsNullOrEmpty(path) && !KeepsLoadedModel(slot, path, hfDirectory: ProbeHfDirectory(path) is not null);

    /// <summary>The Hugging Face checkpoint at <paramref name="path"/>, or null when it is not such a directory (a GGUF file, say).</summary>
    private static HfCheckpointInfo? ProbeHfDirectory(string path) => Directory.Exists(path) ? HfCheckpointDirectory.TryProbe(path) : null;

    /// <summary>The slot serving <paramref name="device"/>, or null before anything ran there. For tests that hold a slot's lease as a running scheduled request does.</summary>
    internal TextDeviceSlot? SlotFor(string? device) => _slots.TryGetValue(NormalizeDeviceKey(device), out TextDeviceSlot? slot) ? slot : null;

    /// <summary>The slot for <paramref name="device"/>, created when absent: a test seam for the state an earlier load left on a slot.</summary>
    internal TextDeviceSlot EnsureSlot(string? device) => _slots.GetOrAdd(NormalizeDeviceKey(device), static _ => new TextDeviceSlot());

    /// <summary>The ordinals a generation on <paramref name="slot"/> gates: the devices its planned placement runs on when the
    /// planner split it, otherwise those its key names.</summary>
    private IEnumerable<int> GateOrdinalsFor(TextDeviceSlot slot, string deviceKey) =>
        slot.PlannedPlacement is { Devices.Count: > 1 } placement
            ? placement.Devices.Select(GateOrdinalFor)
            : GateOrdinalsFor(deviceKey);

    /// <summary>A replacement can retire a split on different devices from the incoming model. Gate both sets until
    /// the switch completes. DeviceGate acquires each ordinal only once.</summary>
    internal IEnumerable<int> LoadGateOrdinalsFor(TextDeviceSlot slot, string deviceKey, string? path, MemoryPolicy? policy)
    {
        if (path is null || KeepsLoadedModel(slot, path, hfDirectory: Directory.Exists(path)))
            return GateOrdinalsFor(slot, deviceKey);
        HashSet<int> ordinals = [.. IncomingGateOrdinalsFor(deviceKey, path, policy)];
        if (slot.PlannedPlacement is { Devices.Count: > 1 } previous)
            ordinals.UnionWith(previous.Devices.Select(GateOrdinalFor));
        // Failed splits can leave stage backends parked after the plan has been cleared.
        if (slot.Backend?.Device is { IsGpu: true } held) ordinals.Add(held.Ordinal);
        if (slot.ExtraStageBackends is { } stages)
        {
            foreach (IBackend stage in stages)
                if (stage.Device is { IsGpu: true } device) ordinals.Add(device.Ordinal);
        }
        return ordinals;
    }

    /// <summary>The placement planner may land on any allowed CUDA device, so gate them for the load.</summary>
    private IEnumerable<int> IncomingGateOrdinalsFor(string deviceKey, string path, MemoryPolicy? policy)
    {
        if (!PlacementApplies(deviceKey, path)) return GateOrdinalsFor(deviceKey);
        int primary = GateOrdinalFor(deviceKey);
        if (policy is { AllowsMultiGpu: false } or { Mode: "gpu" or "offload" }) return [primary];
        if (policy?.Devices is { } allowed) return allowed.Select(GateOrdinalFor).Append(primary).Distinct();
        int count;
        try
        {
            // The device count only: a full topology probe opens a context per device, which the plan does once already.
            count = CudaContext.GetDeviceCount();
        }
        catch (Exception ex)
        {
            // A driver failure surfaces from the planner, with its message, rather than from building the gate.
            Logs.Debug($"[TextService] Device count unavailable for the load gate: {ex.Message}");
            return GateOrdinalsFor(deviceKey);
        }
        return [primary, .. Enumerable.Range(0, count).Where(o => o != primary)];
    }

    /// <summary>Whether the placement planner decides this load: a GGUF on a single CUDA device key, with no layer split or
    /// tensor parallelism configured for it.</summary>
    private bool PlacementApplies(string deviceKey, string path) =>
        !deviceKey.Contains('+') && BackendFactory.Kind(deviceKey) == "cuda"
        && ResolveShardDevices(deviceKey).Length < 2 && _engine.Placement.TensorParallelDegree <= 1
        && IsGgufCheckpoint(path);

    /// <summary>Plans where the GGUF at <paramref name="path"/> runs, from its header and the devices' free memory now. The
    /// request's own device comes first; the other CUDA devices follow, most free memory first.</summary>
    internal static TextPlacement PlanPlacement(string deviceKey, string path, TextRequest request, IBackend? backend = null,
        long replaceable = 0, bool autoCandidate = false, bool? liveCudaF16 = null)
    {
        TextPlacement plan = TextPlacementProbe.PlanGguf(path, deviceKey, TextPlacementModes.Parse(request.Placement ?? EngineKnobs.TextPlacement.Value),
            PlannedContextTokens(request), request.PreloadRedundantWeightSplits ?? true, request, request.Memory ?? new MemoryPolicy(), backend,
            replaceable: replaceable, autoCandidate: autoCandidate, liveCudaF16: liveCudaF16);
        return ExpertOffloadSetup.CheckPrefetch(plan, request.Memory, autoCandidate) with
        {
            ReplaceableDeviceBytes = deviceKey == "cpu" ? 0 : replaceable,
            ReplaceableHostBytes = deviceKey == "cpu" ? replaceable : 0,
            AdmissionPolicy = request.Memory, AutoCandidates = request.AutoCandidates,
        };
    }

    private static long AdditionalReserve(MemoryPolicy memory) =>
        Math.Max(0, (memory.VramReserveBytes ?? 0) - TextPlacementPlanner.ReserveBytes);

    private static MemoryReservation ReserveSplit(TextPlacement plan, MemoryPolicy policy, CancellationToken cancel)
    {
        List<MemoryClaim> claims =
        [
            new("host", plan.HostRequiredBytes ?? 0, HostMemoryInfo.LoadRoomBytes()),
            new("commit", OperatingSystem.IsWindows() ? plan.CommitBytes : 0, HostMemoryInfo.AvailableCommitBytes()),
        ];
        foreach (TextDeviceBudget stage in plan.DeviceBudgets ?? [])
        {
            long? free = CudaTopology.ProbeDevice(BackendFactory.ParseOrdinal(stage.Device))?.FreeMemoryBytes;
            claims.Add(new MemoryClaim(stage.Device, checked(stage.RequiredBytes + (plan.Qwen4Stages is null ? AdditionalReserve(policy) : 0)), free));
        }
        return MemoryReservation.Acquire(claims, cancel);
    }

    internal static TextPlacement PlanFixedSplit(string path, TextRequest request, string[] devices, IReadOnlyList<float>? ratios,
        bool preview = false)
    {
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        if (TextPlacementModes.Parse(request.Placement) is TextPlacementMode.Gpu or TextPlacementMode.Offload)
            throw new ArgumentException("A composite selector requires a layer split.");
        string[] keys = devices.Select(BackendFactory.CanonicalDeviceKey).ToArray();
        foreach (string key in keys) MemoryDevices.RequireAllowed(key, policy);
        if (policy.SplitRatios is not null && policy.Devices?.SequenceEqual(keys) != true)
            throw new ArgumentException("The stage order must match the devices specified for the ratios.");
        MemoryPolicy effective = policy with { Devices = keys, SplitRatios = policy.SplitRatios ?? ratios?.ToArray() };
        TextPlacement plan = TextPlacementProbe.PlanGguf(path, keys[0], TextPlacementMode.Split, PlannedContextTokens(request),
            false, request, effective, requireAllDevices: true);
        return ExpertOffloadSetup.CheckPrefetch(plan, effective, autoCandidate: preview) with { AdmissionPolicy = effective };
    }

    private static long? AdmissionRoom(IBackend backend, TextPlacement plan)
    {
        if (backend.Device.IsCpu) return null;
        if (plan.Hybrid is null && plan.Transformer is null) return MemoryDeviceInventory.ConstrainFree(backend, backend.FreeMemoryBytes());
        DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
        return UsableDeviceBytes(usage with { FreeBytes = MemoryDeviceInventory.ConstrainFree(backend, usage.FreeBytes) });
    }

    internal static void CheckVulkanSwitch(TextPlacement plan, MemoryPolicy policy)
    {
        if (plan.Feasible) return;
        if (plan.TelemetryMissing || plan.HostRequiredBytes > policy.RamLimitBytes || plan.RequiredBytes > policy.VramLimitBytes)
            throw new HartsyInferenceException(plan.Reason);
    }

    private static long UnpricedReserve(TextPlacement plan, MemoryPolicy policy) =>
        plan.DeviceBudgets is [var stage] && stage.ReserveBytes > TextPlacementPlanner.ReserveBytes
            ? Math.Max(0, (policy.VramReserveBytes ?? 0) - stage.ReserveBytes) : AdditionalReserve(policy);

    private static MemoryReservation ReserveSingle(TextPlacement plan, MemoryPolicy policy, IBackend backend, CancellationToken cancel)
    {
        long? host = HostMemoryInfo.LoadRoomBytes(), commit = HostMemoryInfo.AvailableCommitBytes();
        if (plan.Qwen4MappedRun.HasValue && (!host.HasValue || (OperatingSystem.IsWindows() && !commit.HasValue)))
            throw new HartsyInferenceException("Cannot verify host RAM or commit for mapped Qwen4.");
        return MemoryReservation.Acquire([
            new MemoryClaim("host", plan.HostRequiredBytes ?? 0, host),
            new MemoryClaim("commit", OperatingSystem.IsWindows() ? plan.CommitBytes : 0, commit),
            new MemoryClaim(backend.DeviceKey, backend.Device.IsCpu ? 0 : checked(plan.RequiredBytes + UnpricedReserve(plan, policy)), AdmissionRoom(backend, plan)),
        ], cancel);
    }

    private static MoeExpertOffload AttachPlannedExperts(IBackend backend, IExpertOffloadTarget target,
        IEnumerable<IReadOnlyList<Tensor>> dense, TextPlacement plan, CancellationToken cancel)
    {
        if (plan.CpuExperts)
            return ExpertOffloadSetup.AttachPlanned(backend, target, dense, plan.ExpertBudgetBytes, "[TextService]", plan, cancel);
        ExpertOffloadSetup.PreloadDense(backend, dense, cancel);
        MoeExpertOffload offload = ExpertOffloadSetup.AttachDeviceOnly(backend, target, plan.ExpertBudgetBytes, "[TextService]");
        try
        {
            if (plan.ExpertHostBudgetBytes is long cap && offload.CacheBase is CudaExpertCache cache)
            {
                cache.HostCopyCapBytes = cap;
                cache.LimitHostCopies(cap);
            }
            cancel.ThrowIfCancellationRequested();
            return offload;
        }
        catch
        {
            try { offload.Dispose(); }
            catch (Exception cleanup) { Logs.Debug($"[TextService] Disposing failed expert load: {cleanup.Message}"); }
            throw;
        }
    }

    /// <summary>Whether the load's context is the user's <c>vram.textContextTokens</c> rather than planned from the loading request.</summary>
    private static bool ContextSetByUser => EngineKnobs.TextContextTokens.Value > 0;

    /// <summary>The most of a loading request's <c>max_tokens</c> that sizes the load's reserve. Every common client default (4,096 to 32,768)
    /// plans exactly as the request asks; past it, one request's reply limit would size what the whole load keeps for every later request.
    /// A longer reply still runs: its sequence gets caches of its own size when the devices have the room, or is refused by name.</summary>
    internal const int PlannedReplyAllowance = 32_768;

    /// <summary>Tokens the plan sizes the KV cache for: <c>vram.textContextTokens</c> when set; otherwise this request's prompt (about three
    /// characters a token) and its reply limit up to <see cref="PlannedReplyAllowance"/>, never less than
    /// <see cref="TextPlacementPlanner.MinContextTokens"/>, since the loaded model serves later, longer requests too.</summary>
    internal static int PlannedContextTokens(TextRequest request)
    {
        int set = EngineKnobs.TextContextTokens.Value;
        if (set > 0) return set;
        long chars = (request.SystemPrompt?.Length ?? 0) + request.Messages.Sum(static m => (long)(m.Content?.Length ?? 0));
        long tokens = (request.RawTokenIds?.Count ?? (chars / 3 + 64)) + Math.Clamp(request.MaxTokens, 0, PlannedReplyAllowance);
        return (int)Math.Clamp(tokens, TextPlacementPlanner.MinContextTokens, 1 << 20);
    }

    /// <summary>Every CUDA ordinal a load+generate on <paramref name="deviceKey"/> can touch: each stage device of a layer-split (request-level composite key or engine-placement <c>ShardDevices</c>), else the single device. Gating only the logits stage left the other stage devices open to same-device siblings; <see cref="DeviceGate.AcquireAllOrdinals"/> acquires ascending, so multi-gate stays deadlock-free.</summary>
    private IEnumerable<int> GateOrdinalsFor(string deviceKey)
    {
        string[] shard = ResolveShardDevices(deviceKey);
        if (shard.Length >= 2)
        {
            // A loader without a split executor can still run on the pinned primary, even if the
            // configured stage list omits it. DeviceGate deduplicates ordinals before acquiring them.
            if (!deviceKey.Contains('+')) yield return GateOrdinalFor(deviceKey);
            foreach (string device in shard)
            {
                yield return GateOrdinalFor(device);
            }
        }
        else
        {
            yield return GateOrdinalFor(deviceKey);
        }
    }

    /// <summary>The device ordinal <paramref name="deviceKey"/> gates on; -1 for CPU (ungated). For a composite layer-split key the LAST stage's device is returned — single-selector callers get that selector's own ordinal (multi-gate callers use <see cref="GateOrdinalsFor"/>).</summary>
    /// <remarks>Any device backend gates, not only CUDA: a second Vulkan generation on one card contends for the same
    /// VRAM as a second CUDA one.</remarks>
    private static int GateOrdinalFor(string deviceKey)
    {
        string last = deviceKey.Contains('+')
            ? deviceKey.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)[^1]
            : deviceKey;
        if (!BackendFactory.IsDeviceKind(BackendFactory.Kind(last)))
        {
            return -1;
        }
        return BackendFactory.ParseOrdinal(last);
    }

    /// <summary>The shard-device list in effect for <paramref name="deviceKey"/>: a request-level <c>"cuda:0+cuda:1"</c> composite wins; else the engine placement's <c>ShardDevices</c> applies to the primary slot; else empty (single-device).</summary>
    internal string[] ResolveShardDevices(string deviceKey)
    {
        if (deviceKey.Contains('+'))
        {
            return deviceKey.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        }
        if (_engine.Placement.ShardDevices.Count >= 2 && deviceKey == NormalizeDeviceKey(null))
        {
            return [.. _engine.Placement.ShardDevices];
        }
        return [];
    }

    /// <summary>Rejects a shard list containing a non-CUDA device. <see cref="LoadSharded"/> always loads the GGUF with <c>dequantizeToF32: false</c> (every CUDA backend handles quantized formats directly), so a CPU stage would receive quantized tensors a CPU backend can't compute on (CPU requires F32). No-op for fewer than 2 devices — single-device loads already pick <c>dequantizeToF32: isCpu</c> correctly.</summary>
    private static void ValidateShardDevices(string[] shardDevices)
    {
        if (shardDevices.Length < 2)
            return;
        foreach (string device in shardDevices)
        {
            if (!device.StartsWith("cuda", StringComparison.OrdinalIgnoreCase))
            {
                throw new HartsyInferenceException(
                    $"LLM layer-split sharding requires every stage to be a CUDA device — got '{device}' in "
                    + $"[{string.Join(", ", shardDevices)}]. A CPU stage isn't supported here: the sharded loader "
                    + "keeps GGUF tensors quantized for CUDA backends, and a CPU backend needs them dequantized "
                    + "to F32. Use a single CPU-only device (no '+') instead of mixing CPU into a shard list.");
            }
        }
    }

    /// <summary>Sets up expert offload for the model just loaded on <paramref name="slot"/> (see <see cref="ExpertOffloadSetup.Attach"/>);
    /// the slot records that weight casts are no longer cached on its backend.</summary>
    private static MoeExpertOffload AttachExpertOffload(TextDeviceSlot slot, IBackend backend, TextPlacement placement,
        bool preloadRedundantSplits, CancellationToken cancel)
    {
        GenericTransformer transformer = slot.Model!.Transformer;
        slot.CacheWeightCastsApplied = false;
        return AttachPlannedExperts(backend, transformer,
            transformer.EnumerateWeightGroups(preloadRedundantSplits, includeExperts: false), placement, cancel);
    }

    internal const long ExpertBudgetStepBytes = 256L << 20;

    /// <summary>Keep small caches intact and round larger ones down to a 256 MiB step for repeatable placement.</summary>
    internal static long StableExpertBudget(long bytes) =>
        bytes < ExpertBudgetStepBytes ? bytes : bytes - bytes % ExpertBudgetStepBytes;

    /// <summary>Whether a single-device qwen4exp load keeps every weight, routed experts included, resident on the device with no expert offload: the planner
    /// chose <see cref="TextPlacementMode.Gpu"/> (the whole model fits) on a CUDA device and <c>vram.qwen4ExpertCacheMb</c> is unset (negative). Without an offload the
    /// MoE layers route on the device and run the expert-indexed kernels. A null placement, <see cref="TextPlacementMode.Offload"/> and a fixed cache size keep the offload.</summary>
    internal static bool UsesResidentQwen4Experts(TextPlacementMode? mode, int fixedCacheMb, bool cuda) =>
        cuda && mode == TextPlacementMode.Gpu && fixedCacheMb < 0;

    /// <summary>The options of a single-device resident qwen4exp load: every weight resident and preloaded, the attention caches reserved for
    /// <paramref name="reservedContext"/>. Nothing for the image tower, which loads on the first image.</summary>
    internal static Qwen4LoadOptions Qwen4ResidentLoadOptions(int reservedContext) =>
        new() { ResidentWeights = true, PreloadExperts = true, ReservedContextTokens = reservedContext, ContextSetByUser = ContextSetByUser };

    /// <summary>The single-device qwen4exp expert cache size from the planner's or the trunk's live figure (<paramref name="plannedBytes"/>):
    /// <paramref name="fixedCacheMb"/> when the knob fixes it (0 or more), else the figure rounded down to 256 MiB; a one-byte host-only
    /// cache when nothing is left. The image tower takes no part: it loads on the first image (<see cref="Qwen4ImageTower"/>).</summary>
    internal static long Qwen4ExpertCacheBudget(long plannedBytes, int fixedCacheMb)
    {
        long budget = fixedCacheMb >= 0 ? (long)fixedCacheMb << 20 : StableExpertBudget(plannedBytes);
        return budget > 0 ? budget : HostOnlyExpertCacheBytes;
    }

    /// <summary>Records the qwen4exp model's Qwen3-VL sidecar, when there is one, as a tower that loads on the first image
    /// (<see cref="Qwen4ImageTower"/>) on one of <paramref name="devices"/> (stage 0 first). Nothing is read past the sidecar's header and
    /// nothing is placed now. Another projector leaves the model text-only, as <see cref="LoadVisionInto"/> does for the SSM backbone.</summary>
    private static void AttachQwen4Tower(TextDeviceSlot slot, string textPath, IReadOnlyList<Qwen4ImageTower.Device> devices)
    {
        string? mmproj = FindMmproj(textPath);
        if (mmproj is null) return;
        if (!IsQwen3Vl(mmproj))
        {
            Logs.Warning($"[TextService] '{Path.GetFileName(mmproj)}' is not a Qwen3-VL projector, which the Qwen4 trunk needs. Model stays text-only.");
            return;
        }
        List<Qwen4ImageTower.Device> distinct = [];
        foreach (Qwen4ImageTower.Device device in devices)
            if (!distinct.Exists(d => ReferenceEquals(d.Backend, device.Backend))) distinct.Add(device);
        slot.Qwen4Tower = new Qwen4ImageTower(mmproj, distinct);
        slot.VisionPath = mmproj;
    }

    /// <summary>A device for the image tower. With an expert offload, the tower recomputes that offload's miss host-copy cap whenever it changes the
    /// cache's budget.</summary>
    private static Qwen4ImageTower.Device TowerDevice(IBackend backend, MoeExpertOffload? offload) =>
        new(backend, offload, offload is null ? null : () => CudaMoeOffload.RefreshMissHostCopies(offload));

    /// <summary>Attaches the single-device expert offload a non-resident qwen4exp load needs on CUDA: the routed experts fill the VRAM the
    /// dense weights leave, and the rest run on the host from the mapped checkpoint. The budget is the planner's when it chose offload,
    /// else the trunk's live-free-VRAM figure. A CPU backend needs none — its experts are already host tensors.</summary>
    private static void AttachQwen4ExpertOffload(TextDeviceSlot slot, IBackend backend, TextPlacement? placement, CancellationToken cancel)
    {
        if (backend is not CudaBackend || slot.SsmModel?.Model is not Qwen4SsmModel qwen4Model) return;
        Logs.Info("[TextService] Qwen4 load: expert offload (dense weights resident, routed experts cached on the device with host fallback).");
        Qwen4Model trunk = qwen4Model.Trunk;
        long planned = placement?.Mode == TextPlacementMode.Offload ? placement.ExpertBudgetBytes : trunk.ExpertOffloadBudgetBytes();
        // vram.qwen4ExpertCacheMb fixes the size: the one read from free VRAM moves between loads, and the card/host split of experts with it.
        int fixedMb = EngineKnobs.Qwen4ExpertCacheMb.Value;
        if (fixedMb >= 0) Logs.Info($"[TextService] Qwen4 expert cache fixed at {fixedMb} MiB (vram.qwen4ExpertCacheMb).");
        long budget = Qwen4ExpertCacheBudget(planned, fixedMb);
        // No offload means MoeFeedForward would lazy-upload every routed expert and never release it — an out-of-memory mid-generation.
        // A one-byte cache holds nothing and runs every expert on the host instead.
        if (budget == HostOnlyExpertCacheBytes)
            Logs.Warning("[TextService] Qwen4 expert offload has no device memory for a cache; every routed expert runs on the host.");
        // LoadInto owns rollback of the unpublished trunk if attachment or seeding fails.
        MoeExpertOffload offload = ExpertOffloadSetup.AttachPlanned(backend, trunk,
            trunk.EnumerateStageDenseGroups(0, trunk.Config.NumLayers, last: true), budget, "[TextService] Qwen4",
            placement, cancel);
        slot.ExpertOffloads.Add(offload);
        slot.CacheWeightCastsApplied = false;
    }

    /// <summary>Disposes every backend a slot holds, the last stage's and the others'.</summary>
    /// <remarks>A previous load left this slot's backends alive (UnloadSlot keeps contexts for a same-config reload), but
    /// the shard path builds fresh stage backends and a single-device load after a split must not run on the split's last
    /// stage — anything kept would leak its CUDA context. A previous SHARDED load parks its non-last stages in
    /// ExtraStageBackends, so those are disposed too.</remarks>
    private static void DisposeStageBackends(TextDeviceSlot slot)
    {
        if (slot.ExtraStageBackends is not null)
        {
            foreach (IBackend stage in slot.ExtraStageBackends)
            {
                try { stage.Dispose(); }
                catch (Exception ex) { Logs.Debug($"[TextService] Disposing stage backend failed: {ex.Message}"); }
            }
            slot.ExtraStageBackends = null;
        }
        if (slot.Backend is not null)
        {
            try { slot.Backend.Dispose(); }
            catch (Exception ex) { Logs.Debug($"[TextService] Disposing slot backend failed: {ex.Message}"); }
            slot.Backend = null;
        }
    }

    /// <summary>Layer-split load: plans layer ranges across <paramref name="shardDevices"/> (explicit engine ratios win, else free-VRAM proportional), builds one backend per stage (slot-owned), and hands the placement to the pipeline. VRAM pooling — a model larger than any single card runs across them. The vision sidecar loads the same as the unsharded path (<see cref="LoadVisionInto"/>): both VLM generators (<see cref="MllamaGenerator"/>'s per-stage cross-attention-state peer copy, <see cref="MultimodalGenerator"/>'s plain staged embeds handoff) drive <see cref="GenericTransformer.ForwardEmbedsStaged"/> across the full placement rather than the single last-stage backend, so the split is preserved for image questions too. SSM never reaches here (layer-split isn't offered for recurrent architectures).</summary>
    private void LoadSharded(TextDeviceSlot slot, string deviceKey, string path, TextRequest request, string[] shardDevices,
        CancellationToken cancel, TextPlacement? selected = null, MemoryReservation? reservation = null)
    {
        DisposeStageBackends(slot);
        bool lowVram = !string.IsNullOrEmpty(request.LowVramQuant);
        GgufLanguageModel model = GgufLanguageModel.Load(path, lowVram, dequantizeToF32: false);
        slot.Model = model;
        int layers = model.Transformer.Config.NumLayers;
        long totalBytes = 0;
        foreach (Tensor t in model.Transformer.EnumerateWeights(includeRedundantSplits: false))
        {
            totalBytes += Tensor.ComputeByteSize(t.Shape, t.DType);
        }
        IReadOnlyList<float>? ratios = deviceKey.Contains('+') ? null : _engine.Placement.ShardRatios;
        IReadOnlyList<LlmStagePlan> plan = selected?.Stages ?? PlacementPlanner.LlmSplitPlan(
            shardDevices, ratios, layers, totalBytes / Math.Max(1, layers));

        LlmPlacement placement = OpenSplitStages(plan, layers, CreateBackendFor, selected, reservation, cancel, stages =>
        {
            ApplyCacheWeightCastsOverride(slot, request, stages.Select(s => s.Backend), selected?.Stages is not null);
            // Unprofiled explicit splits retain lazy residency. Only admitted splits preload grouped expert projections.
            if (selected is null) return;
            for (int s = 0; s < stages.Count; s++)
            {
                cancel.ThrowIfCancellationRequested();
                stages[s].Backend.PreloadWeightGroups(model.Transformer.EnumerateStageWeightGroups(stages[s].StartLayer,
                    stages[s].EndLayer, isFirstStage: s == 0, isLastStage: s == stages.Count - 1));
            }
        });
        slot.Placement = placement;
        slot.Backend = placement.LastBackend;
        slot.ExtraStageBackends = [.. placement.Stages.Select(s => s.Backend).Where(b => !ReferenceEquals(b, placement.LastBackend))];
        // The sharded preload never includes redundant weight splits.
        slot.PreloadRedundantWeightSplitsApplied = false;
        slot.Pipeline = new TextGenerationPipeline(model.Transformer, model.Tokenizer,
            placement.LastBackend, model.Template, placement);
        slot.LoadedPath = path;
        LoadVisionInto(slot, path);
        Logs.Info($"[TextService] Loaded GGUF model '{Path.GetFileName(path)}' ({model.Architecture}) "
            + $"layer-split across {string.Join(" + ", plan.Select(p => $"{p.Device}[{p.StartLayer},{p.EndLayer})"))}"
            + (slot.VisionPath is not null ? $" + vision '{Path.GetFileName(slot.VisionPath)}'." : "."));
    }

    /// <summary>Tensor-parallel load (<c>TensorParallelDegree</c> ≥ 2): every rank device gets a weight SHARD (column/row-split per layer, embed/head on rank 0) and the forward all-reduces at the two per-layer seams. Latency-oriented sibling of <see cref="LoadSharded"/> (which pools VRAM by layer range) — the two are mutually exclusive by validation. Vision sidecars are not supported under TP v1 (logged, not loaded).</summary>
    internal static void LoadTensorParallel(TextDeviceSlot slot, string path, TextRequest request, string[] rankDevices,
        Func<string, IBackend> open, Func<IReadOnlyList<IBackend>, ICollectiveComm> connect, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        DisposeStageBackends(slot);
        List<IBackend> backends = new(rankDevices.Length);
        ICollectiveComm? comm = null;
        TensorParallelTransformer? tp = null;
        GgufLanguageModel.TpCheckpoint checkpoint = GgufLanguageModel.LoadForTensorParallel(path, !string.IsNullOrEmpty(request.LowVramQuant));
        try
        {
            foreach (string device in rankDevices)
            {
                cancel.ThrowIfCancellationRequested();
                backends.Add(open(device));
            }
            cancel.ThrowIfCancellationRequested();
            ApplyCacheWeightCastsOverride(slot, request, backends);
            comm = connect(backends);
            tp = new(checkpoint.Config, new TpPlacement(backends, comm));
            cancel.ThrowIfCancellationRequested();
            tp.LoadWeights(checkpoint.Weights, "model");
            for (int rank = 0; rank < backends.Count; rank++)
            {
                cancel.ThrowIfCancellationRequested();
                backends[rank].PreloadWeights(tp.EnumerateRankWeights(rank));
            }
            cancel.ThrowIfCancellationRequested();
            List<IBackend> extras = [.. backends.Skip(1)];
            TextGenerationPipeline pipeline = new(tp, checkpoint.Tokenizer, backends[0], checkpoint.Template);
            if (FindMmproj(path) is not null)
            {
                Logs.Warning($"[TextService] '{Path.GetFileName(path)}' ships a vision sidecar — NOT loaded: "
                    + "vision is unsupported under tensor parallelism v1 (text-only).");
            }
            Logs.Info($"[TensorParallel] active degree={rankDevices.Length} devices=[{string.Join(", ", rankDevices)}] "
                + $"comm={comm.Transport} for '{Path.GetFileName(path)}' (column/row-split per layer, 2 all-reduces/layer).");
            cancel.ThrowIfCancellationRequested();

            // Publish only after every allocation and fallible callback, with the caller holding the slot lock.
            slot.TpCheckpoint = checkpoint;
            slot.TpTransformer = tp;
            slot.TpComm = comm;
            slot.Backend = backends[0];
            slot.ExtraStageBackends = extras;
            slot.Pipeline = pipeline;
            slot.PreloadRedundantWeightSplitsApplied = null;
            slot.LoadedPath = path;
        }
        catch
        {
            slot.CacheWeightCastsApplied = null;
            // Keep every host upload source alive until its rank has drained and released the device cache.
            Release(comm);
            foreach (IBackend backend in backends) DisposeFailedStage(backend);
            Release(tp);
            Release(checkpoint);
            throw;
        }

        static void Release(IDisposable? part)
        {
            try { part?.Dispose(); }
            catch (Exception error) { Logs.Debug($"[TextService] Disposing an incomplete TP load failed: {error.Message}"); }
        }
    }

    /// <summary>Pairs the loaded text model with a sidecar mmproj GGUF (if present) and loads the matching vision encoder: cross-attention <see cref="MllamaVisionEncoder"/> for Llama-3.2-Vision, else a splice encoder (Qwen2.5-VL vs SigLIP). A bad mmproj degrades to text-only rather than failing the load.</summary>
    /// <param name="ssmBackbone">The SSM backbone (Qwen3.5-VL) accepts only a Qwen3-VL tower; any other projector is refused here with a warning and the model stays text-only.</param>
    internal static void LoadVisionInto(TextDeviceSlot slot, string textPath, bool ssmBackbone = false)
    {
        string? mmproj = slot.Inkling2 is { } inkling
            ? FindMmproj(textPath, candidate => IsInklingProjector(candidate, inkling.Config.HiddenSize))
            : FindMmproj(textPath);
        if (mmproj is null)
            return;
        try
        {
            // slot.Model is null for the SSM backbone (Qwen3.5-VL) — guard the mllama probe accordingly.
            bool isMllama = slot.Model?.Architecture == "mllama" || (slot.Model?.Config.CrossAttnLayers.Count ?? 0) > 0;
            if (isMllama)
                slot.MllamaVision = MllamaVisionEncoder.Load(mmproj);
            else if (slot.Inkling2 is not null)
                slot.SpliceVision = Inkling2VisionEncoder.Load(mmproj);
            else if (slot.Model?.Architecture == "muse-glimmer")
                slot.SpliceVision = MuseGlimmerVisionEncoder.Load(mmproj);
            else if (IsQwen3Vl(mmproj))   // must precede IsQwen25Vl (which greedily matches any "qwen" projector).
                slot.SpliceVision = Qwen3VlEncoder.Load(mmproj);
            else if (ssmBackbone)
            {
                Logs.Warning($"[TextService] '{Path.GetFileName(mmproj)}' is not a Qwen3-VL projector, which the SSM backbone needs for the image grid. Model stays text-only.");
                return;
            }
            else if (IsLlavaNext(mmproj))
                slot.SpliceVision = LlavaNextEncoder.Load(mmproj);
            else
                slot.SpliceVision = IsQwen25Vl(mmproj) ? Qwen25VlEncoder.Load(mmproj) : SiglipVlmEncoder.Load(mmproj);
            slot.VisionPath = mmproj;
        }
        catch (Exception ex)
        {
            slot.SpliceVision = null;
            slot.MllamaVision = null;
            slot.VisionPath = null;
            Logs.Warning($"[TextService] Failed to load vision encoder '{Path.GetFileName(mmproj)}': {ex.Message}. Model stays text-only.");
        }
    }

    /// <inheritdoc/>
    public bool Unload(string? device = null)
    {
        if (!string.IsNullOrWhiteSpace(device))
        {
            return _slots.TryGetValue(NormalizeDeviceKey(device), out TextDeviceSlot? slot) && UnloadDeviceSlot(slot);
        }
        bool freed = false;
        foreach (TextDeviceSlot slot in _slots.Values)
        {
            freed |= UnloadDeviceSlot(slot);
        }
        return freed;
    }

    /// <inheritdoc/>
    public DeploymentUnloadOutcome UnloadDeployment(string deploymentId)
    {
        string deviceKey;
        lock (_deploymentsGate)
        {
            DeploymentRecord? record = _deployedList.Find(r => r.DeploymentId == deploymentId);
            if (record is null) return DeploymentUnloadOutcome.NotFound;
            deviceKey = record.DeviceKey;
        }
        if (!_slots.TryGetValue(deviceKey, out TextDeviceSlot? slot))
            return DeploymentUnloadOutcome.AlreadyGone;
        if (!slot.Lock.Wait(TimeSpan.FromSeconds(UnloadWaitSeconds)))
        {
            Logs.Warning($"[TextService] Unloading deployment '{deploymentId}' timed out waiting on an in-flight generation ({UnloadWaitSeconds}s); its model stays resident.");
            return DeploymentUnloadOutcome.TimedOut;
        }
        try
        {
            // Checked under the slot lock, so no load can replace the model between this check and the free.
            if (!HoldsDevice(deploymentId, slot))
                return DeploymentUnloadOutcome.AlreadyGone;
            // HoldsDevice already required a loaded model, so the slot has something to free: `freed` is not needed here.
            return TryFreeHeldSlot(slot, out _) ? DeploymentUnloadOutcome.Unloaded : DeploymentUnloadOutcome.TimedOut;
        }
        finally
        {
            slot.Lock.Release();
        }
    }

    /// <summary>Whether deployment <paramref name="deploymentId"/> still holds <paramref name="slot"/>: it is Ready or Degraded, it is on that slot, and the slot holds the
    /// model it loaded. Caller holds the slot's lock.</summary>
    private bool HoldsDevice(string deploymentId, TextDeviceSlot slot)
    {
        lock (_deploymentsGate)
        {
            DeploymentRecord? record = _deployedList.Find(r => r.DeploymentId == deploymentId);
            return record is { State: DeploymentState.Ready or DeploymentState.Degraded }
                && _slots.TryGetValue(record.DeviceKey, out TextDeviceSlot? held) && ReferenceEquals(held, slot)
                && TextDeviceSlot.SameModelPath(slot.LoadedPath, record.Spec.LocalPath);
        }
    }

    /// <summary>Takes the slot's generation lock so the release cannot race an in-flight request, then frees the model AND the slot's backend — <see cref="UnloadSlot"/> alone deliberately keeps the device context alive for the next load, which is not enough when the host is reclaiming memory.</summary>
    private bool UnloadDeviceSlot(TextDeviceSlot slot)
    {
        if (!slot.Lock.Wait(TimeSpan.FromSeconds(UnloadWaitSeconds)))
        {
            Logs.Warning($"[TextService] Unload timed out waiting on an in-flight generation ({UnloadWaitSeconds}s) — "
                + $"'{slot.LoadedPath}' stays resident.");
            return false;
        }
        try
        {
            return TryFreeHeldSlot(slot, out bool freed) && freed;
        }
        finally
        {
            slot.Lock.Release();
        }
    }

    /// <summary>Frees the model and backend of <paramref name="slot"/>, whose lock the caller holds. Returns false when the scheduled requests on it did not finish in
    /// time: the model then stays resident and its scheduler takes requests again. <paramref name="freed"/> says whether anything was resident to free.</summary>
    private bool TryFreeHeldSlot(TextDeviceSlot slot, out bool freed)
    {
        freed = false;
        // Draining: the scheduler takes no more work and fails what is waiting; the requests it is decoding run on to their end below.
        slot.Scheduler?.CancelQueued();
        // Scheduled requests run without the slot lock: let them finish before the model they run on is freed.
        if (!slot.WaitForLeases(UnloadLeaseWait))
        {
            // The model stays resident and keeps serving, so its scheduler takes requests again.
            slot.Scheduler?.ResumeAdmission();
            Logs.Warning($"[TextService] Unload timed out waiting on scheduled requests ({UnloadLeaseWait.TotalSeconds:0.#}s) - "
                + $"'{slot.LoadedPath}' stays resident.");
            return false;
        }
        if (slot.Scheduler?.TryStop() == false)
        {
            Logs.Warning($"[TextService] The scheduler is stopping. '{slot.LoadedPath}' stays resident until unload is retried.");
            return false;
        }
        freed = UnloadSlot(slot, reclaim: true);
        if (slot.ExtraStageBackends is not null)
        {
            foreach (IBackend stage in slot.ExtraStageBackends)
            {
                try { stage.Dispose(); }
                catch (Exception ex) { Logs.Debug($"[TextService] Stage backend dispose on unload failed: {ex.Message}"); }
            }
            slot.ExtraStageBackends = null;
            freed = true;
        }
        if (slot.Backend is not null)
        {
            try { slot.Backend.Dispose(); }
            catch (Exception ex) { Logs.Debug($"[TextService] Backend dispose on unload failed: {ex.Message}"); }
            slot.Backend = null;
            freed = true;
        }
        return true;
    }

    /// <inheritdoc/>
    /// <remarks>FreeMemory reuses this service. A timed-out slot is still serving, and even a successfully
    /// unloaded slot can already have a waiter on its lock. Keep one lock per device across releases.</remarks>
    public void Dispose() => Unload();

    /// <summary>A fresh prefix-cache store sized from the <c>vram.prefixCache*</c> knobs, for a slot's first request that opts in.</summary>
    private static RetainedSequenceStore NewPrefixCacheStore() =>
        new(EngineKnobs.PrefixCacheMaxEntries.Value, EngineKnobs.PrefixCacheMaxBytes.Value);

    /// <summary>One line on where a model's routed experts have run under offload, for logs.</summary>
    internal static string DescribeOffload(MoeExpertOffload offload)
    {
        MoeOffloadStats stats = offload.Stats;
        ExpertCacheStats cache = offload.CacheBase.Stats;
        return $"{stats.ResidentShare:P1} of routed rows from the GPU cache, {stats.DeviceShare:P1} on the GPU including streamed "
            + $"({stats.ResidentRows} resident, {stats.StreamedRows} streamed, "
            + $"{stats.HostRows} on the CPU); {stats.Admitted} experts admitted; cache {ByteFormat.GbF1(cache.ResidentBytes)} of "
            + $"{ByteFormat.GbF1(cache.BudgetBytes)} ({cache.ResidentExperts} experts)"
            + (stats.GroupedDeclines > 0 ? $"; {stats.GroupedDeclines} prefill batches ran the host-routed loop for want of device memory." : ".");
    }

    /// <summary>Logs once per slot when a request asks for a different placement than the loaded model was given; the
    /// placement is decided at load, so it applies from the next load.</summary>
    /// <remarks>Only a model with a recorded placement has one to compare against: the planner's, or a qwen4exp split's own. A model loaded another way (an SSM, an
    /// other explicit split key, a non-GGUF checkpoint) has none, so a requested placement is not compared to it.</remarks>
    private static void LogPlacementMismatch(TextDeviceSlot slot, string deviceKey, string? requested)
    {
        if (slot.PlannedPlacement is not { } loaded || string.IsNullOrWhiteSpace(requested)) return;
        TextPlacementMode want = TextPlacementModes.Parse(requested);
        if (want == TextPlacementMode.Auto || want == loaded.Mode || !slot.LoggedSettingMismatches.Add("Placement")) return;
        Logs.Warning($"[TextService] '{deviceKey}' asks for placement {want}, but the loaded model was placed as {loaded.Mode} "
            + $"({loaded.DeviceKey}). Placement is decided at load; unload the model to apply it.");
    }

    /// <summary>Logs once per slot (debug level) when a request explicitly asks for a load-time-only setting
    /// (<see cref="TextRequest.CacheWeightCasts"/>, <see cref="TextRequest.PreloadRedundantWeightSplits"/>) that
    /// differs from what is actually in force on an ALREADY-loaded slot — e.g. a non-voice caller loaded this
    /// device's slot first with the default, so a later voice request's VRAM-saving override is silently a no-op
    /// without a reload. <paramref name="requested"/> null means the caller didn't ask, so there is nothing to
    /// compare (no mismatch is possible by leaving it to the slot's existing setting). "Once" via
    /// <see cref="TextDeviceSlot.LoggedSettingMismatches"/> — otherwise every turn of a long voice call would
    /// repeat the identical line.</summary>
    private static void LogLoadTimeSettingMismatch(TextDeviceSlot slot, string deviceKey, string settingName, bool? requested, bool? applied)
    {
        if (requested is { } value && applied is { } inForce && value != inForce && slot.LoggedSettingMismatches.Add(settingName))
        {
            Logs.Debug($"[TextService] '{settingName}' requested {value} for the already-loaded slot on "
                + $"{deviceKey}, but {inForce} has been in force since that slot's backend was created — "
                + "takes effect only on the next load; reload the slot (or restart on this device) to apply it.");
        }
    }

    /// <summary>Vulkan requires a live backend to plan. Apply its result after probing, just like
    /// placements resolved before backend creation. A previous load's setting cannot override this plan.</summary>
    internal static void ApplySingleDeviceCasts(TextDeviceSlot slot, IBackend backend, TextRequest request, TextPlacement? placement)
    {
        if (placement?.CacheWeightCasts is bool retain)
        {
            if (!retain && request.CacheWeightCasts is null && backend.CacheWeightCasts)
                Logs.Warning($"[TextService] {placement.Reason}");
            request = request with { CacheWeightCasts = retain };
        }
        ApplyCacheWeightCastsOverride(slot, request, [backend], placement?.CacheWeightCasts.HasValue == true);
    }

    /// <summary>Applies <see cref="TextRequest.CacheWeightCasts"/> to every backend just created for a slot (a
    /// no-op when the request leaves it null — the backend's own default stands), and records the resulting
    /// effective value on <paramref name="slot"/> for <see cref="LoadInto"/>'s later-request mismatch check.</summary>
    private static void ApplyCacheWeightCastsOverride(TextDeviceSlot slot, TextRequest request, IEnumerable<IBackend> backends,
        bool planned = false, long? stageReserve = null)
    {
        List<IBackend> list = [.. backends];
        foreach (IBackend backend in list)
        {
            if (request.CacheWeightCasts is { } value) backend.CacheWeightCasts = value;
            // Leave half this stage's reserve for other kernels, contexts and allocator overhead.
            if (backend is CudaBackend cuda)
                cuda.GroupedExpertScratchLimitBytes = planned ? (stageReserve ?? TextPlacementPlanner.ReserveBytes) / 2 : long.MaxValue;
        }
        slot.CacheWeightCastsApplied = list.Count > 0 ? list[0].CacheWeightCasts : null;
    }

    /// <inheritdoc/>
    public async Task TrimMemoryPool(string? device = null)
    {
        IEnumerable<TextDeviceSlot> targets = string.IsNullOrWhiteSpace(device)
            ? _slots.Values
            : _slots.TryGetValue(NormalizeDeviceKey(device), out TextDeviceSlot? found) ? [found] : [];
        foreach (TextDeviceSlot slot in targets)
        {
            // Best-effort and non-blocking: a slot mid-generation is skipped rather than waited on, since this is
            // background hygiene (pool slack an idle point returns to the driver), never something a live request
            // should queue behind.
            if (!await slot.Lock.WaitAsync(0).ConfigureAwait(false))
            {
                continue;
            }
            try
            {
                // A scheduler takes its lease under this lock and runs without it. Check only after acquiring it.
                if (slot.HasLeases) continue;
                slot.Backend?.TrimMemoryPool();
                if (slot.ExtraStageBackends is not null)
                {
                    foreach (IBackend stage in slot.ExtraStageBackends)
                    {
                        stage.TrimMemoryPool();
                    }
                }
            }
            catch (Exception ex)
            {
                Logs.Debug($"[TextService] TrimMemoryPool failed on a slot: {ex.Message}");
            }
            finally
            {
                slot.Lock.Release();
            }
        }
    }

    /// <summary>Frees the slot's loaded model, keeping its backend/device alive, and records the deployments it served as Unloaded. Caller holds
    /// <c>slot.Lock</c>. Returns whether a model was actually resident. With <paramref name="reclaim"/> (an explicit unload, or a model switch
    /// whose next load is checked against free RAM) the freed memory also goes back to the OS (<see cref="CollectReleased"/>); a failed load
    /// collects only.</summary>
    private bool UnloadSlot(TextDeviceSlot slot, bool reclaim = false)
    {
        if (!ReleaseSlotModel(slot)) return false;
        // Collected here, after the frame that released the model has returned: a temporary there can still hold it, and a collection
        // inside that frame keeps every managed weight array alive.
        CollectReleased(reclaim);
        return true;
    }

    /// <summary>Collects after a model's release, from a frame that no longer references it. With <paramref name="reclaim"/> the last
    /// collection is aggressive, so a server GC (an ASP.NET Core host) decommits the freed regions, and glibc's arenas are trimmed of the
    /// pages they keep after the native buffers are freed; without both, the process keeps GBs after an unload and the next load's RAM check
    /// refuses it. Every model gets it, whatever its size: its host memory is spread over managed arrays, native buffers, mappings and
    /// page-locked copies, and the pause is small beside the load that follows (UnloadCollectionPauseBenchmark).</summary>
    private static void CollectReleased(bool reclaim)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        if (!reclaim)
        {
            GC.Collect();
            return;
        }
        long started = Stopwatch.GetTimestamp();
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        double collectMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        HostMemory.TrimAndLog("text model unload");
        Logs.Info($"[TextService] Unload returned the freed host memory: aggressive collection {collectMs:F0} ms, with the arena trim "
            + $"{Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} ms.");
    }

    /// <summary>The release half of <see cref="UnloadSlot"/>: disposes what the slot holds and records the deployments it served.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    private bool ReleaseSlotModel(TextDeviceSlot slot)
    {
        // A scheduled request runs on the scheduler without the slot lock. Every caller that frees a model drains those first
        // (see PrepareSlot, UnloadDeviceSlot and RunPipeline), so one still running here is a bug, not a wait.
        if (slot.HasLeases)
            throw new HartsyInferenceException($"Scheduled requests are still running on '{slot.LoadedPath}'; retry once they finish.");
        // Stopped before the model it drives is freed: its loop must not touch a freed model.
        if (slot.Scheduler?.TryStop() == false)
            throw new HartsyInferenceException(slot.SchedulerBusy);
        // Keep the closed worker visible to readiness probes until the deployment is retired.
        slot.SchedulerPool?.Dispose();
        slot.SchedulerPool = null;
        // Disposed BEFORE FreeAllDeviceMemory below: a retained entry's KV Tensors reference this backend's
        // device allocations directly, and FreeAllDeviceMemory resets the backend's allocator wholesale — a
        // Tensor.Dispose() call after that would free an already-invalidated pointer.
        if (slot.PrefixCache is not null)
        {
            slot.PrefixCache.Dispose();
            slot.PrefixCache = null;
        }
        slot.SpliceVision?.Dispose();
        slot.SpliceVision = null;
        // Frees the tower's device copies while its backend is still alive.
        slot.Qwen4Tower?.Dispose();
        slot.Qwen4Tower = null;
        slot.MllamaVision?.Dispose();
        slot.MllamaVision = null;
        slot.VisionPath = null;
        // The expert caches free their experts on the backends' streams, so they go before the backends' memory does.
        foreach (MoeExpertOffload offload in slot.ExpertOffloads)
        {
            Logs.Info($"[TextService] Expert offload on '{slot.LoadedPath}': {DescribeOffload(offload)}");
            try { offload.Dispose(); }
            catch (Exception ex) { Logs.Debug($"[TextService] Disposing the expert offload failed: {ex.Message}"); }
        }
        slot.ExpertOffloads.Clear();
        if (slot.Model is not null || slot.SsmModel is not null || slot.Looped is not null || slot.Inkling2 is not null
            || slot.TpTransformer is not null || slot.HostReference is not null
            || slot.MossVl is not null || slot.DeepseekOcr is not null)
        {
            if (slot.Backend is not null)
            {
                try { slot.Backend.FreeAllDeviceMemory(); }
                catch (Exception ex) { Logs.Debug($"[TextService] FreeAllDeviceMemory failed: {ex.Message}"); }
            }
            if (slot.ExtraStageBackends is not null)
            {
                foreach (IBackend stage in slot.ExtraStageBackends)
                {
                    try { stage.FreeAllDeviceMemory(); }
                    catch (Exception ex) { Logs.Debug($"[TextService] Stage FreeAllDeviceMemory failed: {ex.Message}"); }
                }
            }
        }
        slot.Placement = null;
        slot.Pipeline = null;
        slot.TpTransformer?.Dispose();
        slot.TpTransformer = null;
        slot.TpComm?.Dispose();
        slot.TpComm = null;
        slot.TpCheckpoint?.Dispose();
        slot.TpCheckpoint = null;
        ReleaseCpuWeights(slot);
        slot.Model?.Dispose();
        slot.Model = null;
        slot.Looped?.Dispose();
        slot.Looped = null;
        slot.Inkling2?.Dispose();
        slot.Inkling2 = null;
        slot.HostReference?.Dispose();
        slot.HostReference = null;
        slot.MossVl?.Dispose();
        slot.MossVl = null;
        slot.DeepseekOcr?.Dispose();
        slot.DeepseekOcr = null;
        slot.ResidencyPlan = null;
        slot.PlannedPlacement = null;
        slot.PlacementRequested = null;
        slot.SsmPipeline = null;
        slot.SsmModel?.Dispose();
        slot.SsmModel = null;
        slot.CacheWeightCastsApplied = null;
        slot.PreloadRedundantWeightSplitsApplied = null;
        slot.AutomaticProjectionSplits = false;
        slot.LoggedSettingMismatches.Clear();
        bool hadModel = slot.LoadedPath is not null;
        slot.LoadedPath = null;
        slot.KeepUntilUnload = false;
        // Every path that frees a model comes here (an unload, a reload, AlwaysFreeMemory), so the deployments it served are recorded once, here.
        if (hadModel)
            RetireDeploymentsOn(slot);
        slot.Scheduler = null;
        return hadModel;
    }

    /// <summary>Refuses to load when there isn't enough free host RAM to survive the load, so a big model fails with a clear error instead of OOM-killing the process. A load that dequantizes everything needs <see cref="RamHeadroomMultiplier"/> times the file; one that keeps supported quants compressed needs <see cref="QuantizedResidentHeadroomMultiplier"/> times the file plus the F32 size of any quantized tensor it still has to expand. No-op when <c>/proc/meminfo</c> is absent.</summary>
    private static void EnsureRamHeadroomFor(string path, bool dequantizesEverything, IReadOnlySet<DType>? keepQuantized = null, bool expandQuantizedToF32 = false)
    {
        long availableKb = ReadAvailableMemoryKb();
        if (availableKb < 0)
            return;
        long fileBytes;
        try { fileBytes = LinkedFileLength.Of(path); }
        catch (Exception ex) { Logs.Debug($"[TextService] Could not stat '{path}': {ex.Message}"); return; }
        double availableBytes = availableKb * 1024.0;
        double requiredBytes;
        double expandedBytes;
        if (expandQuantizedToF32)
        {
            using GgufLoader probe = new GgufLoader();
            probe.Load(path);
            requiredBytes = ExpandedF32RequiredBytes(probe.Descriptors.Values, fileBytes);
            expandedBytes = requiredBytes - fileBytes;
        }
        else
        {
            requiredBytes = RequiredHostRamBytes(path, fileBytes, dequantizesEverything, out expandedBytes, keepQuantized);
        }
        RequireHostRam(availableBytes, requiredBytes, fileBytes, expandedBytes, path, dequantizesEverything, expandQuantizedToF32);
    }

    /// <summary>Mapped trunk weights across all shards plus the larger of conversion and assembled storage. The token and PLE tables
    /// decode by row. A descriptor-only estimate without the GGUF metadata retains the older conservative embedding allowance.</summary>
    internal static double Qwen4HostRamBytes(IEnumerable<GgufTensorDescriptor> tensors, out double packedBytes, out double expandedBytes,
        GgufMetadata? metadata = null)
    {
        Qwen4TensorLayout layout = Qwen4TensorLayout.FromMetadata(metadata);
        packedBytes = 0;
        long converted = 0, parameters = 0, temporary = 0;
        foreach (GgufTensorDescriptor tensor in tensors)
        {
            packedBytes += Tensor.ComputeByteSize(tensor.Shape, tensor.DType);
            Qwen4TensorStorage storage = layout.Measure(tensor);
            converted = checked(converted + storage.Converted);
            parameters = checked(parameters + storage.Parameters);
            temporary = Math.Max(temporary, storage.Temporary);
            if (metadata is null && tensor.Name == "token_embd.weight" && tensor.DType != DType.F32)
                converted = checked(converted + tensor.Shape.ElementCount * sizeof(float));
        }
        expandedBytes = checked(converted + Math.Max(parameters, temporary));
        return packedBytes * QuantizedResidentHeadroomMultiplier + expandedBytes;
    }

    /// <summary>The tensors a qwen4exp load reads: the file's, without a bundled draft (MTP) block's.</summary>
    internal static IEnumerable<GgufTensorDescriptor> Qwen4TrunkDescriptors(IEnumerable<GgufTensorDescriptor> tensors, int trunkLayers) =>
        tensors.Where(d => !Qwen4MtpLayout.IsDraftTensor(d.Name, trunkLayers));

    /// <summary>Refuses a qwen4exp CUDA load that would not fit the host's free RAM (<see cref="Qwen4HostRamBytes"/>). The packed size is summed across
    /// every shard, so the message reports the whole checkpoint rather than the first shard alone.</summary>
    private static void EnsureRamHeadroomForQwen4(string path)
    {
        using GgufLoader header = new();
        header.Load(path);
        EnsureRamHeadroomForQwen4(Qwen4TrunkDescriptors(header.Descriptors.Values, Qwen4MtpLayout.TrunkLayers(header.Metadata)), path, header.Metadata);
    }

    /// <summary><see cref="EnsureRamHeadroomForQwen4(string)"/> over an already-read header, so a caller that parsed one does not read it twice.</summary>
    private static void EnsureRamHeadroomForQwen4(IEnumerable<GgufTensorDescriptor> tensors, string path, GgufMetadata metadata)
    {
        long availableKb = ReadAvailableMemoryKb();
        if (availableKb < 0) return;
        long required = checked((long)Math.Ceiling(Qwen4HostRamBytes(tensors, out _, out double expanded, metadata)));
        long available = checked(availableKb * 1024);
        if (required > available)
            throw new HartsyInferenceException($"Qwen4 load of '{Path.GetFileName(path)}' needs {MemoryReservation.Size(required)} host RAM "
                + $"including {MemoryReservation.Size((long)expanded)} for conversions and retained copies. "
                + $"{MemoryReservation.Size(available)} available. Free {MemoryReservation.Size(required - available)}.");
    }

    /// <summary>The host bytes of an SSM load that expands every quantized weight to F32 on the CPU: the packed file, which stays mapped, plus each
    /// quantized tensor at four bytes per element (the F32 copy). Read from the header, so the refusal uses the real size, not a multiple of the file.</summary>
    internal static double ExpandedF32RequiredBytes(IEnumerable<GgufTensorDescriptor> tensors, long fileBytes)
    {
        double expanded = 0;
        foreach (GgufTensorDescriptor tensor in tensors)
            if (tensor.DType.IsQuantized) expanded += tensor.Shape.ElementCount * 4.0;
        return fileBytes + expanded;
    }

    /// <summary>Refuses a load whose required host RAM exceeds the free RAM; the message names the route that set the requirement.</summary>
    internal static void RequireHostRam(double availableBytes, double requiredBytes, long fileBytes, double expandedBytes, string path,
        bool dequantizesEverything, bool expandQuantizedToF32)
    {
        if (availableBytes < requiredBytes)
        {
            throw new HartsyInferenceException(
                $"Not enough free host RAM to safely load '{Path.GetFileName(path)}' ({fileBytes / 1024.0 / 1024 / 1024:0.0} GB file): "
                + $"{availableBytes / 1024 / 1024 / 1024:0.0} GB free, need ~{requiredBytes / 1024 / 1024 / 1024:0.0} GB headroom"
                + (expandQuantizedToF32
                    ? $" (the file plus {expandedBytes / 1024 / 1024 / 1024:0.0} GB of quantized tensors expanded to F32 for the CPU). "
                    : dequantizesEverything
                        ? $" ({RamHeadroomMultiplier}x the file for dequantization). "
                        : $" ({QuantizedResidentHeadroomMultiplier}x the file plus {expandedBytes / 1024 / 1024 / 1024:0.0} GB of tensors expanded to F32). ")
                + $"Free RAM is read as {HostMemoryInfo.LoadRoomSource}. "
                + "Free RAM or use a smaller quant, then retry — loading anyway risks crashing the whole process.");
        }
    }

    /// <summary>Free host RAM a GGUF load needs: <see cref="RamHeadroomMultiplier"/> times the file when everything is dequantized, else
    /// <see cref="QuantizedResidentHeadroomMultiplier"/> times the file plus the F32 size of the tensors still expanded (read from the header).</summary>
    /// <remarks><paramref name="keepQuantized"/> is the backend's own keep set (<see cref="BackendCapabilities.QuantizedTypes"/>):
    /// every other quantized format, and every half-float tensor, is widened to F32 on such a load.</remarks>
    internal static double RequiredHostRamBytes(string path, long fileBytes, bool dequantizesEverything, out double expandedBytes,
        IReadOnlySet<DType>? keepQuantized = null)
    {
        expandedBytes = 0;
        if (dequantizesEverything)
            return fileBytes * RamHeadroomMultiplier;
        using GgufLoader probe = new GgufLoader();
        probe.Load(path);
        expandedBytes = DequantizedHostBytes(probe.Descriptors.Values, keepQuantized);
        return fileBytes * QuantizedResidentHeadroomMultiplier + expandedBytes;
    }

    /// <summary>Host bytes of F32 copies the load builds even for a quantized-capable backend: every quantized tensor it cannot keep compressed,
    /// plus the token and per-layer embedding tables, which <c>GenericTransformer.LoadWeights</c> always widens.</summary>
    internal static double DequantizedHostBytes(IEnumerable<GgufTensorDescriptor> tensors, IReadOnlySet<DType>? keepQuantized = null)
    {
        double bytes = 0;
        foreach (GgufTensorDescriptor tensor in tensors)
        {
            bool widenedEmbedding = tensor.Name is "token_embd.weight" or "per_layer_token_embd.weight";
            bool expanded = keepQuantized is null
                ? tensor.DType.IsQuantized && !GgufLanguageModel.KeepsQuantizedOnGpu(tensor.DType.Name)
                : tensor.DType.IsQuantized ? !keepQuantized.Contains(tensor.DType) : tensor.DType.IsFloatingPoint;
            if ((expanded || widenedEmbedding) && tensor.DType != DType.F32)
                bytes += tensor.Shape.ElementCount * 4.0;
        }
        return bytes;
    }

    /// <summary>Free host memory in KiB (<see cref="HostMemoryInfo.LoadRoomBytes"/>: on Linux the smaller of MemAvailable and the cgroup's limit less its anonymous memory, so the model file's page cache is not counted),
    /// or -1 when unknown. Zero is a known, exhausted budget (a full cgroup), so callers refuse on it rather than skip their check.</summary>
    private static long ReadAvailableMemoryKb()
        => HostMemoryInfo.LoadRoomBytes() is { } bytes ? bytes / 1024 : -1;

    /// <summary>The text loader accepts GGUF by content. Keep the usual filename fast path and its
    /// corrupt-header diagnostics, and inspect the magic for explicit paths with other names.</summary>
    internal static bool IsGgufCheckpoint(string path) =>
        path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? File.Exists(path)
        : !string.IsNullOrWhiteSpace(path) && CheckpointSource.TrySniff(path, out Core.Models.ModelFormat format)
            && format == Core.Models.ModelFormat.Gguf;

    /// <summary>Cheap <c>general.architecture</c> read (metadata only) to route a GGUF to the transformer or SSM loader.</summary>
    internal static string PeekArchitecture(string path)
    {
        using GgufLoader probe = new GgufLoader();
        probe.Load(path, reuseHeaders: true);
        return probe.Metadata.GetString("general.architecture") ?? "";
    }

    /// <summary>What the model at <paramref name="localPath"/> takes besides text, from its file or folder alone (nothing is loaded and
    /// no device is touched). A GGUF is read by its header; a Hugging Face checkpoint folder by its <c>config.json</c>. A MOSS-VL
    /// model (<c>moss_vl</c>) takes images, video and live sessions with no sidecar; any other GGUF takes images when a sidecar
    /// <c>mmproj</c> sits beside it (<see cref="FindMmproj"/>), a Qwen3-VL one for an SSM backbone. A Kimi K3.1 folder takes images when its vision tower checks out from its files
    /// (<see cref="KimiVisionInput.RefusalFromFiles"/>). Native Mistral 5 uses its params and validated weight headers.
    /// A missing, unreadable or unknown path is
    /// <see cref="TextInputCapabilities.None"/>; this never throws.</summary>
    public static TextInputCapabilities InputCapabilities(string? localPath)
    {
        if (string.IsNullOrWhiteSpace(localPath))
            return TextInputCapabilities.None;
        try
        {
            if (Mistral5Checkpoint.Recognizes(localPath))
            {
                using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(localPath);
                return new TextInputCapabilities(Images: checkpoint.HasVisionWeights(), Video: false, RealtimeSession: false);
            }
            if (Directory.Exists(localPath))
            {
                HfCheckpointInfo? folder = HfCheckpointDirectory.TryProbe(localPath);
                if (folder?.ModelType == LLM.Inkling2.Inkling2Config.Architecture)
                    return new TextInputCapabilities(Images: HasInklingVisionWeights(localPath), Video: false, RealtimeSession: false);
                if (folder?.ModelType == LLM.Models.MossVl.MossVlConfig.ModelType)
                    return new TextInputCapabilities(Images: true, Video: true, RealtimeSession: true);
                if (folder?.ModelType == LLM.Models.DeepseekOcr.DeepseekOcrConfig.ModelType && DeepseekOcrRuntime.Recognizes(localPath))
                    return new TextInputCapabilities(Images: true, Video: false, RealtimeSession: false);
                // A Kimi K3.1 folder takes images when its files would let the vision route load (the same checks, no tower load).
                if (folder is not null && HfTextDirectoryLoader.IsKimiK31(folder) && KimiVisionInput.RefusalFromFiles(localPath) is null)
                    return new TextInputCapabilities(Images: true, Video: false, RealtimeSession: false);
                return TextInputCapabilities.None;
            }
            if (!IsGgufCheckpoint(localPath))
                return TextInputCapabilities.None;
            using GgufLoader header = new();
            header.Load(localPath, reuseHeaders: true);
            string architecture = header.Metadata.GetString("general.architecture") ?? "";
            if (architecture == LLM.Models.MossVl.MossVlConfig.ModelType)
                return new TextInputCapabilities(Images: true, Video: true, RealtimeSession: true);
            if (architecture == Inkling2Config.Architecture)
            {
                int width = header.Metadata.GetInteger(architecture + ".embedding_length");
                string? projector = FindMmproj(localPath, candidate => IsInklingProjector(candidate, width));
                return new TextInputCapabilities(Images: projector is not null, Video: false, RealtimeSession: false);
            }
            // The SSM backbones load only a Qwen3-VL tower (LoadVisionInto), so another projector leaves them text-only.
            string? mmproj = FindMmproj(localPath);
            bool images = mmproj is not null && (!SsmLanguageModel.IsSsmArchitecture(architecture) || IsQwen3Vl(mmproj));
            return new TextInputCapabilities(Images: images, Video: false, RealtimeSession: false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // A corrupt header or config surfaces as whichever exception the parser raises; a capability query must not throw for any.
            Logs.Debug($"[TextService] Could not read the input capabilities of '{localPath}': {ex.Message}");
            return TextInputCapabilities.None;
        }
    }

    /// <summary>Finds a sidecar mmproj GGUF paired with a text model: prefers a candidate whose real (symlink-resolved) source directory matches the text model's own — this is the authoritative signal and survives a flat model directory where every file is a symlink back into its own real per-model subfolder. Once that check has a real directory to compare against, its answer is final (match or no match) — it is never overridden by the flat-folder guess below, because <see cref="ResolveRealDirectory"/> succeeds for any existing file (symlink or not), so "no match" here already means "no companion mmproj exists", not "inconclusive". Falling through anyway (the pre-2026-07-25-fix-round-two behavior) mislabeled every plain text model in a symlinked model layout as vision-capable, since the flat-folder guess matches ANY mmproj symlink sharing the directory, regardless of which family it actually belongs to — confirmed live testing 2026-07-25 second pass (every model in <c>Models/llm/</c> reported <c>vision: true</c>). The flat-folder fallback is now reached only when real-path resolution itself fails outright (I/O error, permission denial) — a true "no signal at all" case, unlike a clean negative from the primary check.</summary>
    public static string? FindMmproj(string textPath) => FindMmproj(textPath, null);

    private static string? FindMmproj(string textPath, Func<string, bool>? accepts)
    {
        string? dir = Path.GetDirectoryName(textPath);
        if (string.IsNullOrEmpty(dir))
            return null;
        string? realTextDir = ResolveRealDirectory(textPath);
        if (realTextDir is not null)
        {
            foreach (string f in Directory.EnumerateFiles(dir, "*.gguf"))
            {
                string name = Path.GetFileName(f);
                if (!name.Contains("mmproj", StringComparison.OrdinalIgnoreCase))
                    continue;
                if (string.Equals(ResolveRealDirectory(f), realTextDir, StringComparison.Ordinal) && (accepts is null || accepts(f)))
                    return f;
            }
            return null;
        }
        // Last resort — resolution itself failed, so there's no directory signal to trust at all. Prefer a
        // candidate whose filename stem shares a prefix with the text model's own (cheap disambiguation when
        // several VLM families' mmprojs sit loose in the same folder), falling back to "any f16" only when
        // nothing shares a name.
        string stem = Path.GetFileNameWithoutExtension(textPath);
        string? best = null;
        string? bestNamed = null;
        foreach (string f in Directory.EnumerateFiles(dir, "*.gguf"))
        {
            string name = Path.GetFileName(f);
            if (!name.Contains("mmproj", StringComparison.OrdinalIgnoreCase) || accepts is not null && !accepts(f))
                continue;
            if (bestNamed is null && SharesNamePrefix(stem, Path.GetFileNameWithoutExtension(f)))
                bestNamed = f;
            if (best is null || name.Contains("f16", StringComparison.OrdinalIgnoreCase))
                best = f;
        }
        return bestNamed ?? best;
    }

    /// <summary>True if the shorter of the two stems is a prefix of the longer, case-insensitively, at least 4 characters — a cheap same-family signal (e.g. "llava-v1.5-7b" / "llava-v1.5-7b-mmproj-model-f16").</summary>
    private static bool SharesNamePrefix(string a, string b)
    {
        string shorter = a.Length <= b.Length ? a : b;
        string longer = a.Length <= b.Length ? b : a;
        return shorter.Length >= 4 && longer.StartsWith(shorter, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Resolves <paramref name="path"/> through any symlink chain to its final target's containing directory. Null on failure (not a symlink and doesn't exist, permission error, etc) — callers must treat null as "no signal", not "no match".</summary>
    private static string? ResolveRealDirectory(string path)
    {
        try
        {
            FileSystemInfo? target = File.ResolveLinkTarget(path, returnFinalTarget: true);
            string real = target?.FullName ?? Path.GetFullPath(path);
            return Path.GetDirectoryName(real);
        }
        catch (Exception ex)
        {
            Logs.Debug($"[TextService] Symlink resolution failed for '{path}': {ex.Message}");
            return null;
        }
    }

    /// <summary>True if the mmproj is a LLaVA-NeXT/1.6 anyres checkpoint — distinguished from plain LLaVA-1.5 (same CLIP tower + <c>mm.0</c>/<c>mm.2</c> projector tensors) by the presence of the <c>clip.vision.image_grid_pinpoints</c> metadata key, which only anyres checkpoints carry.</summary>
    private static bool IsLlavaNext(string mmprojPath)
    {
        try
        {
            using GgufLoader probe = new GgufLoader();
            probe.Load(mmprojPath);
            return probe.Metadata.ContainsKey("clip.vision.image_grid_pinpoints");
        }
        catch (Exception ex)
        {
            Logs.Debug($"[TextService] mmproj image_grid_pinpoints probe failed: {ex.Message}");
            return false;
        }
    }

    /// <summary>True if the mmproj is a Qwen3-VL / Qwen3.5-VL merger — <c>clip.projector_type = qwen3vl_merger</c>. Probed BEFORE <see cref="IsQwen25Vl"/> (whose "qwen" substring test would otherwise claim it).</summary>
    internal static bool IsQwen3Vl(string mmprojPath)
    {
        try
        {
            using GgufLoader probe = new GgufLoader();
            probe.Load(mmprojPath);
            string proj = (probe.Metadata.GetString("clip.projector_type") ?? "").ToLowerInvariant();
            if (proj.Contains("qwen3vl") || proj.Contains("qwen3_vl")) return true;
            if (proj.Length > 0) return false;
        }
        catch (Exception ex)
        {
            Logs.Debug($"[TextService] mmproj qwen3vl probe failed: {ex.Message}");
        }
        return Path.GetFileName(mmprojPath).Replace(".", "").Replace("-", "").Contains("qwen3vl", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>True if the mmproj is a Qwen2/Qwen2.5-VL merger — via <c>clip.projector_type</c> metadata (robust to file names), falling back to the filename.</summary>
    private static bool IsQwen25Vl(string mmprojPath)
    {
        try
        {
            using GgufLoader probe = new GgufLoader();
            probe.Load(mmprojPath);
            string proj = (probe.Metadata.GetString("clip.projector_type") ?? "").ToLowerInvariant();
            if (proj.Contains("qwen")) { return true; }
            if (proj.Length > 0) { return false; }
        }
        catch (Exception ex)
        {
            Logs.Debug($"[TextService] mmproj projector_type probe failed: {ex.Message}");
        }
        return Path.GetFileName(mmprojPath).Replace(".", "").Replace("-", "").Contains("qwen2", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>True when the model has no usable chat template (ChatML fallback but the tokenizer never registered the <c>&lt;|im_start|&gt;</c> special token — base/non-instruct checkpoints), so generation must feed the latest user text straight to the tokenizer instead of applying a template that would throw.</summary>
    internal static bool NeedsRawCompletion(IChatTemplate template, ILlmTokenizer tokenizer)
        => template is ChatMlTemplate && tokenizer.SpecialId("<|im_start|>") is null;

    /// <summary>Refuses a pre-tokenized request that supplies no ids: an empty list would otherwise reach the pipeline and fail there with a less specific message.</summary>
    /// <exception cref="HartsyInferenceException"><see cref="TextRequest.RawTokenIds"/> is empty.</exception>
    internal static void RequireValidRawTokenIds(TextRequest request)
    {
        if (request.RawTokenIds is { Count: 0 })
            throw new HartsyInferenceException("RawTokenIds is empty: a pre-tokenized request needs at least one token id.");
    }

    /// <summary>True when the request offers tools to a template that never refers to them: the engine then writes the Hermes tool prompt into the conversation itself, rather than offering tools the template would drop.</summary>
    internal static bool ShouldInjectToolPrompt(TextRequest request, bool rawCompletion, IChatTemplate template)
        => request.RawTokenIds is null && !rawCompletion && request.Tools is { Count: > 0 } && template.Source is { } source && !HermesToolPrompt.TemplateOffersTools(source);

    /// <summary>Refuses model-specific levels before loading weights or evicting a resident model.</summary>
    internal static void RequireInklingEffortSupport(string path)
    {
        string? architecture = Directory.Exists(path) ? ProbeHfDirectory(path)?.ModelType
            : IsGgufCheckpoint(path) ? PeekArchitecture(path) : null;
        if (architecture != Inkling2Config.Architecture)
            throw new ArgumentException("Fractional reasoning levels and none, minimal, medium or xhigh require an Inkling 2 model.");
    }

    /// <summary>Refuses a forced tool the request does not offer, before any model work.</summary>
    /// <exception cref="HartsyInferenceException"><see cref="TextRequest.ForceToolId"/> names a tool that is not in <see cref="TextRequest.Tools"/>.</exception>
    internal static void ValidateForcedTool(TextRequest request)
    {
        if (request.ForceToolId is not { Length: > 0 } forced) return;
        if (request.Tools is null || !request.Tools.Any(t => t.Name == forced))
            throw new HartsyInferenceException($"ForceToolId '{forced}' is not one of the offered tools.");
    }

    /// <summary>Builds the engine's <see cref="GenerationRequest"/> from the native request; raw-completion feeds the last user message's plain text through <see cref="GenerationRequest.RawTokenIds"/>. With <paramref name="injectToolPrompt"/> the tools go into the conversation (see <see cref="ShouldInjectToolPrompt"/>) and the template gets none.</summary>
    internal static GenerationRequest BuildRequest(TextRequest request, bool rawCompletion, ILlmTokenizer tokenizer, bool injectToolPrompt = false, string? architecture = null)
    {
        SamplingOptions sampling = BuildSampling(request, architecture);
        GenerationRequest genRequest = new GenerationRequest
        {
            MaxTokens = request.MaxTokens,
            ForcedTokenIds = request.ForcedTokenIds,
            RecordTokenScores = request.ReturnTokenScores,
            Sampling = sampling,
            GraphDecode = request.GraphDecode,
            SpeculativeDecode = request.SpeculativeDecode,
            EnableThinking = request.EnableThinking,
            ReasoningEffort = request.ReasoningEffort,
            InklingReasoningEffort = request.InklingReasoningEffort,
            Loops = request.Loops,
            PrefixCacheCapacityHint = request.PrefixCacheCapacityHint,
        };
        if (request.RawTokenIds is not null)
            return genRequest with { RawTokenIds = [.. request.RawTokenIds] };
        if (rawCompletion)
        {
            string rawText = LastUserText(request);
            return genRequest with { RawTokenIds = tokenizer.EncodeOrdinary(rawText) };
        }
        if (injectToolPrompt && request.Tools is { Count: > 0 })
        {
            IReadOnlyList<ChatMessage> rewritten = HermesToolPrompt.RewriteForToolLessTemplate(
                [.. request.Messages.Select(ToChatMessage)], ToToolSpecs(request.Tools)!, request.SystemPrompt, request.ForceToolId);
            return genRequest with { Messages = [.. rewritten], SystemPrompt = null, Tools = null };
        }
        List<ChatMessage> messages = [.. request.Messages.Select(ToChatMessage)];
        string? systemPrompt = request.SystemPrompt;
        if (request.Messages.Count > 0 && request.Messages[0].Role == TextRole.System)
        {
            // The directive joins the conversation's own system turn instead of starting a second one.
            messages[0] = messages[0] with { Content = WithForceDirective(messages[0].Content, request.ForceToolId) ?? messages[0].Content };
        }
        else
        {
            systemPrompt = WithForceDirective(systemPrompt, request.ForceToolId);
        }
        return genRequest with { Messages = messages, SystemPrompt = systemPrompt, Tools = ToToolSpecs(request.Tools) };
    }

    /// <summary>The system prompt with the force directive appended when a tool is forced; unchanged otherwise.</summary>
    private static string? WithForceDirective(string? systemPrompt, string? forcedTool)
    {
        if (forcedTool is not { Length: > 0 }) return systemPrompt;
        string directive = HermesToolPrompt.ForceDirective(forcedTool);
        return string.IsNullOrEmpty(systemPrompt) ? directive : systemPrompt + "\n\n" + directive;
    }

    internal static ChatMessage ToChatMessage(TextMessage m) => new(RoleName(m.Role), m.Content ?? "")
    {
        ToolCalls = m.ToolCalls is { Count: > 0 }
            ? [.. m.ToolCalls.Select(c => new ChatToolCall(c.Id, c.Name, c.Arguments) { Namespace = c.Namespace })]
            : null,
        ToolCallId = m.ToolCallId,
        Name = m.Name,
        ReasoningContent = m.ReasoningContent,
    };

    /// <summary>OpenAI-form tool JSON (<c>{"type":"function","function":{name,description,parameters}}</c>) for the chat template; null when no tools are offered. A schema that is not valid JSON fails here, before any model work.</summary>
    internal static IReadOnlyList<ToolSpec>? ToToolSpecs(IReadOnlyList<ToolDefinition>? tools)
    {
        if (tools is not { Count: > 0 }) return null;
        List<ToolSpec> specs = new(tools.Count);
        foreach (ToolDefinition tool in tools) specs.Add(new ToolSpec(ToolJson(tool)));
        return specs;
    }

    private static string ToolJson(ToolDefinition tool)
    {
        using MemoryStream buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("type", "function");
            writer.WritePropertyName("function");
            writer.WriteStartObject();
            writer.WriteString("name", tool.Name);
            writer.WriteString("description", tool.Description);
            writer.WritePropertyName("parameters");
            writer.WriteRawValue(string.IsNullOrWhiteSpace(tool.JsonSchema) ? "{}" : tool.JsonSchema);
            writer.WriteEndObject();
            writer.WriteEndObject();
        }
        return Encoding.UTF8.GetString(buffer.GetBuffer(), 0, (int)buffer.Length);
    }

    /// <summary>Per-request sampler: temperature/top-p/seed from the request; top-k/min-p/repetition-penalty are the request's backend-tuning knobs (null → filter off).</summary>
    internal static SamplingOptions BuildSampling(TextRequest request, string? architecture = null)
    {
        TextSamplingDefaults.Resolved s = TextSamplingDefaults.Resolve(request, architecture);
        return SamplingOptions.Default with
        {
            Temperature = (float)Math.Max(0, s.Temperature),
            TopP = (float)(s.TopP > 0 ? s.TopP : 1.0),
            TopK = Math.Max(0, s.TopK),
            MinP = (float)Math.Max(0, s.MinP),
            RepetitionPenalty = (float)(s.RepetitionPenalty > 0 ? s.RepetitionPenalty : 1.0),
            PresencePenalty = (float)(request.PresencePenalty ?? 0),
            FrequencyPenalty = (float)(request.FrequencyPenalty ?? 0),
            PenaltyLastN = request.PenaltyLastN ?? -1,
            Seed = request.Seed >= 0 ? (ulong)request.Seed : 0,
            Greedy = s.Temperature <= 0 || request.Greedy,
        };
    }

    /// <summary>Refuses a presence or frequency penalty that is not a finite float, as llama.cpp does, before any model work.</summary>
    /// <exception cref="ArgumentException">A penalty is NaN or infinite.</exception>
    internal static void ValidatePenalties(TextRequest request)
    {
        if (request.PresencePenalty is { } presence && !float.IsFinite((float)presence))
            throw new ArgumentException("presence_penalty must be a finite number.");
        if (request.FrequencyPenalty is { } frequency && !float.IsFinite((float)frequency))
            throw new ArgumentException("frequency_penalty must be a finite number.");
    }

    /// <summary>Vision-path sampler: keeps the user's temperature/top-p/seed, uses a top-k only when the request sets one, and floors the temperature to the VLM-tuned 0.4 (small quantized VLMs hallucinate under aggressive top-k).</summary>
    private static SamplingOptions BuildVisionSampling(TextRequest request)
    {
        SamplingOptions sampling = VisionSampling(request);
        Logs.Info($"[TextService] Sampling: {DescribeSampling(sampling)}");
        return sampling;
    }

    /// <summary>The effective sampling values of a request, for its log line: greedy, or each filter's value (off when disabled).</summary>
    internal static string DescribeSampling(SamplingOptions s)
    {
        if (s.Greedy) return "greedy";
        System.Globalization.CultureInfo c = System.Globalization.CultureInfo.InvariantCulture;
        string text = string.Create(c, $"temperature={s.Temperature} top_p={(s.TopP < 1f ? s.TopP.ToString(c) : "off")} top_k={(s.TopK > 0 ? s.TopK.ToString(c) : "off")} ")
            + string.Create(c, $"min_p={(s.MinP > 0f ? s.MinP.ToString(c) : "off")} repetition_penalty={(s.RepetitionPenalty != 1f ? s.RepetitionPenalty.ToString(c) : "off")}");
        if (s.PresencePenalty != 0f) text += string.Create(c, $" presence_penalty={s.PresencePenalty}");
        if (s.FrequencyPenalty != 0f) text += string.Create(c, $" frequency_penalty={s.FrequencyPenalty}");
        if (s.PenaltyLastN >= 0) text += string.Create(c, $" penalty_last_n={s.PenaltyLastN}");
        return text + string.Create(c, $" seed={s.Seed}");
    }

    internal static SamplingOptions VisionSampling(TextRequest request) => SamplingOptions.Default with
    {
        Temperature = request.Temperature <= 0 ? 0f : (float)Math.Max(0.4, request.Temperature ?? TextSamplingDefaults.GenericTemperature),
        TopP = (float)((request.TopP ?? TextSamplingDefaults.GenericTopP) > 0 ? request.TopP ?? TextSamplingDefaults.GenericTopP : 0.9),
        TopK = Math.Max(0, request.TopK ?? 0),
        MinP = (float)Math.Max(0, request.MinP ?? 0),
        // 1.1 (not 1.0/off) matches MultimodalGenerator's own intended fallback — its doc comment says small
        // quantized VLMs are repetition-prone, but that fallback (`sampling ?? new SamplingOptions { ... 1.1 }`)
        // is unreachable since this method always supplies a non-null SamplingOptions, short-circuiting it.
        RepetitionPenalty = (float)(request.RepetitionPenalty is > 0 ? request.RepetitionPenalty.Value : 1.1),
        PresencePenalty = (float)(request.PresencePenalty ?? 0),
        FrequencyPenalty = (float)(request.FrequencyPenalty ?? 0),
        PenaltyLastN = request.PenaltyLastN ?? -1,
        Seed = request.Seed >= 0 ? (ulong)request.Seed : 1,
        Greedy = request.Temperature <= 0 || request.Greedy,
    };

    private static string RoleName(TextRole role) => role switch
    {
        TextRole.System => "system",
        TextRole.Assistant => "assistant",
        TextRole.Tool => "tool",
        _ => "user",
    };

    private static string LastUserText(TextRequest request)
    {
        for (int i = request.Messages.Count - 1; i >= 0; i--)
        {
            if (request.Messages[i].Role == TextRole.User)
                return request.Messages[i].Content ?? "";
        }
        return request.Messages.Count > 0 ? request.Messages[^1].Content ?? "" : "";
    }

    /// <summary>The most recent user-message image attachment, or null. The VLM generators take one image.</summary>
    internal static ImageData? LastImage(TextRequest request)
    {
        for (int i = request.Messages.Count - 1; i >= 0; i--)
        {
            TextMessage m = request.Messages[i];
            if (m.Role == TextRole.User && m.Images is { Count: > 0 })
                return m.Images[^1];
        }
        return null;
    }

    /// <summary>The refusal of a Qwen4 image request on a slot that holds no Qwen3-VL tower.</summary>
    internal const string Qwen4NoVisionMessage = "Qwen4 (qwen4exp) image input needs its Qwen3-VL mmproj sidecar (an mmproj-*.gguf in the "
        + "model's folder, as the catalog places it); none is loaded, so the image is refused rather than dropped. See the load log for why.";

    /// <summary>The refusal of an image request on a Qwen4 safetensors directory, which runs on the host reference: its text route would drop the image.</summary>
    internal const string Qwen4HostReferenceNoVisionMessage = "A Qwen4 safetensors directory runs on the host reference, which takes text only on the Text path, "
        + "so the image is refused rather than dropped. Image input runs on the qwen4exp GGUF with its Qwen3-VL mmproj sidecar.";

    /// <summary>The conversation of a Qwen4 image request: the system prompt, every turn, and the one image as an <see cref="ImageBlock"/>
    /// ahead of its turn's text, with tool calls and results as on the text route. A second image is refused by name rather than dropped.</summary>
    internal static IReadOnlyList<ChatMessage> Qwen4VisionMessages(TextRequest request)
    {
        int images = request.Messages.Sum(static m => m.Images?.Count ?? 0);
        if (images != 1)
            throw new NotSupportedException($"Qwen4 image input takes one image per request; this request carries {images}.");
        ValidateForcedTool(request);
        List<ChatMessage> messages = [];
        bool ownSystem = request.Messages.Count > 0 && request.Messages[0].Role == TextRole.System;
        if (!ownSystem && WithForceDirective(request.SystemPrompt, request.ForceToolId) is { Length: > 0 } system)
            messages.Add(ChatMessage.System(system));
        foreach (TextMessage m in request.Messages)
        {
            ChatMessage message = ToChatMessage(m);
            if (ownSystem && ReferenceEquals(m, request.Messages[0]))
                message = message with { Content = WithForceDirective(message.Content, request.ForceToolId) ?? message.Content };
            if (m.Images is { Count: > 0 })
                message = message with { Blocks = string.IsNullOrEmpty(m.Content) ? [new ImageBlock(0)] : [new ImageBlock(0), new TextBlock(m.Content)] };
            messages.Add(message);
        }
        return messages;
    }

    internal static string VisionQuestion(TextRequest request)
    {
        string q = LastUserText(request);
        return string.IsNullOrWhiteSpace(q) ? "Describe this image in detail." : q;
    }

    /// <summary>Normalizes a requested device string to a slot key: blank → primary; anything that names a device →
    /// its concrete <c>kind:ordinal</c> form; else the lowercased key as-is.</summary>
    /// <remarks>The key identifies a SLOT and is what <see cref="GateOrdinalsFor"/> reads, so it has to be concrete
    /// on both counts. Canonicalizing only "cuda" was consistent while CUDA was the only device kind a slot could
    /// name. <c>auto</c> is the sharper case: <see cref="CreateBackendFor"/> resolves it and can build a GPU backend,
    /// while <c>auto</c> as a gate ordinal reads as CPU — so the slot would run unserialized against the very device
    /// it shares, and would sit in a second slot beside the concrete key naming that same device.</remarks>
    internal string NormalizeDeviceKey(string? device)
    {
        if (string.IsNullOrWhiteSpace(device)) return PrimaryDeviceKey();
        string key = BackendFactory.CanonicalDeviceKey(device);
        if (key == "vulkan:0" && !BackendFactory.HasExplicitOrdinal(device))
            return RankedVulkanKey();
        return key;
    }

    /// <summary>This service's primary device key, derived from the engine's backend selector.</summary>
    /// <remarks>Carries the engine's KIND as well as its ordinal. This used to read "not cpu, therefore cuda", so a
    /// <c>vulkan</c> engine silently ran its LLM on CUDA — on a machine with no CUDA device that is a driver error
    /// instead of a generation, and on a mixed box it is a generation on the wrong backend entirely.</remarks>
    private string PrimaryDeviceKey()
    {
        string selector = _engine.BackendSelector;
        if (!BackendFactory.HasExplicitOrdinal(selector) && BackendFactory.Resolve(selector) == "vulkan")
            return RankedVulkanKey();
        return BackendFactory.CanonicalDeviceKey(selector);
    }

    private string RankedVulkanKey()
    {
        if (!BackendFactory.HasExplicitOrdinal(_engine.BackendSelector)
            && BackendFactory.Resolve(_engine.BackendSelector) == "vulkan")
            return _engine.PlacementSelector;
        return $"vulkan:{Vulkan.VulkanContext.RankedOrdinal()}";
    }

    /// <summary>Creates the compute backend for a device key ("cpu" / "cuda:{ordinal}" / "vulkan:{ordinal}"), carrying the engine's VRAM policy onto it.</summary>
    /// <remarks>Instance rather than static so the policy lands here too: text slots build their own backends instead
    /// of going through <c>EnsureBackend</c>, which used to leave them on the environment's policy while every
    /// image/video backend honoured the host's configured one.</remarks>
    private IBackend CreateBackendFor(string deviceKey)
    {
        string key = (deviceKey ?? "cuda").Trim().ToLowerInvariant();
        if (!BackendFactory.IsValidSelector(key))
        {
            throw new HartsyInferenceException(
                $"Local LLM device '{deviceKey}' is not a backend selector — expected one of "
                + $"{string.Join(", ", BackendFactory.ValidSelectors)}, optionally with a ':{{ordinal}}' suffix.");
        }
        TextPlacementProbe.RequireCudaKernels(key);
        IBackend backend = BackendFactory.Create(key);
        try
        {
            _engine.ApplyVramPolicy(backend);
            return backend;
        }
        catch
        {
            DisposeFailedStage(backend);
            throw;
        }
    }

    private static IReadOnlyList<TokenLogProb>? ToLogProbs(IReadOnlyList<TokenScore>? scores) =>
        scores?.Select(s => new TokenLogProb(s.TokenId, s.LogProb, s.TopTokenId, s.TopLogProb)).ToList();

    /// <summary>The outcome of one generation: full text, stop reason, token counts, and the tool call a stream filter completed (null without one).</summary>
    internal readonly record struct GenOutcome(string Text, StopReason Stop, int PromptTokens, int CompletionTokens, IReadOnlyList<NativeToolCall>? ToolCalls = null,
        double PrefillMilliseconds = 0, double DecodeMilliseconds = 0, string Reasoning = "", IReadOnlyList<TokenLogProb>? TokenScores = null,
        string? RawText = null, IReadOnlyList<string>? Removed = null)
    {
        /// <summary>The last tool call the generation completed, or null.</summary>
        public NativeToolCall? ToolCall => ToolCalls is { Count: > 0 } calls ? calls[^1] : null;

        /// <summary>What happened to a held conversation the request could have reused (<see cref="GenerationResult.PrefixReuseNote"/>).</summary>
        public string? ReuseNote { get; init; }

        /// <summary>Prompt tokens a reused prefix supplied, so the prefill did not run them (<see cref="GenerationResult.ReusedPromptTokens"/>).</summary>
        public int CachedPromptTokens { get; init; }

        /// <summary>True when the reply ended inside a tool call that never closed; its text is the end of <see cref="Text"/>
        /// (<see cref="TextResult.ToolCallTruncated"/>).</summary>
        public bool ToolCallTruncated { get; init; }

        /// <summary>The request's usage with its timings: the one place its rates are defined from.</summary>
        public TextUsage Usage => new(PromptTokens, CompletionTokens, CachedPromptTokens)
        {
            PrefillMilliseconds = PrefillMilliseconds, DecodeMilliseconds = DecodeMilliseconds, ToolCallTruncated = ToolCallTruncated,
        };
    }
}
