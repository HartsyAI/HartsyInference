using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Vulkan;

namespace HartsyInference.Engine.Placement;

/// <summary>Plans a GGUF text model's placement against the CUDA devices as they are now. The load path and the memory-fit check
/// both come here, so the fit a host is told and the placement the load uses cannot disagree.</summary>
public static class TextPlacementProbe
{
    /// <summary>Plans <paramref name="path"/> with <paramref name="deviceKey"/> as the primary device; the other CUDA devices follow,
    /// most free memory first.</summary>
    /// <param name="path">The GGUF checkpoint; only its header is read.</param>
    /// <param name="deviceKey">The primary device, <c>cuda:N</c>.</param>
    /// <param name="mode">The requested placement.</param>
    /// <param name="contextTokens">Tokens the KV cache is sized for.</param>
    /// <param name="includeRedundantSplits">Whether the load keeps split originals beside fused copies.</param>
    /// <exception cref="HartsyInferenceException">The primary device is not a visible CUDA device.</exception>
    public static TextPlacement PlanGguf(string path, string deviceKey, TextPlacementMode mode, int contextTokens,
        bool includeRedundantSplits)
    {
        return PlanGguf(path, deviceKey, mode, contextTokens, includeRedundantSplits, null, new MemoryPolicy());
    }

    internal static TextPlacement IncludeCpuRejection(TextPlacement plan, string? rejection) =>
        !plan.Feasible && rejection is not null
            ? plan with { Reason = $"{plan.Reason} CPU fallback also failed. {rejection}", AutoFallbackReason = rejection }
            : plan;

    /// <summary>Reject a known unsupported CUDA ordinal before opening the text backend.</summary>
    internal static void RequireCudaKernels(string key, Func<int, string?>? cudaRefusal = null)
    {
        if (BackendFactory.Kind(key) != "cuda") return;
        cudaRefusal ??= BackendFactory.CudaKernelRefusal;
        if (cudaRefusal(BackendFactory.ParseOrdinal(key)) is string reason)
            throw new NotSupportedException(reason);
    }

    /// <summary>Topology can report free bytes even when this GPU cannot execute the shipped kernels.</summary>
    private static string? CudaRefusal(GpuTopologyInfo gpu) =>
        BackendFactory.CudaKernelRefusal(gpu.Ordinal, gpu.CcMajor > 0 ? CudaArch.Sm(gpu.CcMajor, gpu.CcMinor) : null);

    /// <summary>A primary under consideration for Auto is a candidate, so let the caller try the next GPU or CPU.</summary>
    internal static TextPlacement? UnsupportedPrimary(GpuTopologyInfo gpu, TextPlacementMode mode) =>
        CudaRefusal(gpu) is string reason
            ? new TextPlacement(mode, false, [$"cuda:{gpu.Ordinal}"], 0, 0, gpu.FreeMemoryBytes, reason) : null;

    /// <summary>Forcing the executor leaves the primary automatic only within an explicit choice of CUDA devices.
    /// Each candidate uses one device, even when multi-GPU execution is disabled.</summary>
    internal static bool SearchesAllowedGpus(TextPlacementMode mode, MemoryPolicy? policy) =>
        mode is TextPlacementMode.Gpu or TextPlacementMode.Offload
        && policy is { AllowFallback: not false, PrimaryDevice: null, SplitMode: null, SplitRatios: null, Devices: { Count: > 1 } allowed }
        && allowed.Count(static key => BackendFactory.Kind(key) == "cuda") > 1;

    /// <summary>Only a device search may move on when a GPU cannot be probed. A selected primary must be visible.</summary>
    internal static TextPlacement UnavailablePrimary(string key, TextPlacementMode mode, bool autoCandidate, string? detail,
        string? cpuRejection = null, MemoryPolicy? policy = null)
    {
        string reason = $"CUDA device '{key}' was not found; no placement can be planned." +
            (detail is null ? string.Empty : $" {detail}");
        TextPlacement failed = IncludeCpuRejection(new TextPlacement(mode, false, [key], 0, 0, 0, reason)
            { TelemetryMissing = true }, cpuRejection);
        if (!autoCandidate || mode != TextPlacementMode.Auto && !SearchesAllowedGpus(mode, policy))
            throw new HartsyInferenceException(failed.Reason);
        return failed;
    }

    /// <summary>An allowlist can lose an optional GPU. Dropping a named rank would silently remap a forced split.</summary>
    internal static bool AllowsCudaStage(GpuTopologyInfo gpu, bool required)
    {
        if (CudaRefusal(gpu) is not string reason) return true;
        if (required) throw new NotSupportedException(reason);
        return false;
    }

    /// <summary>Preserve rank order. Only an unweighted allowlist permits dropping unavailable or incompatible stages.</summary>
    internal static IEnumerable<GpuTopologyInfo> AllowedCudaStages(MemoryPolicy policy, string primary, bool requireAllDevices,
        Func<int, GpuTopologyInfo?> probe)
    {
        bool required = requireAllDevices || policy.SplitRatios is not null;
        foreach (string key in policy.Devices ?? [])
        {
            if (key == primary) continue;
            if (BackendFactory.Kind(key) != "cuda")
            {
                if (required) throw new NotSupportedException("A CUDA split requires CUDA devices.");
                continue;
            }
            if (probe(BackendFactory.ParseOrdinal(key)) is not GpuTopologyInfo gpu)
            {
                if (required) throw new ArgumentException($"Device {key} is unavailable.");
                continue;
            }
            if (AllowsCudaStage(gpu, required)) yield return gpu;
        }
    }

    /// <summary>Projects actual request settings before the loader constructs a backend.</summary>
    internal static TextPlacement PlanGguf(string path, string deviceKey, TextPlacementMode mode, int contextTokens,
        bool includeRedundantSplits, TextRequest? request, MemoryPolicy policy, IBackend? singleBackend = null,
        bool requireAllDevices = false, long replaceable = 0, bool autoCandidate = false, bool? liveCudaF16 = null)
    {
        using GgufLoader probe = new();
        probe.Load(path, reuseHeaders: true);
        string arch = probe.Metadata.GetString("general.architecture") ?? "";
        bool cpu = deviceKey == "cpu";
        bool hybrid = HybridMemoryProfile.Handles(arch, cpu);
        if (cpu)
            CpuTransformerAdmission.Validate(policy, mode, hybrid || CpuTransformerAdmission.Supports(arch, path, request));
        bool images = request?.Messages.Any(static m => m.Images?.Count > 0 || m.VideoFrames?.Count > 0) == true;
        ImageData? image = hybrid && request is not null ? TextService.LastImage(request) : null;
        HybridMemoryProfile.Projector? projector = hybrid ? HybridMemoryProfile.ReadProjector(path, image is not null) : null;
        bool generic = !SsmLanguageModel.IsSsmArchitecture(arch);
        bool canTokenize = hybrid || (generic && !images
            && (request?.RawTokenIds is not null || probe.Metadata.ContainsKey("tokenizer.ggml.tokens")));
        bool assumed = !canTokenize || request is null || !TextService.HasPromptInput(request);
        int prompt = 0;
        // GgufConfigFactory uses 32768 positions when no UInt32 context is declared.
        long limit = probe.Metadata.GetUInt32($"{arch}.context_length", cpu && generic ? 32_768u : uint.MaxValue);
        int? reply = generic ? request?.ForcedTokenIds?.Count ?? request?.MaxTokens : request?.MaxTokens;
        (long initial, long copied) = (0, 0);
        if (!assumed && request is not null)
        {
            prompt = PromptLength(probe.Metadata, request, arch, image, projector);
            if (hybrid)
            {
                long needed = checked((long)prompt + request.MaxTokens + 8);
                if (needed > limit || (EngineKnobs.TextContextTokens.Value > 0 && needed > contextTokens))
                    throw new ArgumentException($"The prompt and reply need {needed} context tokens including any padding.");
                (long initialRows, long finalRows, long peakRows) = HybridMemoryProfile.CacheRows(
                    TextPlacementPlanner.MinContextTokens, limit, prompt, request.MaxTokens);
                (initial, copied) = (initialRows, peakRows);
                contextTokens = checked((int)finalRows);
            }
        }
        bool qwen4 = !cpu && arch == SsmLanguageModel.Qwen4GgufArchitecture;
        bool cappedQwen4 = qwen4 && policy.ConstrainsVram;
        (long? host, long? commit) = HostRoom();
        long residentHost = 0, expandedHost = 0;
        long? hostCapacity = host is long measured ? Math.Min(measured, policy.RamLimitBytes ?? long.MaxValue) : null;
        long reserve = policy.RamReserveBytes ?? 0;
        GgufTensorDescriptor[]? trunk = null;
        if (qwen4)
        {
            trunk = [.. TextService.Qwen4TrunkDescriptors(probe.Descriptors.Values, Qwen4MtpLayout.TrunkLayers(probe.Metadata))];
            residentHost = checked((long)Math.Ceiling(TextService.Qwen4HostRamBytes(trunk, out _, out double expanded, probe.Metadata)));
            expandedHost = checked((long)expanded);
        }
        bool mapped = qwen4 && !images && request?.SpeculativeDecode != true && !requireAllDevices
            && CanMapQwen4(policy, mode, hostCapacity, residentHost, EngineKnobs.Qwen4PleWarmup.Value);
        if ((cappedQwen4 || mapped) && request is not null)
        {
            (int? actual, int rows) = TextService.Qwen4ContextForAdmission(probe.Metadata, request, contextTokens);
            assumed = !actual.HasValue;
            prompt = actual ?? 0;
            contextTokens = rows;
        }
        int? requestRows = null;
        if (generic && request is not null && (!assumed || request.PrefixCacheCapacityHint.HasValue || request.ForcedTokenIds is not null))
        {
            int configured = EngineKnobs.TextContextTokens.Value;
            int capacity = TransformerContext.Capacity(request, prompt, limit, configured);
            requestRows = capacity;
            int baseline = assumed ? contextTokens : configured > 0 ? configured : TextPlacementPlanner.MinContextTokens;
            // The fixed CPU cache allocates exactly this request's rows, including any retention hint.
            contextTokens = cpu && !assumed ? capacity : Math.Max(capacity, baseline);
        }
        if (hybrid) contextTokens = Math.Max(TextPlacementPlanner.MinContextTokens, contextTokens);

        (long? Host, long? Commit) HostRoom()
        {
            // Credit before subtracting pending promises. Adding after a clamp to zero would
            // erase a competing load's shortfall. A missing reading must stay unknown.
            long? free = checked(HostMemoryInfo.LoadRoomBytes() + (cpu ? replaceable : 0));
            long? remaining = checked(HostMemoryInfo.AvailableCommitBytes() + replaceable);
            return (MemoryReservation.Available("host", free), MemoryReservation.Available("commit", remaining));
        }

        long RetentionCopy(TransformerContext value) => value.RetentionCopyBytes(request, requestRows ?? contextTokens, prompt,
            EngineKnobs.PrefixCacheHeadroomTokens.Value, EngineKnobs.PrefixCacheMaxBytes.Value);

        if (cpu && !hybrid)
        {
            if (!generic || !CpuTransformerAdmission.Supports(arch, path, request))
                throw new NotSupportedException("CPU admission has no profile for this GGUF architecture or vision sidecar.");
            // Use the same widths validated against the CPU loader's tensors for cold and warm requests.
            CpuTransformerProfile weights = CpuTransformerProfile.Read(probe);
            CpuTransformerAdmission.VisionDemand? vision = null;
            if (weights.MappedQ4K && TextService.FindMmproj(path) is string sidecar)
            {
                weights = weights with { SidecarMapped = LinkedFileLength.Of(sidecar) };
                if (request is not null && TextService.LastImage(request) is { } museImage)
                {
                    using MuseGlimmerVisionEncoder encoder = MuseGlimmerVisionEncoder.Load(sidecar);
                    ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(probe.Metadata);
                    vision = CpuTransformerAdmission.MeasureVision(encoder, museImage, request, tokenizer,
                        GgufLanguageModel.BuildTemplate(probe.Metadata, tokenizer), limit);
                    prompt = vision.Value.PromptTokens;
                    contextTokens = vision.Value.CacheRows;
                    reply = request.MaxTokens;
                    assumed = false;
                }
            }
            // The default preview should not price a sequence longer than the model supports.
            // Fixed caches keep one spare row. Never shorten a request or a configured context.
            if (assumed && limit > 0 && contextTokens == TextPlacementPlanner.MinContextTokens
                && EngineKnobs.TextContextTokens.Value <= 0 && (request is null || !TextService.HasTransformerWork(request)))
                contextTokens = (int)Math.Min(contextTokens, limit + 1);
            long scratch = checked(weights.PrefillPerToken * (assumed ? contextTokens : Math.Max(1, prompt)));
            TransformerContext cpuContext = new(limit, weights.Layers, contextTokens, weights.KvPerRow, weights.PrefillPerToken, scratch);
            long retention = vision is null ? RetentionCopy(cpuContext) : 0;
            (long? cpuRam, long? cpuCommit) = HostRoom();
            return CpuTransformerAdmission.Plan(weights, cpuContext with { PlannedRetentionCopyBytes = retention }, policy,
                cpuRam, cpuCommit, assumed ? null : prompt, reply, request?.AutoFallbackReason, retention, request, vision);
        }
        long mappedHost = 0, runWindow = 0, extraCommit = 0;
        if (mapped)
            mappedHost = Qwen4MappedProfile.RequiredBytes(trunk!, probe.Metadata, 1, contextTokens, out runWindow, out extraCommit);
        TextPlacementDemand demand = TextPlacementDemandReader.FromProbe(probe, contextTokens,
            includeRedundantSplits, !cpu && KvCaches.F16ForCudaPlacement) with
        {
            Ratios = policy.SplitRatios,
            RequireAllDevices = requireAllDevices,
            ExpertLimit = policy.ExpertCacheVramBytes,
        };
        if (generic && !assumed)
        {
            // The extra rows requested for retention or teacher forcing are not prompt activations.
            demand = demand with { PrefillBytesBound = checked(demand.PrefillBytesPerToken * Math.Max(1, prompt)) };
        }
        if (generic && !cpu)
            demand = demand with { GroupedWorkspaceBytes = demand.ExpertWindow.GroupedWorkspace(assumed ? contextTokens : prompt) };
        TransformerContext? transformer = generic ? new TransformerContext(limit, demand.LayerCount, contextTokens,
            demand.KvBytesPerToken, demand.PrefillBytesPerToken, demand.PrefillBytes)
            { ExpertWindow = demand.ExpertWindow } : null;
        if (transformer is { } context)
        {
            long copy = RetentionCopy(context);
            demand = demand with { RetentionCopyBytes = copy };
            transformer = context with { PlannedRetentionCopyBytes = copy };
        }
        long hostCopyMb = EngineKnobs.MoeExpertHostCopyMb.Value;
        BackendCapabilities capabilities = singleBackend?.Capabilities
            ?? new BackendCapabilities { Name = cpu ? "cpu" : "cuda", SupportsQuantized = !cpu };
        HybridMemoryProfile? profile = hybrid ? HybridMemoryProfile.Read(probe, capabilities, contextTokens, projector, image,
            (singleBackend as VulkanBackend)?.EnableF16Gemm, singleBackend?.GraphDecodeSupported ?? true)
            with { Growth = (initial, copied) } : null;
        if (cpu && profile is { } hostModel)
        {
            long cpuRow = hostModel.CpuPrefillRow(demand.PrefillBytesPerToken);
            (long peak, string phase) = hostModel.CpuPeak(contextTokens, cpuRow, prompt);
            long owned = checked(peak + (policy.RamReserveBytes ?? (512L << 20)));
            long required = checked(owned + hostModel.Mapped);
            long? available = host is long ram ? Math.Min(ram, policy.RamLimitBytes ?? long.MaxValue) : policy.RamLimitBytes;
            bool fits = host.HasValue && available >= required && !(owned > commit);
            string reason;
            if (host is null || available is null)
                reason = "Free host RAM is unknown. Cannot confirm CPU expansion.";
            else if (fits)
                reason = $"CPU {phase} fits with F32 expansion, {Size(required)} of {Size(available.Value)}.";
            else
            {
                reason = $"CPU {phase} with F32 expansion needs {Size(required)} of host RAM. {Size(host.Value)} available.";
                if (required > policy.RamLimitBytes)
                    reason += $" Raise the RAM limit by {Size(required - policy.RamLimitBytes.Value)}.";
                if (required > host.Value)
                    reason += $" Free {Size(required - host.Value)} more host RAM.";
                if (owned > commit)
                    reason += $" Commit needs {Size(owned)}. {Size(commit!.Value)} available. Free {Size(owned - commit.Value)} more commit.";
            }
            if (request?.AutoFallbackReason is string rejected)
                reason = $"Using slower CPU execution. {reason} GPU placement failed. {rejected}";
            return new TextPlacement(TextPlacementMode.Cpu, fits, ["cpu"], 0, required, available ?? 0, reason)
            {
                PromptTokens = assumed ? null : prompt, MaxNewTokens = request?.MaxTokens,
                AutoFallbackReason = request?.AutoFallbackReason,
                TelemetryMissing = !host.HasValue, ContextTokens = contextTokens, HostRequiredBytes = required, HostAvailableBytes = available,
                HostPeakPhase = phase, CommitBytes = owned, CommitAvailableBytes = commit, AssumedContext = assumed,
                Hybrid = hostModel, HybridPrefillBytesPerToken = cpuRow, KvCacheType = nameof(DType.F32),
            };
        }
        if (singleBackend is not null && deviceKey.StartsWith("vulkan:", StringComparison.Ordinal))
        {
            if (!hybrid || mode is TextPlacementMode.Split or TextPlacementMode.Offload || policy.SplitMode is not null)
                throw new NotSupportedException("Only resident Qwen35 placement is profiled on Vulkan.");
            if (!singleBackend.Device.IsVulkan || singleBackend.Device.ToString() != deviceKey)
                throw new NotSupportedException($"Cannot use {singleBackend.Device} telemetry to forecast {deviceKey}.");
            long? free = TextService.UsableDeviceBytes(singleBackend.GetDeviceMemoryUsage());
            if (free is null) throw new NotSupportedException("Vulkan device memory is unknown.");
            long room = MemoryReservation.Available(singleBackend.DeviceKey, free) ?? 0;
            VkPhysicalDeviceType type = singleBackend is VulkanBackend vk ? vk.Vk.DeviceType : VkPhysicalDeviceType.Other;
            TextPlacement selected = PlanSnapshot(demand, profile, [VulkanDevice(deviceKey, room, type)], TextPlacementMode.Gpu,
                policy, host, commit, prompt, hostCopyMb, request?.CacheWeightCasts ?? (EngineKnobs.VkNoWeightCastCache.Value ? false : null))
                with { AssumedContext = assumed, PromptTokens = assumed ? null : prompt, MaxNewTokens = request?.MaxTokens };
            return WithVulkanTelemetry(selected, singleBackend is VulkanBackend { Vk.HasMemoryBudget: false });
        }
        if (policy.SplitMode is "expert" or "component" or "tensor")
            throw new NotSupportedException($"This GGUF planner has no {policy.SplitMode} split executor.");
        if (policy.SplitMode == "layer" || policy.SplitRatios is not null) mode = TextPlacementMode.Split;
        if (!policy.AllowsCpuOffload && mode == TextPlacementMode.Offload)
            throw new ArgumentException("Offload was requested but host weight placement is disabled.");
        if (mode == TextPlacementMode.Split && !policy.AllowsMultiGpu)
            throw new ArgumentException("A layer split needs multi-GPU execution enabled.");
        if (policy.Devices is not null && !policy.Devices.Contains(deviceKey))
            throw new ArgumentException($"Device {deviceKey} is outside the allowed device list.");
        int primary = BackendFactory.ParseOrdinal(deviceKey);
        CudaContext.EnsureProvisioned();
        if (CudaTopology.ProbeDevice(primary) is not GpuTopologyInfo first)
            return UnavailablePrimary(deviceKey, mode, autoCandidate && !requireAllDevices && policy.PrimaryDevice is null,
                CudaContext.LastUnavailableReason, request?.CpuRejection, policy);
        if (UnsupportedPrimary(first, mode) is { } unsupported)
            return IncludeCpuRejection(unsupported, request?.CpuRejection);
        List<TextPlacementDevice> devices = [Read(first)];
        // An unopened CUDA device has no kernel handles. Inspect the optional PTX modules
        // only for a request that could use F16, then check the actual backend before loading.
        bool? preference = hybrid ? EngineKnobs.TextKvF16.Value : null;
        bool supportsF16 = hybrid && Qwen35Model.UseF16KvCache(true, prompt, Qwen35Model.MaxAttnSeqLen, preference)
            && (liveCudaF16 ?? (singleBackend is not null && singleBackend.DeviceKey == deviceKey
                ? singleBackend.SupportsF16KvCache
                : CudaBackend.CanLoadF16KvCache(BackendFactory.KernelDir(BackendFactory.PtxDirName), CudaArch.Sm(first.CcMajor, first.CcMinor))));
        if (!hybrid && !qwen4)
        {
            long packed = Math.Max(LinkedFileLength.Of(path),
                probe.Descriptors.Values.Sum(static d => d.DType.ComputeByteCount(d.Shape.ElementCount)));
            expandedHost = checked((long)TextService.DequantizedHostBytes(probe.Descriptors.Values));
            residentHost = checked((long)Math.Ceiling(packed * TextService.QuantizedResidentHeadroomMultiplier) + expandedHost);
        }
        if (arch == SsmLanguageModel.Qwen4GgufArchitecture)
        {
            demand = ForQwen4Cache(demand, mode, policy, EngineKnobs.Qwen4ExpertCacheMb.Value);
            demand = Qwen4StagePlacement.ForResidentLoader(demand, devices[0]);
        }

        long[]? qwen4ExpertLayers = null;
        TextPlacement Evaluate()
        {
            bool specialized = arch == SsmLanguageModel.Qwen4GgufArchitecture && devices.Count > 1;
            TextPlacement result = runWindow > 0
                ? PlanMappedOffload(demand, devices[0], policy, host, commit, checked(expandedHost + extraCommit), prompt)
                : PlanSnapshot(demand, profile, specialized ? [devices[0]] : devices, mode, policy, host, commit, prompt,
                    hostCopyMb, request?.CacheWeightCasts, expandedHost, supportsF16, preference, request?.GraphDecode);
            result = result with { AssumedContext = assumed, PromptTokens = assumed ? null : prompt, MaxNewTokens = reply, Transformer = transformer };
            if (hybrid) return result;
            if (specialized) result = Qwen4StagePlacement.Select(probe, demand, devices, policy, mode, result);
            if (arch == SsmLanguageModel.Qwen4GgufArchitecture)
            {
                result = Qwen4StagePlacement.WithCastPolicy(result, policy, request?.CacheWeightCasts);
                if (result is { Feasible: true, Mode: TextPlacementMode.Offload })
                {
                    qwen4ExpertLayers ??= TextService.Qwen4ByteSplit(probe.Descriptors.Values, demand.LayerCount, probe.Metadata).Expert;
                    int count = probe.Metadata.GetInteger($"{arch}.expert_count");
                    result = Qwen4StagePlacement.WithPrefetchCapacity(result, qwen4ExpertLayers, count);
                }
                result = result with
                {
                    Qwen4PrefillBytes = demand.PrefillBytes,
                    Qwen4PrefillBytesPerToken = demand.PrefillBytesPerToken,
                    Qwen4FixedCache = demand.FixedExpertCache.HasValue,
                };
                if (probe.Descriptors.ContainsKey("output.weight") && probe.Descriptors.TryGetValue("token_embd.weight", out GgufTensorDescriptor? table)
                    && CudaBackend.SupportsEmbedRowLayout(table.DType, probe.Metadata.GetInteger($"{arch}.embedding_length")))
                    result = Qwen4StagePlacement.WithDeviceEmbedding(result, Tensor.ComputeByteSize(table.Shape, table.DType),
                        commit - expandedHost - GraphicsCommit(result, commit), devices[0]);
                if (cappedQwen4 && result.Feasible && result.CpuExperts)
                    result = result with { Reason = $"{result.Reason} Uncached experts run on the CPU to respect the VRAM budget. Prefill may take longer." };
            }
            if (result.Mode == TextPlacementMode.Offload && (policy.ExpertCacheRamBytes.HasValue || policy.PinnedRamLimitBytes.HasValue))
                result = result with { ExpertHostBudgetBytes = Math.Min(policy.ExpertCacheRamBytes ?? long.MaxValue, policy.PinnedRamLimitBytes ?? long.MaxValue) };
            if (result is { Mode: TextPlacementMode.Split, Stages: null, Feasible: true } && arch != SsmLanguageModel.Qwen4GgufArchitecture)
                return result with { Feasible = false, Reason = $"The {arch} header has no complete layer map for a safe split." };
            if (runWindow > 0 && !result.Feasible) return result;
            bool onDemand = runWindow > 0;
            long needed = checked((onDemand ? mappedHost : residentHost) + reserve);
            long commitNeed = checked(expandedHost + GraphicsCommit(result, commit) + (onDemand ? extraCommit : 0));
            result = result with
            {
                HostAvailableBytes = hostCapacity, HostRequiredBytes = needed, HostPeakPhase = "load",
                CommitBytes = commitNeed, CommitAvailableBytes = commit,
            };
            if (onDemand)
                return AdmitMappedQwen4(result, runWindow, extraCommit, OperatingSystem.IsWindows(), policy.RamLimitBytes);
            if (!hostCapacity.HasValue && policy.RamLimitBytes.HasValue)
                return result with { Feasible = false, TelemetryMissing = true, Reason = "Cannot check the RAM limit without free host RAM." };
            if (hostCapacity is long room && needed > room)
                return result with { Feasible = false, Reason = $"Load needs {GiB(needed)} host RAM, {GiB(room)} available. Free {GiB(needed - room)}." };
            if (result.Feasible && commit is long availableCommit && commitNeed > availableCommit)
                return result with { Feasible = false, Reason = $"Upload needs {GiB(commitNeed)} commit, {GiB(availableCommit)} available. Free {GiB(commitNeed - availableCommit)}." };
            return result.Feasible && arch == SsmLanguageModel.Qwen4GgufArchitecture
                ? TextService.WithQwen4HostCopies(result, demand.ExpertBytes, policy,
                    OperatingSystem.IsWindows() && commit is null ? 0 : hostCopyMb) : result;
        }
        TextPlacement single = IncludeCpuRejection(Evaluate(), request?.CpuRejection);
        // The split loader still requires the full resident host budget.
        if (runWindow > 0 || hybrid || !policy.AllowsMultiGpu || mode is TextPlacementMode.Gpu or TextPlacementMode.Offload
            || demand.FixedExpertCache.HasValue
            // Generic splits have no expert cache. Auto can still try another primary independently.
            || (generic && policy.Prefetch == "on" && single.Mode == TextPlacementMode.Offload)
            || (policy.Prefetch == "on" && single is { Feasible: true, CanPrefetchExperts: true }
                && single.ExpertBudgetBytes >= demand.ExpertBytes)
            || (mode == TextPlacementMode.Auto && single.Feasible && single.Mode == TextPlacementMode.Gpu))
            return single;
        if (policy.Devices is not null)
        {
            foreach (GpuTopologyInfo gpu in AllowedCudaStages(policy, deviceKey, requireAllDevices, CudaTopology.ProbeDevice))
                devices.Add(Read(gpu));
        }
        else
        {
            foreach (GpuTopologyInfo gpu in CudaTopology.Probe().Where(g => g.Ordinal != primary && AllowsCudaStage(g, false))
                .OrderByDescending(static g => g.FreeMemoryBytes).ThenBy(static g => g.Ordinal))
                devices.Add(Read(gpu));
        }
        TextPlacement multiDevice = IncludeCpuRejection(Evaluate(), request?.CpuRejection);
        // Individually tiny stage caches cannot be pooled. Keep a viable single-device route
        // when the optional split cannot meet the prefetch requirement or its full phase costs.
        if (mode == TextPlacementMode.Auto && !requireAllDevices && policy.Prefetch == "on"
            && single is { Feasible: true, CanPrefetchExperts: true }
            && multiDevice is not { Feasible: true, CanPrefetchExperts: true })
            return single;
        return multiDevice;

        TextPlacementDevice Read(GpuTopologyInfo gpu)
        {
            string key = $"cuda:{gpu.Ordinal}";
            long released = gpu.Ordinal == primary ? replaceable : 0;
            long available = Math.Min(gpu.TotalMemoryBytes, checked(gpu.FreeMemoryBytes + released));
            return new TextPlacementDevice(key, MemoryReservation.Available(key, available) ?? 0)
            {
                TotalBytes = gpu.TotalMemoryBytes,
            };
        }
    }

    internal static bool CanMapQwen4(MemoryPolicy policy, TextPlacementMode mode, long? capacity, long resident, string? warmup) =>
        mode is TextPlacementMode.Auto or TextPlacementMode.Offload && policy.AllowsStorage && policy.AllowsCpuOffload
        && policy.AllowsCpuCompute && policy.SplitMode != "layer" && policy.SplitRatios is null
        && warmup?.Trim().ToLowerInvariant() is null or "" or "auto" or "off"
        && capacity is long room && checked(resident + (policy.RamReserveBytes ?? 0)) > room;

    internal static TextPlacement PlanMappedOffload(TextPlacementDemand demand, TextPlacementDevice device, MemoryPolicy policy,
        long? host, long? commit, long owned, int prompt)
    {
        // Even a large GPU cannot use the resident loader when its host working set was rejected.
        demand = demand with { MappedExperts = true };
        TextPlacement Plan() => PlanSnapshot(demand, null, [device], TextPlacementMode.Offload, policy, host, commit, prompt);
        TextPlacement plan = Plan();
        if (!plan.Feasible || demand.FixedExpertCache.HasValue) return plan;
        // Leave half a cache step for driver initialization and desktop activity between probe and admission.
        const long drift = TextService.ExpertBudgetStepBytes / 2;
        long deviceRoom = device.FreeBytes - (plan.RequiredBytes - plan.ExpertBudgetBytes) - drift;
        long commitRoom = commit is long available
            ? available - owned - (GraphicsCommit(plan, commit) - plan.ExpertBudgetBytes) : long.MaxValue;
        long room = Math.Min(deviceRoom, commitRoom);
        if (room >= plan.ExpertBudgetBytes) return plan;
        demand = demand with { ExpertLimit = Math.Max(0, room) };
        TextPlacement smaller = Plan();
        return commitRoom < deviceRoom ? smaller with { Reason = $"{smaller.Reason} Host commit limits the GPU cache." } : smaller;
    }

    internal static TextPlacement AdmitMappedQwen4(TextPlacement plan, long window, long extraCommit, bool windows, long? limit)
    {
        if (plan.HostAvailableBytes is not long room || plan.HostRequiredBytes is not long needed
            || (windows && !plan.CommitAvailableBytes.HasValue))
            return plan with { Feasible = false, TelemetryMissing = true, Reason = "Cannot verify host RAM or commit for mapped Qwen4." };
        if (needed > room)
        {
            string change = limit == room ? "Raise the RAM limit by" : "Free";
            string reason = $"Mapped load needs {Size(needed)} host RAM, {Size(room)} available. {change} {Size(needed - room)}.";
            return plan with { Feasible = false, Reason = reason };
        }
        if (plan.CommitAvailableBytes is long commit && plan.CommitBytes > commit)
            return plan with { Feasible = false, Reason = $"Upload needs {GiB(plan.CommitBytes)} commit, {GiB(commit)} available. "
                + $"Free {Size(plan.CommitBytes - commit)}." };
        return plan with
        {
            StorageBacked = true, ExpertHostBudgetBytes = 0, Qwen4MappedRun = (window, extraCommit),
            Reason = plan.Reason + (plan.StorageBacked ? " Read embedding rows on demand."
                : " Read embedding rows and cold experts from the checkpoint on demand. Storage reads may slow replies."),
        };
    }

    /// <summary>The Qwen4 construction knob applies only to a single-device load. Auto may try another
    /// primary, but adding a second visible device cannot change or drop the configured cache.</summary>
    internal static TextPlacementDemand ForQwen4Cache(TextPlacementDemand demand, TextPlacementMode mode,
        MemoryPolicy policy, int fixedMb)
    {
        if (fixedMb < 0 || mode == TextPlacementMode.Split || demand.RequireAllDevices || demand.Ratios is not null)
            return demand;
        long bytes = (long)fixedMb << 20;
        if (mode == TextPlacementMode.Gpu || !policy.AllowsCpuOffload || !policy.AllowsCpuCompute
            || bytes > policy.ExpertCacheVramBytes)
            throw new ArgumentException("The configured Qwen4 expert cache conflicts with this placement. Unset vram.qwen4ExpertCacheMb.");
        return demand with { FixedExpertCache = bytes, MappedExperts = policy.AllowsStorage };
    }

    private static int PromptLength(GgufMetadata metadata, TextRequest request, string architecture,
        ImageData? image, HybridMemoryProfile.Projector? projector)
    {
        if (request.RawTokenIds is not null) return request.RawTokenIds.Count;
        request = TextSamplingDefaults.WithDefaultThinking(request, architecture);
        ModelAssets.Tokenizers.ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(metadata);
        LLM.ChatTemplates.IChatTemplate template = GgufLanguageModel.BuildTemplate(metadata, tokenizer);
        if (image is not null)
            return TextService.VisionPromptLength(template, tokenizer, request, image, projector?.Memory);
        bool raw = TextService.NeedsRawCompletion(template, tokenizer);
        GenerationRequest generation = TextService.BuildRequest(request, raw, tokenizer,
            TextService.ShouldInjectToolPrompt(request, raw, template), architecture);
        return PromptBuilder.BuildPromptIds(generation, tokenizer, template).Length;
    }

    /// <summary>The allocator fallback sees only this process. Preserve the estimate with its limitation.</summary>
    internal static TextPlacement WithVulkanTelemetry(TextPlacement plan, bool estimated) => estimated ? plan with
    {
        DeviceBudgetEstimated = true,
        Reason = $"{plan.Reason} Vulkan heap space is estimated without VK_EXT_memory_budget. "
            + "Other applications can reduce it. Check GPU usage before loading.",
    } : plan;

    /// <summary>A host-visible heap alone is not evidence of shared RAM. Discrete cards may have a large BAR.</summary>
    internal static TextPlacementDevice VulkanDevice(string key, long free, VkPhysicalDeviceType type) =>
        new(key, free) { SharesHostMemory = type is VkPhysicalDeviceType.IntegratedGpu or VkPhysicalDeviceType.Cpu };

    /// <summary>Applies host and device caps to the same demand consumed by the loader.</summary>
    internal static TextPlacement PlanSnapshot(TextPlacementDemand demand, HybridMemoryProfile? hybrid,
        IReadOnlyList<TextPlacementDevice> devices, TextPlacementMode mode, MemoryPolicy policy, long? host, long? commit, int prompt, long hostCopyMb = -1,
        bool? cacheWeightCasts = null, long expandedHost = 0, bool supportsF16KvCache = false, bool? kvF16Preference = null,
        bool? graphDecode = null)
    {
        bool half = hybrid.HasValue && devices.Count == 1 && devices[0].Device.StartsWith("cuda:", StringComparison.Ordinal)
            && Qwen35Model.UseF16KvCache(supportsF16KvCache, prompt, Qwen35Model.MaxAttnSeqLen, kvF16Preference);
        HybridMemoryProfile? priced = half ? hybrid?.WithHalfKv(demand.ContextTokens) : hybrid;
        TextPlacement plan = SelectSnapshot(demand, priced, devices, mode, policy, host, commit, prompt, hostCopyMb,
            cacheWeightCasts, expandedHost);
        // An eager dense decoder gathers embeddings on the host. Reprice every phase before falling back to CPU.
        if (hybrid is { GraphEmbeddingBytes: > 0, Experts: 0 } dense && devices.Count == 1
            && devices[0].Device.StartsWith("cuda:", StringComparison.Ordinal) && mode is TextPlacementMode.Auto or TextPlacementMode.Gpu
            && (graphDecode == false || (!plan.Feasible && graphDecode is null && policy.AllowFallback != false)))
        {
            hybrid = dense with
            {
                DeviceWeights = checked(dense.DeviceWeights - dense.GraphEmbeddingBytes),
                GraphEmbeddingBytes = 0,
                Execution = checked(dense.Execution - dense.PackedGatherBytes),
                Conversion = checked(dense.Conversion - dense.PackedGatherBytes),
                ProjectorLoad = dense.ProjectorLoad == 0 ? 0 : checked(dense.ProjectorLoad - dense.PackedGatherBytes),
                EagerDecodeOnly = true,
            };
            priced = half ? hybrid.Value.WithHalfKv(demand.ContextTokens) : hybrid;
            plan = SelectSnapshot(demand, priced, devices, mode, policy, host, commit, prompt, hostCopyMb, cacheWeightCasts, expandedHost);
            if (plan.Feasible)
                plan = plan with { Reason = $"{plan.Reason} Decode eagerly without a separate GPU graph embedding table." };
        }
        return hybrid is null ? plan : plan with
        {
            Hybrid = hybrid,
            KvCacheType = half ? nameof(DType.F16) : nameof(DType.F32),
        };
    }

    private static TextPlacement SelectSnapshot(TextPlacementDemand demand, HybridMemoryProfile? hybrid,
        IReadOnlyList<TextPlacementDevice> devices, TextPlacementMode mode, MemoryPolicy policy, long? host, long? commit, int prompt,
        long hostCopyMb, bool? cacheWeightCasts, long expandedHost)
    {
        // Required prefetch needs a CPU-miss cache even when all the experts would fit on the GPU.
        // Filter Auto here, before the resident shortcut and optional cast retention, so the ordinary
        // offload planner prices the cache. CheckPrefetch still rejects unsupported or forced routes.
        // The Qwen4 single-device executor also attaches a CPU-miss cache. Its stage planner
        // can subsequently choose a split, whose individual caches must satisfy the same request.
        bool singleCache = hybrid is { Experts: > 0 } || (hybrid is null
            && demand is { IsMoe: true, DeviceExpertMisses: false }
            && (!demand.SplitExpertOffload || demand.SupportsEmptyExpertCache));
        if (mode == TextPlacementMode.Auto && policy.Prefetch == "on" && singleCache
            && demand.ExpertsHostRunnable && policy.AllowsCpuCompute && policy.AllowsCpuOffload && cacheWeightCasts != true
            && !demand.RequireAllDevices && demand.Ratios is null && devices.Count > 0
            && devices[0].Device.StartsWith("cuda:", StringComparison.Ordinal))
            mode = TextPlacementMode.Offload;

        bool vulkan = hybrid is not null && devices.Count == 1 && devices[0].Device.StartsWith("vulkan:", StringComparison.Ordinal);
        WeightCastProfile? casts = hybrid?.WeightCasts ?? (vulkan ? null : demand.WeightCasts);
        if (casts is null || casts.Largest == 0 || devices.Count == 0 || (!vulkan && !devices[0].Device.StartsWith("cuda:", StringComparison.Ordinal)))
            return EvaluateSnapshot(demand, hybrid, devices, mode, policy, host, commit, prompt, hostCopyMb, null, false);

        // Select the execution route without optional copies first. Only retain the widened projections
        // if they fit on that route, including every individual stage and the Windows commit charge.
        if (cacheWeightCasts == true || (vulkan && casts.Total == 0 && cacheWeightCasts is null))
            return EvaluateSnapshot(demand, hybrid, devices, mode, policy, host, commit, prompt, hostCopyMb, casts, true);
        TextPlacement transient = EvaluateSnapshot(demand, hybrid, devices, mode, policy, host, commit, prompt, hostCopyMb, casts, false);
        if (!transient.Feasible || cacheWeightCasts == false || transient.Mode == TextPlacementMode.Offload)
            return transient;
        TextPlacementDevice[] selected = [.. transient.Devices.Select(key => devices.First(d => d.Device == key))];
        TextPlacement cached = EvaluateSnapshot(demand with { RequireAllDevices = selected.Length > 1 }, hybrid, selected,
            transient.Mode, policy, host, commit, prompt, hostCopyMb, casts, true);
        if (cached.Feasible && (hybrid is not null || commit is null || checked(expandedHost + GraphicsCommit(cached, commit)) <= commit))
            return cached with { AutoCastWorkspace = transient.DeviceBudgets![0].ExtraCastWorkspaceBytes };
        return transient with { Reason = $"{transient.Reason} Convert weights on demand to save memory. Prefill may be slower." };
    }

    private static TextPlacement EvaluateSnapshot(TextPlacementDemand demand, HybridMemoryProfile? hybrid,
        IReadOnlyList<TextPlacementDevice> devices, TextPlacementMode mode, MemoryPolicy policy, long? host, long? commit, int prompt,
        long hostCopyMb, WeightCastProfile? casts, bool retain)
    {
        long extra = Math.Max(0, (policy.VramReserveBytes ?? 0) - TextPlacementPlanner.ReserveBytes);
        bool vulkan = hybrid is not null && devices.Count == 1 && devices[0].Device.StartsWith("vulkan:", StringComparison.Ordinal);
        if (!policy.AllowsMultiGpu) devices = devices.Take(1).ToArray();
        TextPlacementDevice[] budgets = devices.Select(d => d with
        {
            FreeBytes = Math.Max(0, Math.Min(d.FreeBytes, policy.VramLimitBytes ?? long.MaxValue) - (vulkan ? 0 : extra)),
        }).ToArray();
        long? hostBudget = host is long free ? Math.Min(free, policy.RamLimitBytes ?? long.MaxValue) : policy.RamLimitBytes;
        long required = 0, conversion = 0, execution = 0, mappedWindow = 0;
        string? phase = null;
        if (hybrid is { } h)
        {
            int rows = prompt == 0 && h.Growth.Initial == 0 ? demand.ContextTokens : Math.Max(1, prompt);
            long scratch = checked(demand.PrefillBytesPerToken * rows);
            long hostExtra = h.ExtraForPeak(h.HostKvPerToken, demand.ContextTokens, scratch);
            long runtime = checked(h.Execution + hostExtra);
            long prefill = checked(scratch + (budgets[0].Device.StartsWith("cuda:", StringComparison.Ordinal)
                ? h.ExpertWindow.GroupedWorkspace(rows) : 0));
            long deviceExtra = h.ExtraForPeak(h.AttentionKvPerToken, demand.ContextTokens, Math.Max(h.TowerWorkspace, prefill));
            // The per-call upload, mapped source and hot caches can coexist. Copying a growing KV cache happens between calls.
            bool deviceMisses = policy.AllowsCpuOffload && budgets[0].Device.StartsWith("cuda:", StringComparison.Ordinal)
                && (!policy.AllowsCpuCompute || !demand.ExpertsHostRunnable)
                && (h.DeviceExpertMisses || demand.ExpertsHostRunnable);
            long uploads = h.ExpertWindow.UploadBytes(rows, !deviceMisses);
            long initialRows = h.Growth.CopyPeak == 0 ? demand.ContextTokens : h.Growth.Initial;
            long prefillSlack = checked((demand.ContextTokens - initialRows) * h.AttentionKvPerToken + deviceExtra - prefill);
            if (policy.AllowsStorage)
                mappedWindow = h.ExtraForPeak(h.HostKvPerToken, demand.ContextTokens, checked(scratch + h.ExpertWindow.RoutedBytes(rows)),
                    h.ExpertWindow.RoutedBytes(1)) - hostExtra;
            phase = h.Conversion > runtime ? "conversion"
                : h.Growth.CopyPeak * h.HostKvPerToken > h.Growth.Initial * h.HostKvPerToken + scratch ? "KV growth" : "prefill";
            long headroom = policy.RamReserveBytes ?? (512L << 20);
            conversion = checked(h.Conversion + headroom);
            execution = checked(runtime + headroom);
            required = Math.Max(conversion, execution);
            demand = demand with
            {
                SingleDeviceOnly = true,
                SplitExpertOffload = false,
                MappedExperts = policy.AllowsStorage,
                DenseBytes = checked(h.DeviceWeights + h.Recurrent + h.TowerDevice),
                ExpertBytes = h.Experts,
                KvBytesPerToken = h.AttentionKvPerToken,
                KvFixedBytes = Math.Max(0, deviceExtra - scratch),
                PrefillBytesBound = Math.Min(deviceExtra, scratch),
                DeviceExpertMisses = deviceMisses,
                Uploads = new ExpertUploads(uploads, prefillSlack, h.ExpertWindow.UploadBytes(1, !deviceMisses), deviceExtra),
            };
        }
        else if (demand.ExpertWindow.TotalBytes > 0)
        {
            int rows = prompt > 0 ? prompt : demand.ContextTokens;
            demand = demand with { Uploads = new ExpertUploads(demand.ExpertWindow.UploadBytes(rows, cpuExperts: true)) };
        }
        if (!policy.AllowsCpuOffload)
            demand = demand with { ExpertsHostRunnable = false, ExpertsHostReason = "host offload is disabled.", SplitExpertOffload = false };
        if (!policy.AllowsStorage) demand = demand with { SplitExpertOffload = false };
        if (!policy.AllowsCpuCompute && hybrid is null)
            demand = demand with { ExpertsHostRunnable = false, ExpertsHostReason = "CPU computation is disabled.", SplitExpertOffload = false };
        long? spare = hostBudget is long budget ? Math.Max(0, budget - required) : null;
        if (policy.ExpertCacheVramBytes is long cap)
            demand = demand with { ExpertLimit = Math.Min(cap, demand.ExpertLimit ?? long.MaxValue) };
        long transient = casts is null ? 0 : retain ? casts.LargestAlwaysTransient : casts.Largest;
        long workspace = Math.Max(0, transient - TextPlacementPlanner.ReserveBytes);
        if (retain && casts is not null)
        {
            // A forced cache affects which cuts are possible, so the solver needs the widened
            // projections in their owning layers. Offload always disables these copies.
            demand = demand with
            {
                DenseBytes = checked(demand.DenseBytes + casts.Total),
                LayerBytes = demand.LayerBytes is { } layers
                    ? [.. layers.Select((bytes, i) => checked(bytes + casts.Layers[i]))] : null,
                HeadBytes = checked(demand.HeadBytes + casts.Head),
                ExpertsHostRunnable = false, DeviceExpertMisses = false,
                ExpertsHostReason = "Expert offload requires weight cast caching disabled. Set CacheWeightCasts to false or Auto.",
            };
        }
        if (workspace > 0)
            demand = demand with { KvFixedBytes = checked(demand.KvFixedBytes + workspace) };
        if (vulkan) demand = demand with { KvFixedBytes = checked(demand.KvFixedBytes + extra) };
        TextPlacement plan = TextPlacementPlanner.Plan(demand, budgets, spare, mode);
        // Single-device Qwen4 rounds automatic cache sizes before attaching the cache. Reprice
        // the resulting misses, device bytes and diagnostics together. A fixed size is exact.
        if (demand.SupportsEmptyExpertCache && demand.FixedExpertCache is null
            && plan is { Feasible: true, Mode: TextPlacementMode.Offload })
        {
            long attached = TextService.StableExpertBudget(plan.ExpertBudgetBytes);
            if (attached != plan.ExpertBudgetBytes)
                plan = TextPlacementPlanner.Plan(demand with { ExpertLimit = attached }, budgets, spare, mode);
        }
        if (vulkan && extra > 0 && plan.DeviceBudgets is [var stage])
            plan = plan with { DeviceBudgets = [stage with { ReserveBytes = checked(stage.ReserveBytes + extra) }] };
        // System commit can be tighter than CUDA free memory on Windows. Try the largest
        // executable expert cache under both ceilings before refusing an otherwise safe load.
        if (!retain && plan.Feasible && hybrid is { Experts: > 0 } && commit is long ceiling
            && ceiling >= conversion && ceiling - execution < plan.RequiredBytes
            && mode is TextPlacementMode.Auto or TextPlacementMode.Offload && policy.AllowsCpuOffload)
        {
            long fixedNeed = checked(demand.DenseBytes + demand.KvBytes + demand.PrefillBytes + TextPlacementPlanner.ReserveBytes);
            long room = demand.Uploads.CacheRoom(ceiling - execution - fixedNeed, demand.ExpertBytes);
            if (room >= TextPlacementPlanner.MinExpertBudgetBytes)
            {
                TextPlacement smaller = TextPlacementPlanner.Plan(demand with { ExpertLimit = Math.Min(room, demand.ExpertLimit ?? long.MaxValue) },
                    budgets, spare, TextPlacementMode.Offload);
                if (smaller.Feasible) plan = smaller with { Reason = $"{smaller.Reason} Host commit limits the GPU cache." };
            }
        }
        if (plan.Feasible && plan.Mode == TextPlacementMode.Offload && demand.DeviceExpertMisses)
        {
            plan = plan with
            {
                CpuExperts = false,
                Reason = $"Offload on {plan.DeviceKey}: expert misses upload for GPU execution."
                    + (plan.StorageBacked ? " Cold experts stream from storage." : ""),
            };
        }
        if (casts is not null && plan.DeviceBudgets is { } stages)
        {
            IReadOnlyList<LlmStagePlan>? cuts = plan.Stages;
            plan = plan with
            {
                CacheWeightCasts = retain,
                DeviceBudgets = stages.Select((stage, i) => stage with
                {
                    WeightCastBytes = !retain ? 0 : cuts is null ? casts.Total
                        : checked(casts.Layers[cuts[i].StartLayer..cuts[i].EndLayer].Sum() + (i == stages.Count - 1 ? casts.Head : 0)),
                    ExtraCastWorkspaceBytes = workspace,
                }).ToArray(),
            };
        }
        if (hybrid is { } model)
        {
            if (plan.Mode == TextPlacementMode.Offload && plan.Feasible)
            {
                long misses = Math.Max(0, model.Experts - plan.ExpertBudgetBytes);
                long copyCap = Math.Min(policy.ExpertCacheRamBytes ?? long.MaxValue, policy.PinnedRamLimitBytes ?? long.MaxValue);
                if (hostCopyMb >= 0) copyCap = Math.Min(copyCap, hostCopyMb << 20);
                // Miss copies survive between layers. A cold read can arrive with the copy cache full.
                // When the entire mapping was charged already, its window is part of that charge.
                // A device-only cache starts empty. Its budget is not a count of the experts already uploaded.
                long window = mappedWindow;
                long fileRoom = policy.AllowsStorage ? window : model.Mapped;
                long copyRoom = Math.Max(0, (hostBudget ?? 0) - execution - fileRoom - CudaMoeOffload.HostCopyReserveBytes);
                long commitRoom = Math.Max(0, (commit ?? long.MaxValue) - GraphicsCommit(plan, commit));
                long copies = Math.Min(Math.Min(misses, copyCap), Math.Min(copyRoom, Math.Max(0, commitRoom - execution)));
                plan = plan with { ExpertHostBudgetBytes = copies };
                long runtime = checked(execution + copies + window);
                if (runtime > required && phase == "conversion") phase = "expert execution";
                required = Math.Max(required, runtime);
            }
            // Windows charges device allocations against system commit. Conversion scratch has
            // gone by upload, so compare the two peaks instead of adding their high-water marks.
            long retained = checked(execution + (plan.ExpertHostBudgetBytes ?? 0));
            long owned = Math.Max(conversion, checked(retained + GraphicsCommit(plan, commit)));
            if (budgets[0].SharesHostMemory && plan.Mode == TextPlacementMode.Gpu)
            {
                // A heap ceiling still limits Vulkan. Its bytes and the host tensors also need to fit
                // in one physical pool, at the same phase, with the larger of the two reserves.
                long initial = model.Growth.Initial > 0 ? model.Growth.Initial : demand.ContextTokens;
                long hostWeights = checked(model.Execution - model.HostKvPerToken * demand.ContextTokens);
                long rows = prompt == 0 && model.Growth.Initial == 0 ? demand.ContextTokens : Math.Max(1, prompt);
                SharedHybridPeak peak = SharedHybridPeak.Project(model, hostWeights, checked(rows * demand.PrefillBytesPerToken),
                    initial, model.Growth.CopyPeak, 0, 0, nextF16: false, populated: false, cold: true,
                    casts: retain ? casts?.Total ?? 0 : 0, castsHeld: 0, workspace: workspace);
                long reserve = Math.Max(policy.RamReserveBytes ?? (512L << 20), TextPlacementPlanner.ReserveBytes + extra);
                long combined = checked(peak.Total + reserve);
                required = owned = Math.Max(conversion, combined);
                phase = conversion > combined ? "conversion" : peak.Phase;
                plan = plan with { SharesHostMemory = true };
            }
            // LoadVisionInto runs after PreloadWeightGroups. The host QKV split can overlap the
            // resident trunk, but it finishes before image preprocessing or text cache allocation.
            if (model.ProjectorLoad > 0 && (plan.SharesHostMemory || commit.HasValue))
            {
                long ram = policy.RamReserveBytes ?? (512L << 20);
                long vram = checked(TextPlacementPlanner.ReserveBytes + extra);
                long headroom = plan.SharesHostMemory ? Math.Max(ram, vram) : checked(ram + vram);
                long seeded = plan.CpuExperts && policy.Prefetch != "off" ? plan.ExpertBudgetBytes : 0;
                long uploaded = checked(model.DeviceWeights + (plan.Mode == TextPlacementMode.Offload ? seeded : model.Experts));
                long load = checked(model.ProjectorLoad + uploaded + headroom);
                if (plan.SharesHostMemory && load > required)
                {
                    required = load;
                    phase = "vision load";
                }
                owned = Math.Max(owned, load);
            }
            if (!policy.AllowsStorage) required = checked(required + model.Mapped);
            long? room = hostBudget;
            plan = plan with
            {
                HostPeakPhase = phase, HostAvailableBytes = room, HostRequiredBytes = required, CommitBytes = owned, CommitAvailableBytes = commit,
                Hybrid = model, HybridPrefillBytesPerToken = demand.PrefillBytesPerToken,
            };
            if (plan.Feasible && commit is long availableCommit && owned > availableCommit)
                return plan with { Feasible = false, Reason = $"{(plan.SharesHostMemory ? phase : "Upload")} needs {Size(owned)} commit, "
                    + $"{Size(availableCommit)} available. Free {Size(owned - availableCommit)}." };
            if (host is null)
                return plan with { Feasible = false, TelemetryMissing = true, Reason = "Host RAM is unknown. Check host memory telemetry before loading." };
            if (room is long available && required > available)
            {
                string resource = plan.SharesHostMemory ? "shared host RAM" : "host RAM";
                bool capped = policy.RamLimitBytes is long limit && limit < host.Value;
                string change = capped ? $"Raise the RAM limit by {Size(required - available)}." : $"Free {Size(required - available)}.";
                if (capped && host.Value < required) change += $" Also free {Size(required - host.Value)}.";
                plan = plan with
                {
                    Feasible = false,
                    Reason = $"{phase} needs {GiB(required)} of {resource}, {GiB(available)} available. {change}",
                };
            }
        }
        return plan with { ContextTokens = demand.ContextTokens };
    }

    private static long GraphicsCommit(TextPlacement plan, long? commit)
    {
        if (commit is null || !plan.Feasible) return 0;
        long sum = plan.DeviceBudgets?.Sum(static stage => stage.RequiredBytes) ?? plan.RequiredBytes;
        if (plan.Transformer is { } profile)
            sum -= StageRetention.DisjointBytes(plan, profile.Layers, profile.PlannedPrefill, profile.PlannedRetentionCopyBytes);
        return sum;
    }

    internal static string Size(long bytes) => bytes >= 1L << 30 ? GiB(bytes)
        : bytes >= 1L << 20 ? FormattableString.Invariant($"{bytes / 1048576.0:0.00} MiB") : $"{bytes:N0} B";

    private static string GiB(long bytes) => FormattableString.Invariant($"{bytes / (double)(1L << 30):0.00} GiB");
}
