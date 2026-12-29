using System.Text.Json.Serialization;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Endpoints;

/// <summary>GET <c>/admin/memory</c>: the free host RAM, and the residency plan of each loaded text model.</summary>
public sealed record MemoryStatsResponse
{
    /// <summary>Free host RAM in bytes; null when the host does not report it.</summary>
    [JsonPropertyName("host_available_bytes")] public required long? HostAvailableBytes { get; init; }

    [JsonPropertyName("models")] public required IReadOnlyList<LoadedModelMemoryDto> Models { get; init; }

    /// <summary>Current image and video pipeline cache keys.</summary>
    [JsonPropertyName("loaded_pipeline_keys")] public IReadOnlyCollection<string> LoadedPipelineKeys { get; init; } = [];

    /// <summary>Where each loaded GGUF text model was placed: one GPU, a layer split, or expert offload.</summary>
    [JsonPropertyName("placements")] public IReadOnlyList<LoadedModelPlacementDto> Placements { get; init; } = [];
}

/// <summary>One loaded text model's placement, as the planner decided it at load.</summary>
public sealed record LoadedModelPlacementDto
{
    [JsonPropertyName("device_key")] public required string DeviceKey { get; init; }

    [JsonPropertyName("model_path")] public required string ModelPath { get; init; }

    /// <summary><c>gpu</c>, <c>split</c> or <c>offload</c>.</summary>
    [JsonPropertyName("mode")] public required string Mode { get; init; }

    /// <summary>The devices the model runs on, in stage order.</summary>
    [JsonPropertyName("devices")] public required IReadOnlyList<string> Devices { get; init; }

    /// <summary>Device bytes the expert cache may hold; zero unless the mode is <c>offload</c>.</summary>
    [JsonPropertyName("expert_budget_bytes")] public required long ExpertBudgetBytes { get; init; }

    [JsonPropertyName("required_bytes")] public required long RequiredBytes { get; init; }

    [JsonPropertyName("available_bytes")] public required long AvailableBytes { get; init; }

    [JsonPropertyName("reason")] public required string Reason { get; init; }

    [JsonPropertyName("auto_candidates")] public IReadOnlyList<TextPlacementCandidate> AutoCandidates { get; init; } = [];
    [JsonPropertyName("auto_fallback_reason")] public string? AutoFallbackReason { get; init; }
    [JsonPropertyName("upload_retry_reason")] public string? UploadRetryReason { get; init; }
    [JsonPropertyName("cache_weight_casts")] public bool? CacheWeightCasts { get; init; }
    [JsonPropertyName("skip_projection_fusion")] public bool SkipProjectionFusion { get; init; }
    [JsonPropertyName("projection_copy_bytes_avoided")] public long ProjectionCopyBytesAvoided { get; init; }
    [JsonPropertyName("expert_upload_bytes")] public long ExpertUploadBytes { get; init; }
    [JsonPropertyName("stages")] public IReadOnlyList<LlmStagePlan>? Stages { get; init; }
    [JsonPropertyName("device_budgets")] public IReadOnlyList<TextDeviceBudget>? DeviceBudgets { get; init; }
    [JsonPropertyName("telemetry_missing")] public bool TelemetryMissing { get; init; }
    [JsonPropertyName("expert_host_budget_bytes")] public long? ExpertHostBudgetBytes { get; init; }
    [JsonPropertyName("mapped_run_host_bytes")] public long? MappedRunHostBytes { get; init; }
    [JsonPropertyName("commit_bytes")] public long CommitBytes { get; init; }
    [JsonPropertyName("commit_available_bytes")] public long? CommitAvailableBytes { get; init; }
    [JsonPropertyName("device_budget_estimated")] public bool DeviceBudgetEstimated { get; init; }
    [JsonPropertyName("shares_host_memory")] public bool SharesHostMemory { get; init; }
    [JsonPropertyName("host_required_bytes")] public long? HostRequiredBytes { get; init; }
    [JsonPropertyName("host_available_bytes")] public long? HostAvailableBytes { get; init; }
    [JsonPropertyName("host_peak_phase")] public string? HostPeakPhase { get; init; }
    [JsonPropertyName("context_tokens")] public int? ContextTokens { get; init; }
    [JsonPropertyName("kv_cache_type")] public string? KvCacheType { get; init; }
    [JsonPropertyName("current_kv_cache_type")] public string? CurrentKvCacheType { get; init; }
    [JsonPropertyName("current_kv_capacity_tokens")] public int? CurrentKvCapacityTokens { get; init; }
    [JsonPropertyName("storage_backed")] public bool StorageBacked { get; init; }
    [JsonPropertyName("cpu_experts")] public bool CpuExperts { get; init; }
    [JsonPropertyName("assumed_context")] public bool AssumedContext { get; init; }

    internal static LoadedModelPlacementDto For(LoadedModelPlacement loaded) => new()
    {
        DeviceKey = loaded.DeviceKey,
        ModelPath = loaded.ModelPath,
        Mode = loaded.Placement.Mode.ToString().ToLowerInvariant(),
        Devices = loaded.Placement.Devices,
        ExpertBudgetBytes = loaded.Placement.ExpertBudgetBytes,
        RequiredBytes = loaded.Placement.RequiredBytes,
        AvailableBytes = loaded.Placement.AvailableBytes,
        Reason = loaded.Placement.Reason,
        AutoCandidates = loaded.Placement.AutoCandidates,
        AutoFallbackReason = loaded.Placement.AutoFallbackReason,
        UploadRetryReason = loaded.Placement.UploadRetryReason,
        CacheWeightCasts = loaded.Placement.CacheWeightCasts,
        SkipProjectionFusion = loaded.Placement.SkipProjectionFusion,
        ProjectionCopyBytesAvoided = loaded.Placement.ProjectionCopyBytesAvoided,
        ExpertUploadBytes = loaded.Placement.ExpertUploadBytes,
        Stages = loaded.Placement.Stages,
        DeviceBudgets = loaded.Placement.DeviceBudgets,
        TelemetryMissing = loaded.Placement.TelemetryMissing,
        ExpertHostBudgetBytes = loaded.Placement.ExpertHostBudgetBytes,
        MappedRunHostBytes = loaded.Placement.MappedRunHostBytes,
        CommitBytes = loaded.Placement.CommitBytes,
        CommitAvailableBytes = loaded.Placement.CommitAvailableBytes,
        SharesHostMemory = loaded.Placement.SharesHostMemory,
        DeviceBudgetEstimated = loaded.Placement.DeviceBudgetEstimated,
        HostRequiredBytes = loaded.Placement.HostRequiredBytes,
        HostAvailableBytes = loaded.Placement.HostAvailableBytes,
        HostPeakPhase = loaded.Placement.HostPeakPhase,
        ContextTokens = loaded.Placement.ContextTokens,
        KvCacheType = loaded.Placement.KvCacheType,
        CurrentKvCacheType = loaded.Placement.CurrentKvCacheType,
        CurrentKvCapacityTokens = loaded.Placement.CurrentKvCapacityTokens,
        StorageBacked = loaded.Placement.StorageBacked,
        CpuExperts = loaded.Placement.CpuExperts,
        AssumedContext = loaded.Placement.AssumedContext,
    };
}

/// <summary>One loaded text model's host residency. Expert-cache and Engram counters are not reported on the CPU host path, and the note says so instead of returning zeros.</summary>
public sealed record LoadedModelMemoryDto
{
    [JsonPropertyName("device_key")] public required string DeviceKey { get; init; }

    [JsonPropertyName("model_path")] public required string ModelPath { get; init; }

    [JsonPropertyName("verdict")] public required string Verdict { get; init; }

    [JsonPropertyName("reason")] public required string Reason { get; init; }

    [JsonPropertyName("available_bytes")] public required long AvailableBytes { get; init; }

    [JsonPropertyName("working_set_bytes")] public required long WorkingSetBytes { get; init; }

    [JsonPropertyName("headroom_bytes")] public required long HeadroomBytes { get; init; }

    [JsonPropertyName("mapped_bytes")] public required long MappedBytes { get; init; }

    [JsonPropertyName("reserved_by_account")] public required IReadOnlyDictionary<string, long> ReservedByAccount { get; init; }

    [JsonPropertyName("components")] public required IReadOnlyList<ComponentMemoryDto> Components { get; init; }

    [JsonPropertyName("stats_note")] public string StatsNote { get; init; } = "Expert-cache and Engram counters are not reported on the CPU host path.";

    public static LoadedModelMemoryDto For(LoadedModelResidency loaded)
    {
        ResidencyPlan plan = loaded.Plan;
        return new LoadedModelMemoryDto
        {
            DeviceKey = loaded.DeviceKey,
            ModelPath = loaded.ModelPath,
            Verdict = plan.Verdict.ToString(),
            Reason = plan.Reason,
            AvailableBytes = plan.AvailableBytes,
            WorkingSetBytes = plan.WorkingSetBytes,
            HeadroomBytes = plan.HeadroomBytes,
            MappedBytes = plan.MappedBytes,
            ReservedByAccount = plan.ReservedByAccount.ToDictionary(entry => entry.Key.ToString(), entry => entry.Value),
            Components = [.. plan.Components.Select(component => new ComponentMemoryDto(component.Component.ToString(), component.Mode.ToString(), component.Device, component.Bytes))],
        };
    }
}

/// <summary>One component of a loaded model: where it runs and its stored bytes.</summary>
public sealed record ComponentMemoryDto(
    [property: JsonPropertyName("component")] string Component,
    [property: JsonPropertyName("mode")] string Mode,
    [property: JsonPropertyName("device")] string Device,
    [property: JsonPropertyName("bytes")] long Bytes);
