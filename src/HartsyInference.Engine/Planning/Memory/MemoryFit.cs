using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One engine's answer to "can this generation run on my device, and how".</summary>
/// <remarks>Facts only. Which verdict a host should prefer — wait for a card that holds the model resident, or accept
/// streaming now — is a routing decision that belongs to the host; <see cref="EffectiveTier"/> is here so it can make
/// that decision under the tier the generation will actually run with.</remarks>
public sealed record MemoryFit
{
    /// <summary>Executable placement projected for this request.</summary>
    public Placement.TextPlacement? Placement { get; init; }

    /// <summary>Weight and decode allocations for audio runners with a local checkpoint inventory.</summary>
    public AudioMemoryPlan? Audio { get; init; }

    /// <summary>Physical device budgets and half-open block ranges when the DiT loader supports header planning.</summary>
    public DitStagePlan? DitPlan { get; init; }

    /// <summary>How the generation fits this device.</summary>
    public required MemoryFitVerdict Verdict { get; init; }

    /// <summary>The estimate the verdict was judged from; null when the device could not be assessed.</summary>
    public MemoryEstimate? Estimate { get; init; }

    /// <summary>Usable bytes on this device (total VRAM less the engine's fixed reserve, plus pooled shard devices).
    /// Zero when unknown.</summary>
    public long CapacityBytes { get; init; }

    /// <summary>Budget used for the primary GPU alone, where reported. Zero means the budget is exhausted.
    /// Null means no separate capacity was established. For a split, inspect the other stage budgets too.</summary>
    public long? DeviceCapacityBytes { get; init; }

    /// <summary>The tier after the request's overrides were applied to the backend's policy.</summary>
    public required VramTier EffectiveTier { get; init; }

    /// <summary>A one-line, user-facing explanation of the verdict.</summary>
    public required string Reason { get; init; }

    /// <summary>How the generation's host memory fits this machine; null when it was not judged. An infeasible host fit makes
    /// <see cref="Verdict"/> infeasible whatever the device offers.</summary>
    public HostMemoryFit? Host { get; init; }
}
