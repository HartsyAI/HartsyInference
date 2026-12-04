using System.Globalization;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>The device memory of a Duo conversation whose phases run one after the other: the Intent stays resident (quantized, possibly split over
/// two devices) while each Realization block streams the DiT's weights from the host beside its history. The Realization device must hold the
/// Intent's share, the history at its capacity and one denoise step at once. Worked out from the code path, not measured.</summary>
public sealed record DuoConversationMemoryPlan(DuoDeviceNeed Realization, IReadOnlyList<DuoDeviceNeed> IntentDevices)
{
    /// <summary>Why the conversation cannot run, or null when it fits (or the device reports nothing).</summary>
    public string? Refusal()
    {
        if (Realization.Fits)
            return null;
        return $"The Duo conversation does not fit {Realization.Device}: a Realization block needs about {Gb(Realization.RealizationBytes)} "
            + $"(history {Gb(Realization.HistoryBytes)}, the rest one denoise step) and {Gb(Realization.AvailableBytes)} is available with the "
            + $"Intent holding {Gb(Realization.IntentBytes)} there. Put more Intent layers on the other device, quantize the Intent further, or "
            + "lower the history window or the resolution.";
    }

    /// <summary>Refuses a conversation that does not fit, before the portrait is encoded or any block runs.</summary>
    /// <exception cref="DuoMemoryPlanException">It does not fit.</exception>
    public void RequireFits()
    {
        if (Refusal() is { } why)
            throw new DuoMemoryPlanException(why) { Plan = this };
    }

    /// <summary>One line for the log.</summary>
    public string Describe() =>
        $"Realization on {Realization.Device}: needs {Gb(Realization.RealizationBytes)} (history {Gb(Realization.HistoryBytes)}), "
        + $"{(Realization.Unknown ? "no memory figure" : Gb(Realization.AvailableBytes) + " available")}; Intent "
        + string.Join(", ", IntentDevices.Select(d => $"{d.Device} {Gb(d.IntentBytes)}"));

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");
}
