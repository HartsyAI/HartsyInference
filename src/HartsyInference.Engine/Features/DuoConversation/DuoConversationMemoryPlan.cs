using System.Globalization;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>The device memory of a Duo conversation whose phases run one after the other: the Intent stays resident (quantized, possibly split over
/// two devices) while each Realization block streams the DiT's weights from the host beside its history. The Realization device must hold the
/// Intent's share, the history at its capacity and one denoise step at once. Worked out from the code path, not measured.</summary>
public sealed record DuoConversationMemoryPlan(DuoDeviceNeed Realization, IReadOnlyList<DuoDeviceNeed> IntentDevices)
{
    /// <summary>Room an Intent device keeps past its loaded weights and KV for one chunk's forward (a few thousand rows through the decoder),
    /// estimated, not measured.</summary>
    public const long IntentActivationBytes = 1L << 30;

    /// <summary>The plan for <paramref name="realization"/> with <paramref name="sharedRows"/> shared rows over what the Intent holds on each device
    /// now: the Realization device's need, with the Intent's share on that device (matched by kind and ordinal) in its <c>IntentBytes</c>. Reads the
    /// devices' memory, so the caller holds their slots. Called with the Intent's weights loaded and again once its context and still are placed.</summary>
    /// <param name="recognizerBytes">What the speech recogniser placed on the Realization device at open; it is already outside the available
    /// figure, and is reported beside the Intent's share.</param>
    public static DuoConversationMemoryPlan Measure(IDuoRealization realization, int sharedRows, IReadOnlyList<DuoDeviceNeed> intentDevices,
        long recognizerBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(realization);
        ArgumentNullException.ThrowIfNull(intentDevices);
        DuoDeviceNeed need = realization.MemoryNeed(sharedRows) with { RecognizerBytes = recognizerBytes };
        if (intentDevices.FirstOrDefault(d => d.Kind == need.Kind) is { } shared)
        {
            need = need with { IntentBytes = shared.IntentBytes };
        }
        return new DuoConversationMemoryPlan(need, intentDevices);
    }

    /// <summary>Why the conversation cannot run, or null when it fits (or the devices report nothing). The Realization device must hold the
    /// Realization's peak, and the history beside one Intent forward; every other Intent device must keep room for its forward.</summary>
    public string? Refusal()
    {
        foreach (DuoDeviceNeed device in IntentDevices)
        {
            bool realizationDevice = device.Kind == Realization.Kind;
            if (!device.Unknown && !realizationDevice && device.AvailableBytes < IntentActivationBytes)
            {
                return $"The Duo Intent does not fit {device.Device}: it holds {Gb(device.IntentBytes)} there with its KV cache and leaves "
                    + $"{Gb(device.AvailableBytes)}, under the {Gb(IntentActivationBytes)} a chunk's forward needs. Put fewer Intent layers on it, "
                    + "quantize the Intent further, or lower MaxIntentTokens.";
            }
        }
        if (!Realization.Unknown && Realization.HistoryBytes + IntentActivationBytes > Realization.AvailableBytes)
        {
            return $"The Duo Intent's forward does not fit {Realization.Device} beside the Realization's history: the history takes "
                + $"{Gb(Realization.HistoryBytes)}, the forward about {Gb(IntentActivationBytes)}, and {Gb(Realization.AvailableBytes)} "
                + $"is available{Recognizer(" with")}. "
                + "Lower the history window or the resolution, or put fewer Intent layers on this device.";
        }
        if (Realization.Fits)
        {
            return null;
        }
        return $"The Duo conversation does not fit {Realization.Device}: a Realization block needs about {Gb(Realization.RealizationBytes)} "
            + $"(history {Gb(Realization.HistoryBytes)}, the rest one denoise step) and {Gb(Realization.AvailableBytes)} is available with the "
            + $"Intent holding {Gb(Realization.IntentBytes)}{Recognizer()} there. Put more Intent layers on the other device, quantize the Intent "
            + "further, or lower the history window or the resolution.";
    }

    /// <summary>Refuses a conversation that does not fit, before the portrait is encoded or any block runs.</summary>
    /// <exception cref="DuoMemoryPlanException">It does not fit.</exception>
    public void RequireFits()
    {
        if (Refusal() is { } why)
        {
            throw new DuoMemoryPlanException(why) { Plan = this };
        }
    }

    /// <summary>One line for the log.</summary>
    public string Describe() =>
        $"Realization on {Realization.Device}: needs {Gb(Realization.RealizationBytes)} (history {Gb(Realization.HistoryBytes)}), "
        + $"{(Realization.Unknown ? "no memory figure" : Gb(Realization.AvailableBytes) + " available")}"
        + (Realization.RecognizerBytes > 0 ? $"; recogniser {Gb(Realization.RecognizerBytes)}" : "") + "; Intent "
        + string.Join(", ", IntentDevices.Select(d => $"{d.Device} {Gb(d.IntentBytes)}"));

    private string Recognizer(string lead = " and") =>
        Realization.RecognizerBytes > 0 ? $"{lead} the speech recogniser holding {Gb(Realization.RecognizerBytes)}" : "";

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");
}
