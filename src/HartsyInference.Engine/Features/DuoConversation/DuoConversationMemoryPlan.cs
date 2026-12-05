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

    /// <summary>What the speech recogniser placed on each device at open. The share on the Realization's device and on each Intent device is also
    /// in that device's <see cref="DuoDeviceNeed.RecognizerBytes"/>; a device that holds only the recogniser (the CPU, or a card of its own) is
    /// reported, not checked.</summary>
    public IReadOnlyList<DuoRecognizerShare> RecognizerDevices { get; init; } = [];

    /// <summary>The plan for <paramref name="realization"/> with <paramref name="sharedRows"/> shared rows over what the Intent holds on each device
    /// now: the Realization device's need, with the Intent's share on that device (matched by kind and ordinal) in its <c>IntentBytes</c>. Reads the
    /// devices' memory, so the caller holds their slots. Called with the Intent's weights loaded and again once its context and still are placed.</summary>
    /// <param name="recognizer">What the speech recogniser placed at open, per device; it is already outside each device's available figure, and is
    /// reported beside the Intent's share on its device.</param>
    public static DuoConversationMemoryPlan Measure(IDuoRealization realization, int sharedRows, IReadOnlyList<DuoDeviceNeed> intentDevices,
        IReadOnlyList<DuoRecognizerShare>? recognizer = null)
    {
        ArgumentNullException.ThrowIfNull(realization);
        ArgumentNullException.ThrowIfNull(intentDevices);
        recognizer ??= [];
        DuoDeviceNeed need = realization.MemoryNeed(sharedRows);
        need = need with { RecognizerBytes = RecognizerOn(recognizer, need) };
        if (intentDevices.FirstOrDefault(d => d.Kind == need.Kind) is { } shared)
        {
            need = need with { IntentBytes = shared.IntentBytes };
        }
        IReadOnlyList<DuoDeviceNeed> intents = [.. intentDevices.Select(d => d with { RecognizerBytes = RecognizerOn(recognizer, d) })];
        return new DuoConversationMemoryPlan(need, intents) { RecognizerDevices = recognizer };
    }

    /// <summary><see cref="Measure(IDuoRealization, int, IReadOnlyList{DuoDeviceNeed}, IReadOnlyList{DuoRecognizerShare}?)"/> with the recogniser
    /// wholly on the Realization's device, holding <paramref name="recognizerBytes"/> there.</summary>
    public static DuoConversationMemoryPlan Measure(IDuoRealization realization, int sharedRows, IReadOnlyList<DuoDeviceNeed> intentDevices,
        long recognizerBytes)
    {
        ArgumentNullException.ThrowIfNull(realization);
        return Measure(realization, sharedRows, intentDevices, OnRealization(realization, recognizerBytes));
    }

    /// <summary><paramref name="recognizerBytes"/> as a share of the Realization's device, or none when it is not positive.</summary>
    internal static IReadOnlyList<DuoRecognizerShare> OnRealization(IDuoRealization realization, long recognizerBytes)
    {
        ArgumentNullException.ThrowIfNull(realization);
        if (recognizerBytes <= 0)
        {
            return [];
        }
        DuoDeviceNeed need = realization.MemoryNeed(0);
        return [new DuoRecognizerShare(need.Kind, need.Device, recognizerBytes)];
    }

    /// <summary>What <paramref name="recognizer"/> placed on <paramref name="device"/>'s device.</summary>
    public static long RecognizerOn(IReadOnlyList<DuoRecognizerShare> recognizer, DuoDeviceNeed device)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        ArgumentNullException.ThrowIfNull(device);
        return recognizer.Where(s => s.Kind == device.Kind).Sum(s => s.Bytes);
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
                return $"The Duo Intent does not fit {device.Device}: it holds {Gb(device.IntentBytes)} there with its KV cache"
                    + (device.RecognizerBytes > 0 ? $" beside the speech recogniser's {Gb(device.RecognizerBytes)}" : "")
                    + $" and leaves {Gb(device.AvailableBytes)}, under the {Gb(IntentActivationBytes)} a chunk's forward needs. Put fewer Intent "
                    + "layers on it, " + (device.RecognizerBytes > 0 ? "move the speech recogniser off it, " : "")
                    + "quantize the Intent further, or lower MaxIntentTokens.";
            }
        }
        if (!Realization.Unknown && Realization.HistoryBytes + IntentActivationBytes > Realization.AvailableBytes)
        {
            return $"The Duo Intent's forward does not fit {Realization.Device} beside the Realization's history: the history takes "
                + $"{Gb(Realization.HistoryBytes)}, the forward about {Gb(IntentActivationBytes)}, and {Gb(Realization.AvailableBytes)} "
                + $"is available{Recognizer(" with")}. "
                + "Lower the history window or the resolution, or put fewer Intent layers on this device"
                + (Realization.RecognizerBytes > 0 ? ", or put the speech recogniser on another device." : ".");
        }
        if (Realization.Fits)
        {
            return null;
        }
        return $"The Duo conversation does not fit {Realization.Device}: a Realization block needs about {Gb(Realization.RealizationBytes)} "
            + $"(history {Gb(Realization.HistoryBytes)}, the rest one denoise step) and {Gb(Realization.AvailableBytes)} is available with the "
            + $"Intent holding {Gb(Realization.IntentBytes)}{Recognizer()} there. Put more Intent layers on the other device, quantize the Intent "
            + "further, " + (Realization.RecognizerBytes > 0 ? "put the speech recogniser on another device, " : "")
            + "or lower the history window or the resolution.";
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
        + string.Join(", ", IntentDevices.Select(d => $"{d.Device} {Gb(d.IntentBytes)}"))
        + string.Concat(RecognizerDevices.Where(s => s.Kind != Realization.Kind && s.Bytes > 0).Select(s => $"; recogniser {Gb(s.Bytes)} on {s.Device}"));

    private string Recognizer(string lead = " and") =>
        Realization.RecognizerBytes > 0 ? $"{lead} the speech recogniser holding {Gb(Realization.RecognizerBytes)}" : "";

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");
}
