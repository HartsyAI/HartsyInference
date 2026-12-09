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

    /// <summary>The transient an Intent forward asks for on top of its activations: a packed projection dequantized to F32 for its GEMM. The released
    /// Intent's FFN weight is [25600, 5120], so 25600 · 5120 · 4 = 500 MiB, the request that ran out of memory on the first conversation at window 51
    /// (box run G1, 2026-12-09: "requested=500.0 MB, free=508.4 MB").</summary>
    public const long IntentWeightTransientBytes = 500L << 20;

    /// <summary>What one Intent forward needs free on its device beside everything else: <see cref="IntentActivationBytes"/> and
    /// <see cref="IntentWeightTransientBytes"/>.</summary>
    public const long IntentForwardBytes = IntentActivationBytes + IntentWeightTransientBytes;

    /// <summary>What a Realization leaves on its device between its phases beyond its history, which the open-time plan cannot measure: library and
    /// kernel state its first forward and decode bring in, and the pool kept warm (<c>vram.mempoolKeep</c>). Measured as a total, not per allocation, on
    /// the 4090 of a window-34 conversation (box run G1w34, 1 s nvidia-smi; the plan read 9.23 GB available at open): at the end of chunks 0 to 5 it
    /// held 1.88, 2.26, 2.85, 2.35, 2.61 and 2.76 GB beyond what was in use at open plus the history held then. The largest, 2.85 GB, is rounded up
    /// to 3 GB. It comes from one measured configuration (an int8 Realization at 320x384, window 34, beside a Q4_K Intent split 40,24 on the 4090
    /// and 3060) and is applied at every size, model and device, so another configuration may leave more or less. The window-51 arms of the same
    /// run (6.10 GB of history) had 344 to 508 MB free at the Intent's forward, the same shortfall. The
    /// check before each Intent forward (<see cref="RefusalBeforeIntentForward"/>) uses the device's own figures instead.</summary>
    public const long RealizationResidualBytes = 3_000_000_000L;

    /// <summary>What the Realization's device must have free once its window is full and the Intent loaded, for the Intent's forward to run beside
    /// it: the history at its capacity, <see cref="RealizationResidualBytes"/> and <see cref="IntentForwardBytes"/>.</summary>
    public static long BetweenPhasesBytes(DuoDeviceNeed realization)
    {
        ArgumentNullException.ThrowIfNull(realization);
        return realization.HistoryBytes + RealizationResidualBytes + IntentForwardBytes;
    }

    /// <summary>The least <see cref="DuoDeviceNeed.AvailableBytes"/> the plan accepts for <paramref name="realization"/>, with the Intent on its device.</summary>
    public static long MinimumAvailableBytes(DuoDeviceNeed realization) =>
        Math.Max(BetweenPhasesBytes(realization), realization.RealizationBytes);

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

    /// <summary>Whether the Intent's forward runs on the Realization's device: one of the Intent's backends is on it (listed whatever it holds, so a
    /// share measured as zero does not skip the checks), or the plan lists no Intent device yet (a plan made before the Intent loads counts it as
    /// there). An Intent listed only on other devices does not.</summary>
    public bool IntentOnRealizationDevice => IntentDevices.Count == 0 || IntentDevices.Any(d => d.Kind == Realization.Kind);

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
        if (!Realization.Unknown && IntentOnRealizationDevice && BetweenPhasesBytes(Realization) > Realization.AvailableBytes)
        {
            // Between its phases the Realization holds its whole window and what its kernels left; the Intent's forward then runs beside them.
            return $"The Duo Intent's forward does not fit {Realization.Device} beside the Realization between its phases: once the window is full the "
                + $"history takes {Gb(Realization.HistoryBytes)}, the Realization leaves about {Gb(RealizationResidualBytes)}, the forward needs about "
                + $"{Gb(IntentForwardBytes)} ({Gb(IntentActivationBytes)} of activations and a {Gb(IntentWeightTransientBytes)} dequantized weight), "
                + $"and {Gb(Realization.AvailableBytes)} is available{Recognizer(" with")}. "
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

    /// <summary>Why the Intent's next forward would not fit, from what the Realization's device has now (<paramref name="now"/>, see
    /// <see cref="IDuoRealization.Residency"/>), or null when it fits. The device's own figures replace <see cref="RealizationResidualBytes"/>: the
    /// available figure already excludes whatever the Realization left, and the history still to come until its window is full
    /// (<see cref="DuoDeviceNeed.HistoryBytes"/> less what is <see cref="DuoDeviceNeed.HeldHistoryBytes">held</see>) is taken from it, so a
    /// conversation that cannot reach a full window beside the Intent is refused at its first pull that can tell, not when the allocator fails.</summary>
    public string? RefusalBeforeIntentForward(DuoDeviceNeed now)
    {
        ArgumentNullException.ThrowIfNull(now);
        if (now.Unknown)
        {
            return null;
        }
        long growth = Math.Max(0, now.HistoryBytes - now.HeldHistoryBytes);
        if (growth + IntentForwardBytes <= now.AvailableBytes)
        {
            return null;
        }
        return $"The Duo Intent's next forward would not fit {now.Device} beside the Realization: {Gb(now.AvailableBytes)} is available now, the "
            + $"history holds {Gb(now.HeldHistoryBytes)} of its {Gb(now.HistoryBytes)} and grows by {Gb(growth)} more before its window is full, and "
            + $"the forward needs about {Gb(IntentForwardBytes)}. Lower the history window or the resolution, or put fewer Intent layers on this device.";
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
