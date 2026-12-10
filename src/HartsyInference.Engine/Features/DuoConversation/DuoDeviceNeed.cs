using HartsyInference.Core.Backends;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>One device's share of a Duo conversation's memory plan, in bytes. <paramref name="AvailableBytes"/> is what the device can still hand out
/// with the Intent already loaded (free plus the pool's unused reserve), or -1 when it reports none. <paramref name="IntentBytes"/> is what the
/// Intent holds there (reported, already outside the available figure). <paramref name="RealizationBytes"/> is what a Realization block needs on top:
/// the history at its capacity and one denoise step's scratch; the DiT's own weights stream from the host.</summary>
public sealed record DuoDeviceNeed(string Device, long AvailableBytes, long IntentBytes, long RealizationBytes, long HistoryBytes)
{
    /// <summary>The device by kind and ordinal, which tells two cards of one model apart where <see cref="Device"/> may not.</summary>
    public DeviceKind Kind { get; init; }

    /// <summary>What the speech recogniser holds on this device, placed at open (reported, already outside the available figure).</summary>
    public long RecognizerBytes { get; init; }

    /// <summary>The history the Realization holds on this device now, in bytes. <see cref="HistoryBytes"/> is its capacity: the segments are added at
    /// each commit, so a conversation holds less than that until its window is full.</summary>
    public long HeldHistoryBytes { get; init; }

    /// <summary>True when the device reports no memory figure, so nothing can be checked.</summary>
    public bool Unknown => AvailableBytes < 0;

    /// <summary>True when the Realization's need fits what is available (or nothing is known).</summary>
    public bool Fits => Unknown || RealizationBytes <= AvailableBytes;
}
