namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Verified portions of an audio load and one decode window. The full forward workspace is not
/// included. Device and host requirements are additional bytes beyond the current runner.</summary>
/// <param name="Device">Execution device.</param>
/// <param name="Cached">An existing runner supplies the already-loaded host weights.</param>
/// <param name="ColdMappedBytes">Source checkpoint length, separate from anonymous memory.</param>
/// <param name="MaterializedBytes">Owned weight tensors, including dtype conversions.</param>
/// <param name="DecodeCacheBytes">Self-attention and cross-attention keys and values in one decode window.</param>
/// <param name="RequiredHostBytes">New private host allocations for the weights and decode state.</param>
/// <param name="AvailableHostBytes">Host load room after other reservations.</param>
/// <param name="AvailableCommitBytes">Remaining system commit where available.</param>
/// <param name="DeviceWeightBytes">Full device weight inventory, excluding the decode state.</param>
/// <param name="HeldDeviceBytes">Credit for measured resident weights, unknown when no measurement is available.</param>
/// <param name="RequiredDeviceBytes">Remaining device upload, decode cache and requested reserve.</param>
/// <param name="AvailableDeviceBytes">Current free device bytes after other reservations.</param>
/// <param name="ReservedDeviceBytes">Requested device headroom.</param>
public sealed record AudioMemoryPlan(string Device, bool Cached, long ColdMappedBytes, long MaterializedBytes,
    long DecodeCacheBytes, long RequiredHostBytes, long? AvailableHostBytes, long? AvailableCommitBytes,
    long DeviceWeightBytes, long? HeldDeviceBytes, long RequiredDeviceBytes, long? AvailableDeviceBytes, long ReservedDeviceBytes)
{
    /// <summary>The full device peak is unknown. A positive device requirement describes the opening phase only.</summary>
    public bool DevicePeakUnknown { get; init; }

    /// <summary>Potential private weight release on a CPU switch. This is excluded from the live free readings.</summary>
    public long ReclaimableHostBytes { get; init; }

    /// <summary>Known private forward workspace that coexists with the runner weights on each call.</summary>
    public long ForwardWorkspaceBytes { get; init; }

    /// <summary>Additional persistent host storage checked at the first live frame, beyond the open stream.</summary>
    public long FirstFrameHostBytes { get; init; }

    /// <summary>Device state checked at the first live frame, including any history headroom also checked at open.</summary>
    public long FirstFrameDeviceBytes { get; init; }

    /// <summary>Additional voice embedding storage for this request, excluding a cached speaker.</summary>
    public long VoiceBytes { get; init; }

    /// <summary>Private conversion scratch released before the first decode.</summary>
    public long LoadScratchBytes { get; init; }

    /// <summary>Upper bound on scheduled speech frames. Null when the utterance cannot be tokenized.</summary>
    public int? SpeechFrames { get; init; }

    /// <summary>Private source buffer that overlaps the cold weight load, separate from mapped pages.</summary>
    public long SourceBufferBytes { get; init; }
}
