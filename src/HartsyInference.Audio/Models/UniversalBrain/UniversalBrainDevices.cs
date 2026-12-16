namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>The recording devices the Universal Brain release has tokenizers for, and which of them this port runs.</summary>
public static class UniversalBrainDevices
{
    /// <summary>The device this port runs.</summary>
    public const string Eeg = "eeg";

    /// <summary>The devices the release can encode, by the name its config and weights use.</summary>
    public static IReadOnlyList<string> Known { get; } = ["eeg", "meg", "ieeg", "fmri", "fnirs"];

    /// <summary>Accepts <see cref="Eeg"/> and refuses every other device by name, with what it would take.</summary>
    /// <exception cref="NotSupportedException">The device is not EEG.</exception>
    /// <exception cref="ArgumentException">The name is not a device of the release.</exception>
    public static void RequireEeg(string device)
    {
        ArgumentNullException.ThrowIfNull(device);
        string name = device.Trim().ToLowerInvariant();
        string? reason = name switch
        {
            Eeg => null,
            "meg" => "MEG needs the sensor-geometry embedding and the release's SSS/compensation preprocessing",
            "ieeg" => "iEEG needs the channel region and type embeddings and its own channel table",
            "fmri" => "fMRI reads CIFTI grayordinates through a 91k-vertex input layer",
            "fnirs" => "fNIRS needs optode positions and the channel region and type embeddings",
            _ => throw new ArgumentException($"'{device}' is not a Universal Brain device ({string.Join(", ", Known)}).", nameof(device)),
        };
        if (reason is not null)
        {
            throw new NotSupportedException($"Universal Brain: {name.ToUpperInvariant()} is not supported in this build; only EEG is. {reason}.");
        }
    }
}
