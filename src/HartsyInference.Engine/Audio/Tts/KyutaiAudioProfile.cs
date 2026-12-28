namespace HartsyInference.Engine.Audio;

/// <summary>Translate the measured cold phases before adding any request-specific voice or cache.</summary>
internal static class KyutaiAudioProfile
{
    internal static AudioLoadProfile ToAudioLoadProfile(this KyutaiTtsHostProfile inventory) =>
        new(inventory.MappedBytes, inventory.OwnedBytes, 0, inventory.DecodeCacheBytes)
        {
            LoadScratchBytes = checked(inventory.LoadPeakBytes - inventory.OwnedBytes),
            VoiceBytes = inventory.VoiceBytes,
        };
}
