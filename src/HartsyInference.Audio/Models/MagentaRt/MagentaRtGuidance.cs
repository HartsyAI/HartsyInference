namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The three classifier-free-guidance scales of Magenta RT 3, fed as conditioning tokens (single pass).</summary>
/// <param name="Style">Style (MusicCoCa) guidance, binned over [-1, 4].</param>
/// <param name="Audio">Input-audio guidance, binned over [0, 2].</param>
/// <param name="Role">Role guidance, binned over [-1, 4].</param>
public readonly record struct MagentaRtGuidance(float Style, float Audio, float Role)
{
    /// <summary>Upstream's defaults (<c>docs/audio_to_audio.md</c>): style 1.4, audio 0.6, role 3.6.</summary>
    public static MagentaRtGuidance Default => new(1.4f, 0.6f, 3.6f);
}
