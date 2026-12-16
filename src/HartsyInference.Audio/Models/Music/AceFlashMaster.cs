using HartsyInference.Audio.Dsp.Loudness;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The listening level of ACE Music V1 Flash: one gain for the whole song to -16 LUFS, then a soft knee at -2 dB.</summary>
/// <remarks>Follows <c>acemusic/audio_output.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit
/// 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
public static class AceFlashMaster
{
    private const double TargetLufs = -16.0, KneeDb = -2.0, CeilingDb = -0.01;

    /// <summary>Brings both channels to the listening level in place and returns the gain.</summary>
    public static float Apply(float[] left, float[] right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        float gain = (float)Gain(left, right);
        SoftClip(left, gain);
        SoftClip(right, gain);
        return gain;
    }

    /// <summary>The gain to the target; 1 for silence.</summary>
    internal static double Gain(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        double loudness = Bs1770Loudness.IntegratedStereo48k(left, right);
        return double.IsNegativeInfinity(loudness) ? 1 : Math.Pow(10, (TargetLufs - loudness) / 20);
    }

    internal static void SoftClip(float[] samples, float gain) => OversampledSoftClip.Apply(samples, gain, KneeDb, CeilingDb);
}
