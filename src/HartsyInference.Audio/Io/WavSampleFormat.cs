namespace HartsyInference.Audio.Io;

/// <summary>How <see cref="WavFile"/> stores each sample it writes.</summary>
public enum WavSampleFormat
{
    /// <summary>Signed 16-bit PCM: <c>round(v * 32767)</c> clamped to the 16-bit range. The default.</summary>
    Pcm16,

    /// <summary>Signed 24-bit PCM: <c>round(v * 8388607)</c> clamped to the 24-bit range.</summary>
    Pcm24,

    /// <summary>32-bit IEEE float (format tag 3): the samples as given, values beyond ±1 included.</summary>
    Float32,
}
