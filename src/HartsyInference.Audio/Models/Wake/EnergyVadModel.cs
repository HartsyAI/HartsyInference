using HartsyInference.Core.Backends;

namespace HartsyInference.Audio.Models.Wake;

/// <summary>A voice-activity score from loudness alone, for <see cref="SileroVadStream"/>'s endpointing when no Silero weights are loaded: a
/// window's RMS level in dBFS mapped linearly from <c>silenceDb</c> (probability 0) to <c>speechDb</c> (probability 1). It needs no weights and no
/// device, so it suits a close microphone in a quiet room; it cannot tell speech from other sound of the same level. The backend argument is
/// ignored.</summary>
public sealed class EnergyVadModel : IVadModel
{
    private readonly float _silenceDb;
    private readonly float _speechDb;

    /// <param name="windowSamples">Samples per score (512 is 32 ms at 16 kHz, Silero's window).</param>
    /// <param name="silenceDb">Level scored 0.</param>
    /// <param name="speechDb">Level scored 1; above <paramref name="silenceDb"/>.</param>
    public EnergyVadModel(int windowSamples = 512, float silenceDb = -55f, float speechDb = -35f)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(windowSamples, 1);
        if (!(speechDb > silenceDb))
        {
            throw new ArgumentException($"The speech level ({speechDb} dB) must be above the silence level ({silenceDb} dB).", nameof(speechDb));
        }
        WindowSamples = windowSamples;
        _silenceDb = silenceDb;
        _speechDb = speechDb;
    }

    /// <inheritdoc/>
    public int WindowSamples { get; }

    /// <inheritdoc/>
    public float Process(IBackend backend, ReadOnlySpan<float> chunk)
    {
        if (chunk.Length != WindowSamples)
        {
            throw new ArgumentException($"A window is {WindowSamples} samples; got {chunk.Length}.", nameof(chunk));
        }
        double sum = 0;
        foreach (float v in chunk)
        {
            sum += (double)v * v;
        }
        double rms = Math.Sqrt(sum / chunk.Length);
        double db = 20 * Math.Log10(Math.Max(rms, 1e-9));
        return (float)Math.Clamp((db - _silenceDb) / (_speechDb - _silenceDb), 0, 1);
    }

    /// <inheritdoc/>
    public void Reset()
    {
    }
}
