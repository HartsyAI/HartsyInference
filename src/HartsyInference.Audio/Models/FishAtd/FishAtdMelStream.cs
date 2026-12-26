using HartsyInference.Audio.Preprocessing;

namespace HartsyInference.Audio.Models.FishAtd;

/// <summary>Converts consecutive 16 kHz mono PCM blocks to Realtime1-Mini ATD encoder inputs. Use one per stream.</summary>
public sealed class FishAtdMelStream
{
    /// <summary>New samples per 320 ms step after the initial lookahead.</summary>
    public const int StepSamples = 5120;

    /// <summary>Additional samples needed on the first step to complete the final non-centered FFT.</summary>
    public const int Lookahead = 240;

    /// <summary>Number of mel channels per input.</summary>
    public const int Channels = 128;

    /// <summary>Number of frames per channel, including left padding.</summary>
    public const int HistoryFrames = 300;

    private const int Hop = 160;
    private const int StepFrames = StepSamples / Hop;
    private const float LogFloor = -6.558402478694916f;
    private readonly MelSpectrogramExtractor _extractor = new(MelSpectrogramExtractor.WhisperConfig(Channels) with
    {
        Center = false, DropLastStftFrame = false, Norm = MelSpectrogramExtractor.Normalization.None
    });
    private readonly float[] _samples = new float[StepSamples + Lookahead];
    private readonly float[] _history = new float[Channels * HistoryFrames];
    private bool _started;

    /// <summary>Number of fresh samples required by the next call to <see cref="Append"/>.</summary>
    public int RequiredSamples => _started ? StepSamples : StepSamples + Lookahead;

    /// <summary>Clear both the acoustic context and the sample clock after a gap or a new call.</summary>
    public void Reset()
    {
        Array.Clear(_history);
        Array.Clear(_samples);
        _started = false;
    }

    /// <summary>Append exactly <see cref="RequiredSamples"/> fresh samples. Returns a borrowed, channel-major
    /// 128 by 300 window, valid until the next append or reset. Initial padding is zero after normalization.</summary>
    /// <param name="samples">Contiguous audio, including digital silence during preroll.</param>
    /// <param name="resetContext">Clear mel history on model cache rollover while preserving the 15 ms overlap.</param>
    public ReadOnlySpan<float> Append(ReadOnlySpan<float> samples, bool resetContext = false)
    {
        if (samples.Length != RequiredSamples)
        {
            throw new ArgumentException($"Expected {RequiredSamples} samples, got {samples.Length}.", nameof(samples));
        }
        if (resetContext)
        {
            Array.Clear(_history);
        }
        else if (_started)
        {
            for (int channel = 0; channel < Channels; channel++)
            {
                Span<float> history = _history.AsSpan(channel * HistoryFrames, HistoryFrames);
                history[StepFrames..].CopyTo(history);
            }
        }

        samples.CopyTo(_samples.AsSpan(_started ? Lookahead : 0));
        Span<float> column = stackalloc float[Channels];
        for (int frame = 0; frame < StepFrames; frame++)
        {
            _extractor.ComputeFrame(_samples.AsSpan(frame * Hop, Hop + Lookahead), column);
            int time = HistoryFrames - StepFrames + frame;
            for (int channel = 0; channel < Channels; channel++)
            {
                float logPower = MathF.Max(column[channel], LogFloor);
                _history[channel * HistoryFrames + time] = (logPower + 4f) * 0.25f;
            }
        }
        _samples.AsSpan(StepSamples).CopyTo(_samples);
        _started = true;
        return _history;
    }
}
