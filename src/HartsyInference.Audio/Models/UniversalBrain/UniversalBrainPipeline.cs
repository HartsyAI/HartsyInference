using HartsyInference.Audio.Dsp.Filtering;
using HartsyInference.Core.Backends;

namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>An EEG recording to encoder tokens: the release's preprocessing over the whole recording
/// (<see cref="RecordingFilter"/>), then windows of <see cref="UniversalBrainOptions.WindowSeconds"/> (a recording shorter than one is a single short window) through <see cref="UniversalBrainEncoder"/>.
/// A research tool, not a medical device.</summary>
public sealed class UniversalBrainPipeline(UniversalBrainEncoder encoder, UniversalBrainConfig config)
{
    /// <summary>What every result of this model says about its use and its licence.</summary>
    public const string Notice = "Research encoder, not a medical device and not for diagnosis. The weights are CC-BY-NC-4.0 (non-commercial).";

    /// <summary>Encodes <paramref name="channels"/> (one array per channel at <paramref name="sampleRateHz"/>, equal lengths).</summary>
    /// <param name="positions"><c>[channels, 3]</c> in MNI305 metres, or null when no position is known (every channel then takes the learned unknown-position embedding).</param>
    /// <exception cref="ArgumentException">The inputs do not fit: no channels, unequal lengths, bad positions, a rate other than the encoder's with
    /// <see cref="UniversalBrainOptions.Preprocess"/> off, or a recording shorter than the high-pass filter needs.</exception>
    public UniversalBrainEmbedding Embed(IBackend backend, double[][] channels, double sampleRateHz, float[]? positions, UniversalBrainOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(channels);
        options ??= new UniversalBrainOptions();
        if (channels.Length == 0 || channels[0].Length == 0 || channels.Any(c => c.Length != channels[0].Length))
        {
            throw new ArgumentException("A recording needs at least one channel, and every channel the same, non-zero length.", nameof(channels));
        }
        if (sampleRateHz <= 0 || double.IsNaN(sampleRateHz))
        {
            throw new ArgumentOutOfRangeException(nameof(sampleRateHz), sampleRateHz, "The sampling rate must be positive.");
        }
        if (positions is not null && positions.Length != channels.Length * 3)
        {
            throw new ArgumentException($"{channels.Length} channels need {channels.Length * 3} position values, got {positions.Length}.", nameof(positions));
        }
        float[] where = positions ?? new float[channels.Length * 3];
        double rate = config.SampleRateHz;
        double[][] prepared = channels;
        if (options.Preprocess)
        {
            prepared = RecordingFilter.Process(channels, sampleRateHz, new RecordingFilterConfig
            {
                TargetRate = rate,
                NotchBase = options.NotchBase,
                HighPassHz = options.HighPassHz,
                LowPassHz = options.LowPassHz,
            });
        }
        else if (Math.Abs(sampleRateHz - rate) > 1e-6)
        {
            throw new ArgumentException($"Without preprocessing the recording must already be at {rate} Hz, not {sampleRateHz} Hz.", nameof(sampleRateHz));
        }

        int total = prepared[0].Length;
        int window = Math.Min(total, (int)Math.Round(options.WindowSeconds * rate));
        int hop = Math.Max(1, (int)Math.Round((options.HopSeconds ?? options.WindowSeconds) * rate));
        if (window <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "The window holds no samples.");
        }
        int[] starts = RecordingFilter.WindowStarts(total, window, hop);

        int patches = (window + config.PatchSamples - 1) / config.PatchSamples;
        int width = config.Dim;
        int channelCount = channels.Length;
        float[] tokens = new float[(long)starts.Length * channelCount * patches * width];
        float[] registers = new float[starts.Length * config.Registers * width];
        double[] startSeconds = new double[starts.Length];
        float[] flat = new float[channelCount * window];
        for (int w = 0; w < starts.Length; w++)
        {
            float[][] cut = RecordingFilter.Window(prepared, starts[w], window, options.Preprocess ? options.Clamp : null);
            for (int c = 0; c < channelCount; c++)
            {
                cut[c].CopyTo(flat, c * window);
            }
            UniversalBrainOutput output = encoder.Encode(backend, flat, channelCount, window, where);
            output.Tokens.CopyTo(tokens, (long)w * channelCount * patches * width);
            output.Registers.CopyTo(registers, w * config.Registers * width);
            startSeconds[w] = starts[w] / rate;
        }
        return new UniversalBrainEmbedding(starts.Length, channelCount, patches, width, config.Registers, tokens, registers, startSeconds, rate);
    }
}
