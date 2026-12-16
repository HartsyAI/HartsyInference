using HartsyInference.Audio.Dsp.Filtering;
using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Core.Backends;

namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>An EEG recording to encoder tokens: the release's preprocessing over the whole recording
/// (<see cref="RecordingFilter"/>), then windows of <see cref="UniversalBrainOptions.WindowSeconds"/> (a recording shorter than one is a single short window) through <see cref="UniversalBrainEncoder"/>.
/// A research tool, not a medical device.</summary>
public sealed class UniversalBrainPipeline(UniversalBrainEncoder encoder, UniversalBrainConfig config)
{
    /// <summary>What every result of this model says about its use and its licence.</summary>
    public const string Notice = "Research encoder, not a medical device and not for diagnosis. The weights are CC-BY-NC-4.0 (non-commercial).";

    /// <summary>The most values (float32) the tokens and registers of one recording may hold: 256 Mi values, 1 GiB. A hop of a few milliseconds over a long recording would
    /// otherwise ask for tens of gigabytes from one call.</summary>
    public const long MaxOutputValues = 1L << 28;

    /// <summary>Encodes <paramref name="channels"/> (one array per channel at <paramref name="sampleRateHz"/>, equal lengths).</summary>
    /// <param name="positions"><c>[channels, 3]</c> in MNI305 metres, or null when no position is known (every channel then takes the learned unknown-position embedding).</param>
    /// <param name="progress">Gets (windows done, windows in all) after each window.</param>
    /// <param name="cancel">Checked before each window.</param>
    /// <exception cref="ArgumentException">The inputs do not fit: no channels, unequal lengths, bad positions, a rate other than the encoder's with
    /// <see cref="UniversalBrainOptions.Preprocess"/> off, a recording shorter than the high-pass filter needs, a window or hop that is not finite and positive,
    /// or a result larger than <see cref="MaxOutputValues"/>.</exception>
    public UniversalBrainEmbedding Embed(IBackend backend, double[][] channels, double sampleRateHz, float[]? positions, UniversalBrainOptions? options = null,
        Action<int, int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(channels);
        options ??= new UniversalBrainOptions();
        if (channels.Length == 0 || channels[0].Length == 0 || channels.Any(c => c.Length != channels[0].Length))
        {
            throw new ArgumentException("A recording needs at least one channel, and every channel the same, non-zero length.", nameof(channels));
        }
        if (!double.IsFinite(sampleRateHz) || sampleRateHz <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sampleRateHz), sampleRateHz, "The sampling rate must be finite and positive.");
        }
        if (!double.IsFinite(options.WindowSeconds) || options.WindowSeconds <= 0 || (options.HopSeconds is double hopSeconds && (!double.IsFinite(hopSeconds) || hopSeconds <= 0)))
        {
            throw new ArgumentException($"The window ({options.WindowSeconds} s) and the hop ({options.HopSeconds?.ToString() ?? "none"} s) must be finite and positive.", nameof(options));
        }
        if (positions is not null && positions.Length != (long)channels.Length * 3)
        {
            throw new ArgumentException($"{channels.Length} channels need {(long)channels.Length * 3} position values, got {positions.Length}.", nameof(positions));
        }
        float[] where = positions ?? new float[channels.Length * 3];
        double rate = config.SampleRateHz;
        RecordingFilterConfig filterConfig = new()
        {
            TargetRate = rate,
            NotchBase = options.NotchBase,
            HighPassHz = options.HighPassHz,
            LowPassHz = options.LowPassHz,
        };
        // Everything that can be refused for its size is refused here, by arithmetic, before the recording is filtered or anything is allocated.
        int total;
        if (options.Preprocess)
        {
            total = RecordingFilter.PlanOutputSamples(channels.Length, channels[0].Length, sampleRateHz, filterConfig);
        }
        else if (Math.Abs(sampleRateHz - rate) > 1e-6)
        {
            throw new ArgumentException($"Without preprocessing the recording must already be at {rate} Hz, not {sampleRateHz} Hz.", nameof(sampleRateHz));
        }
        else
        {
            total = channels[0].Length;
        }
        double windowSamples = Math.Round(options.WindowSeconds * rate);
        if (windowSamples < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "The window holds no samples.");
        }
        int window = (int)Math.Min(total, windowSamples);
        long hop = Math.Max(1, (long)Math.Min(long.MaxValue / 2, Math.Round((options.HopSeconds ?? options.WindowSeconds) * rate)));
        int patches = (window + config.PatchSamples - 1) / config.PatchSamples;
        int width = config.Dim;
        int channelCount = channels.Length;
        // The window count, and with it the size of the result. A tail shorter than a window is covered by one last window that ends with the recording,
        // overlapping the one before.
        long windowCount = OverlapChunk.CountByStep(total, window, hop);
        long perWindow = ((long)channelCount * patches * width) + ((long)config.Registers * width);
        long limit = Math.Min(MaxOutputValues, options.MaxOutputValues);
        if (windowCount > limit || windowCount * perWindow > limit)
        {
            throw new ArgumentException(
                $"{windowCount:N0} windows of {perWindow:N0} values are {(double)windowCount * perWindow:N0} values; the limit is {limit:N0} (a window of {options.WindowSeconds} s every "
                + $"{options.HopSeconds ?? options.WindowSeconds} s over {total / rate:0.#} s). Use a longer hop or a shorter recording.", nameof(options));
        }
        int[] starts = OverlapChunk.StartsByStep(total, window, hop);

        double[][] prepared = options.Preprocess ? RecordingFilter.Process(channels, sampleRateHz, filterConfig, cancel) : channels;
        cancel.ThrowIfCancellationRequested();
        float[] tokens = new float[windowCount * channelCount * patches * width];
        float[] registers = new float[windowCount * config.Registers * width];
        double[] startSeconds = new double[starts.Length];
        float[] flat = new float[(long)channelCount * window];
        for (int w = 0; w < starts.Length; w++)
        {
            cancel.ThrowIfCancellationRequested();
            float[][] cut = RecordingFilter.Window(prepared, starts[w], window, options.Preprocess ? options.Clamp : null);
            for (int c = 0; c < channelCount; c++)
            {
                cut[c].CopyTo(flat, c * window);
            }
            UniversalBrainOutput output = encoder.Encode(backend, flat, channelCount, window, where);
            output.Tokens.CopyTo(tokens, (long)w * channelCount * patches * width);
            output.Registers.CopyTo(registers, (long)w * config.Registers * width);
            startSeconds[w] = starts[w] / rate;
            progress?.Invoke(w + 1, starts.Length);
        }
        return new UniversalBrainEmbedding(starts.Length, channelCount, patches, width, config.Registers, tokens, registers, startSeconds, rate);
    }
}
