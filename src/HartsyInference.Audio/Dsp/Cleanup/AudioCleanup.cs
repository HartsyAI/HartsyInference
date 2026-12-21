using HartsyInference.Core.Logging;

namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Optional cleanup of generated audio, for any model: first the pattern a frame-based decoder repeats with every frame
/// (<see cref="PeriodicNoiseRemover"/>), then, at the higher levels, hiss in quiet moments (<see cref="HissReducer"/>).</summary>
/// <remarks>Run it on the decoder's own output, before loudness, cuts and changes of speed: the pattern is found by its exact period.</remarks>
public static class AudioCleanup
{
    /// <summary>Cleans one piece of audio. Its arrays are never written to.</summary>
    /// <param name="channels">One array for each channel, all of one length. Audio with a value that is not a finite number is returned as it is,
    /// with a warning, because one such value would spread over the frames around it.</param>
    /// <exception cref="ArgumentException">A level that removes the pattern alone, without a period; or channels of unequal length.</exception>
    public static AudioCleanupResult Apply(float[][] channels, int sampleRate, AudioCleanupSettings settings, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(channels);
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (channels.Any(channel => channel.Length != channels[0].Length))
            throw new ArgumentException("All channels must have the same length.", nameof(channels));
        cancel.ThrowIfCancellationRequested();
        AudioCleanupResult result = new(channels, 0, false);
        if (settings.Level == AudioCleanupLevel.Off || channels.Length == 0) return result;
        if (channels.Any(channel => channel.Any(value => !float.IsFinite(value))))
        {
            Logs.Warning("[Audio][Cleanup] The audio holds values that are not finite numbers, so it is left as it is.");
            return result;
        }
        if (settings.PeriodSamples is { } period) result = PeriodicNoiseRemover.Remove(channels, sampleRate, period, cancel);
        else if (settings.Level == AudioCleanupLevel.Buzz)
            throw new ArgumentException("Removing the repeating pattern needs its period in samples.", nameof(settings));
        HissReduction? hiss = settings.Level switch
        {
            AudioCleanupLevel.Light => HissReduction.Light,
            AudioCleanupLevel.Strong => HissReduction.Strong,
            _ => null,
        };
        return hiss is null ? result : result with { Channels = HissReducer.Reduce(result.Channels, sampleRate, hiss, cancel) };
    }
}
