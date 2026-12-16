namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Audio after <see cref="AudioCleanup"/>.</summary>
/// <param name="Channels">The samples: the arrays that came in when nothing was changed, new ones otherwise.</param>
/// <param name="PatternShare">The part of the frequency bands in which the repeating pattern was found, 0 to 1; 0 when it was not looked for.</param>
/// <param name="PatternRemoved">Whether enough bands had it for the pattern to be taken out.</param>
public sealed record AudioCleanupResult(float[][] Channels, double PatternShare, bool PatternRemoved);
