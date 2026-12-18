namespace HartsyInference.Engine.Audio;

/// <summary>Which resumed stages read one request field. A field outside every list of a stage is reported as ignored when it differs from the bundle.</summary>
/// <param name="Field">The <see cref="Requests.MusicRequest"/> property.</param>
/// <param name="ReadAt">The resume stages that read it; a changed value takes effect there.</param>
/// <param name="MustMatchAt">The resume stages that continue from what the field wrote into the bundle: a changed value is refused there, because the saved output would no longer fit it.</param>
internal sealed record StageFieldRule(string Field, IReadOnlyList<string> ReadAt, IReadOnlyList<string>? MustMatchAt = null);
