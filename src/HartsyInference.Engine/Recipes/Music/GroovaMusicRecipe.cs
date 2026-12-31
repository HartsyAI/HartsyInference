namespace HartsyInference.Engine.Recipes.Music;

/// <summary>Local GroovaMusic Producer. A patch spans 160 ms at 25 Hz, with up to 2500 patches by default upstream.</summary>
public sealed class GroovaMusicRecipe : IMusicRecipe
{
    /// <inheritdoc/>
    public string Name => "groovamusic";

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, Name, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public MusicDefaults Defaults { get; } = new() { Duration = 30, Steps = 40, CfgScale = 1.5 };

    /// <inheritdoc/>
    public MusicConstraints Constraints { get; } = new()
    {
        MaxDurationSeconds = 400,
        Inputs = MusicInputs.Genre | MusicInputs.Steps | MusicInputs.Guidance,
    };

    /// <inheritdoc/>
    public void ValidateRequest(Requests.MusicRequest request, string variant)
    {
        double seconds = request.Duration.Filled();
        if (!double.IsFinite(seconds) || seconds <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(request.Duration), "GroovaMusic needs a positive, finite duration.");
        }
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(request.InferSteps.Filled(), nameof(request.InferSteps));
        if (!float.IsFinite((float)request.CfgScale.Filled()))
        {
            throw new ArgumentOutOfRangeException(nameof(request.CfgScale), "GroovaMusic guidance must be finite.");
        }
    }
}
