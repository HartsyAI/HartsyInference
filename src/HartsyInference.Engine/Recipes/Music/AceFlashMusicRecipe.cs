using HartsyInference.Audio.Models.Music;

namespace HartsyInference.Engine.Recipes.Music;

/// <summary>ACE Music V1 Flash at the release's own settings: sixteen midpoint intervals without guidance. The length is the model's choice, as in
/// upstream's program; ComfyUI's node asks for 30 s.</summary>
public sealed class AceFlashMusicRecipe : IMusicRecipe
{
    /// <inheritdoc/>
    public string Name => "acemusicflash";

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, Name, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public MusicDefaults Defaults { get; } = new MusicDefaults { Duration = null, Steps = AceFlashSolver.DefaultSteps, Shift = 1 };

    /// <inheritdoc/>
    public MusicConstraints Constraints { get; } = new MusicConstraints { MaxDurationSeconds = AceFlashSongWriter.MaxSeconds };
}
