using HartsyInference.Audio.Models.Music;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;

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
    public MusicConstraints Constraints { get; } = new MusicConstraints
    {
        MaxDurationSeconds = AceFlashSongWriter.MaxSeconds,
        // Guidance and the solver are read only to refuse every value but the model's own.
        Inputs = MusicInputs.Genre | MusicInputs.Steps | MusicInputs.Shift | MusicInputs.Guidance | MusicInputs.Solver | MusicInputs.Temperature
            | MusicInputs.TopK | MusicInputs.TopP | MusicInputs.RepetitionPenalty | MusicInputs.Metas | MusicInputs.VocalLanguage
            | MusicInputs.ScorePlanning | MusicInputs.WholeSong | MusicInputs.Instrumental | MusicInputs.Cleanup,
        Refused = MusicInputs.NegativePrompt,
    };

    /// <inheritdoc/>
    public void ValidateRequest(MusicRequest request, string variant) => AceFlashMusicModel.BuildRequest(request).Validate();
}
