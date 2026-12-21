using HartsyInference.Audio.Models.Music;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes.Music;

/// <summary>YuE2 renders from a score, so it declares both score steps: a cover goes through a transcription of the recording, and an instrumental song through a score
/// whose vocal melody moves to the instrumental voice. Its cover has no length of its own: <c>Duration</c> is read as for any other song.
/// The ODE step count is the model's own; the guidance scale depends on the planning mode, so the pipeline owns it.
/// The 300 s duration is SwarmUI's (<c>Audio Model Support.md</c>, YuE2; <c>WorkflowGenerator.cs</c> <c>max_duration</c>).</summary>
public sealed class Yue2MusicRecipe : IMusicRecipe
{
    /// <inheritdoc/>
    public string Name => "yue2";

    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, Name, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public MusicDefaults Defaults { get; } = new MusicDefaults
    {
        Revision = 2,
        Duration = 300,
        Steps = Yue2Config.V1.OdeSteps,
    };

    /// <inheritdoc/>
    public MusicConstraints Constraints { get; } = new MusicConstraints
    {
        MaxDurationSeconds = Yue2Protocol.MaxDurationSeconds,
        Inputs = MusicInputs.Genre | MusicInputs.Steps | MusicInputs.Guidance | MusicInputs.Temperature | MusicInputs.TopK
            | MusicInputs.TopP | MusicInputs.RepetitionPenalty | MusicInputs.ScorePlanning | MusicInputs.ScoreAlone
            | MusicInputs.SamplerWindows | MusicInputs.ScoreCover | MusicInputs.ScoreInstrumental | MusicInputs.Loras,
        Stages = [Yue2StageSchema.Semantic, Yue2StageSchema.Acoustic, Yue2StageSchema.Decode],
        Decoders = [Yue2MusicModel.LegacyDecoder],
    };

    /// <inheritdoc/>
    public void ValidateRequest(MusicRequest request, string variant) => Yue2RequestMapping.Validate(request);
}
