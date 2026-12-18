namespace HartsyInference.Engine.Audio;

/// <summary>What a run produced stage by stage, in the form a bundle stores.</summary>
/// <param name="Held">The stages whose output is here, a leading run of the schema's outputs.</param>
/// <param name="ScoreText">The score the run used, as text; null for a family or a run with none.</param>
/// <param name="Arrays">The arrays of the held stages, by name.</param>
/// <param name="Limits">Which limits the run hit and how much room it had, as the family reports them.</param>
internal sealed record StageOutputs(IReadOnlyList<string> Held, string? ScoreText, IReadOnlyDictionary<string, StageArray> Arrays,
    IReadOnlyDictionary<string, string> Limits);
