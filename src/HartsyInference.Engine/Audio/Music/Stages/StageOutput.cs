namespace HartsyInference.Engine.Audio;

/// <summary>What one stage of a run leaves in a bundle, and the stage that continues from it.</summary>
/// <param name="Name">The stage that produced it (<c>score</c> for a score).</param>
/// <param name="ResumeStage">The stage a resume that starts from this output runs first.</param>
/// <param name="Arrays">The arrays the stage holds; empty arrays are allowed.</param>
/// <param name="CarriesScore">The stage also holds the score as text.</param>
internal sealed record StageOutput(string Name, string ResumeStage, IReadOnlyList<StageArraySpec> Arrays, bool CarriesScore = false);
