namespace HartsyInference.ThreeD.Pipelines;

/// <summary>What a stage file was made from: a readable account of the inputs (photos, weight files, seed, sampler) and its digest. A stage file is read only when its digest equals the one the
/// run computes, so another seed, other photos, other steps or other weights are refused and never answered with an old result.</summary>
/// <param name="Digest">SHA-256 of <paramref name="Settings"/>, in hex.</param>
/// <param name="Settings">The inputs the stage's result depends on, including those of every stage before it.</param>
public readonly record struct Grog3DStageKey(string Digest, string Settings);
