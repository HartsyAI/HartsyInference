using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Audio;

/// <summary>A saved run, read or ready to write: what made it, the request as it ran, and its stage outputs.</summary>
/// <param name="FormatVersion">The bundle format; <see cref="StageBundleCodec.CurrentVersion"/> when written now.</param>
/// <param name="Family">The family that made it.</param>
/// <param name="Checkpoint">The checkpoint file it was made with: name, size and header hash, never a folder.</param>
/// <param name="EngineVersion">The engine that wrote it.</param>
/// <param name="Request">The request as it ran, defaults filled in, by field name; no binary input and no folder.</param>
/// <param name="Outputs">What the stages produced.</param>
internal sealed record StageBundle(int FormatVersion, string Family, CheckpointIdentity Checkpoint, string EngineVersion,
    IReadOnlyDictionary<string, string> Request, StageOutputs Outputs);
