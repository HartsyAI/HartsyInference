using HartsyInference.Core.Exceptions;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>What a stage bundle says about itself, checked as completely as a resume checks it: for a tool that has to look inside one (the command line keeps a bundle's seed, a batch
/// lists the stages it holds) without knowing a family.</summary>
/// <param name="Family">The family that made it.</param>
/// <param name="Stages">The stages it holds, in run order.</param>
/// <param name="ResumeStages">The stages a resume can start at.</param>
/// <param name="Checkpoint">The checkpoint file's name, size and header hash as text.</param>
/// <param name="EngineVersion">The engine that wrote it.</param>
/// <param name="Request">The request as it ran, by field name.</param>
public sealed record StageBundleInfo(string Family, IReadOnlyList<string> Stages, IReadOnlyList<string> ResumeStages, string Checkpoint, string EngineVersion,
    IReadOnlyDictionary<string, string> Request)
{
    /// <summary>Reads and checks <paramref name="bundle"/> against the schema of the family it names.</summary>
    /// <exception cref="StageBundleException">The bytes are damaged, made by a family this engine does not know, or hold something the family cannot continue from.</exception>
    public static StageBundleInfo Read(byte[] bundle)
    {
        ArgumentNullException.ThrowIfNull(bundle);
        string family = StageBundleCodec.PeekFamily(bundle);
        StageSchema schema = (MusicCatalog.TryResolve(family)?.StageSchema)
            ?? throw new StageBundleException($"The stage bundle was made by the '{family}' family, which this engine does not know how to resume.");
        StageBundle read = StageBundleCodec.Read(schema, bundle);
        IReadOnlyList<string> resumes = [.. schema.Outputs.Take(read.Outputs.Held.Count).Select(output => output.ResumeStage)];
        return new StageBundleInfo(read.Family, read.Outputs.Held, resumes, $"{read.Checkpoint.FileName} ({read.Checkpoint.Size} bytes)", read.EngineVersion, read.Request);
    }
}
