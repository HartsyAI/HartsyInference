using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Requests;

/// <summary>The knobs of a Grog3D reconstruction; the defaults are the release's validated recipe.</summary>
public sealed record Grog3DOptions
{
    /// <summary>The seed of the scene's noise; the same photos and seed give the same mesh.</summary>
    public long Seed { get; init; }

    /// <summary>Overrides the structure flow's step count (12 in the release); null keeps the release's.</summary>
    public int? StructureSteps { get; init; }

    /// <summary>Overrides the geometry flow's step count (12 in the release); null keeps the release's.</summary>
    public int? GeometrySteps { get; init; }

    /// <summary>Repair the mesh (fill holes, remesh the narrow band, decimate to <see cref="TargetFaces"/>); off returns the decoder's mesh as it is.</summary>
    public bool Repair { get; init; } = true;

    /// <summary>The face count the repaired mesh is simplified to (upstream's <c>POSTPROCESS_FACES</c>).</summary>
    public int TargetFaces { get; init; } = Grog3DRelease.TargetFaces;

    /// <summary>Where each stage keeps its result. A stage whose file exists is not run again (the scene's points and tokens, the sampled structure, the shape latent), so a failed run restarts
    /// at the stage that failed and a bigger card can take the files from a smaller one. Null keeps nothing. With a store, <c>photos</c> may be empty once the scene and tokens are stored.</summary>
    public Grog3DStageStore? Store { get; init; }

    /// <summary>Compare each shape-decoder level's memory bound with what the device has left before the level runs, and stop with a message that names both instead of running out of memory. On
    /// by default; a backend that reports no memory (the CPU) is never stopped.</summary>
    public bool CheckDecodeMemory { get; init; } = true;

    /// <summary>Receives a line for each decision worth reading in a log: stages taken from the store, the shape decoder's per-level sizes and bounds.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>Refuses a setting the run would only trip over after its stages: a step count below one, a target face count outside what the repair takes.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A step count or the target face count is out of range.</exception>
    public void Validate()
    {
        _ = StructureSampler();
        _ = GeometrySampler();
        if (Repair)
        {
            Grog3DMeshRepair.RequireTargetFaces(TargetFaces);
        }
    }

    /// <summary>The structure flow's sampler, with <see cref="StructureSteps"/> applied.</summary>
    public FlowSamplerParams StructureSampler() => WithSteps(Grog3DRelease.StructureSampler, StructureSteps);

    /// <summary>The geometry flow's sampler, with <see cref="GeometrySteps"/> applied.</summary>
    public FlowSamplerParams GeometrySampler() => WithSteps(Grog3DRelease.GeometrySampler, GeometrySteps);

    private static FlowSamplerParams WithSteps(FlowSamplerParams release, int? steps)
    {
        if (steps is null)
        {
            return release;
        }

        if (steps < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(steps), steps, "A sampler takes at least one step.");
        }

        return release with { Steps = steps.Value };
    }
}
