using HartsyInference.ThreeD.Models.Grog3D;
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
