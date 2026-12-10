namespace HartsyInference.Diffusion.Models.Duo;

/// <summary>The Intent row counts a run folder holds: the shared rows, and the body rows of each block in order. Also how the folder gives the
/// reference: <see cref="ReferenceImage"/> is the full path of a portrait it names (<c>referenceImage</c>), and <see cref="ReferenceLatent"/> is
/// whether it names pre-encoded reference rows (<c>referenceVideo</c>). A folder names at most one of the two.</summary>
internal sealed record DuoRunShape(int SharedRows, IReadOnlyList<int> BodyRows)
{
    public string? ReferenceImage { get; init; }

    public bool ReferenceLatent { get; init; }
}
