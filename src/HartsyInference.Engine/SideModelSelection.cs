namespace HartsyInference.Engine;

/// <summary>The build of a <see cref="SideModelChoice"/> a load uses: which one, why, and its files on disk in load order.</summary>
/// <param name="Build">The build in use.</param>
/// <param name="Why">Why it is the one.</param>
/// <param name="Paths">Its files, in load order.</param>
/// <param name="Notice">The one line logged for this load: the build and the reason, and for an older build that stands in, what to
/// set to change that. A warning when <see cref="Why"/> is <see cref="SideModelPick.LegacyOnDisk"/>, information otherwise.</param>
public sealed record SideModelSelection(SideModelBuild Build, SideModelPick Why, IReadOnlyList<string> Paths, string Notice)
{
    /// <summary>The build and the reason as one short text for a run record, such as <c>fp8 (default)</c>.</summary>
    public string Describe() => Why switch
    {
        SideModelPick.Named => $"{Build.Value} (named)",
        SideModelPick.LegacyOnDisk => $"{Build.Value} (on disk, default absent)",
        _ => $"{Build.Value} (default)",
    };
}
