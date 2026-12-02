using HartsyInference.Core.Configuration;

namespace HartsyInference.Engine;

/// <summary>A side model with several builds (precision against download size, say), one of them the default and each named by a
/// value of one setting. <see cref="Pick"/> is the one rule for which build is in use, and both sides read it: the recipe loads it
/// (<see cref="ModelDownloader.EnsureSideModelSetAsync(SideModelChoice, Action{ModelAsset, double}?, CancellationToken)"/>) and a
/// catalog entry, which lists the default build's files, is offered for download as it (<see cref="SideModels.Selected"/>).</summary>
public sealed record SideModelChoice
{
    /// <summary>What the side model is, for messages.</summary>
    public required string Name { get; init; }

    /// <summary>The setting that names a build by its <see cref="SideModelBuild.Value"/>; unset leaves <see cref="Pick"/> to decide.</summary>
    public required Knob<string?> Setting { get; init; }

    /// <summary>Every build. The first is the default: the one a new install fetches and uses.</summary>
    public required IReadOnlyList<SideModelBuild> Builds { get; init; }

    /// <summary>The <see cref="SideModelBuild.Value"/> of the build installs held before the default existed, or null when there is
    /// none. Such an install keeps that build while the setting is unset (<see cref="SideModelPick.LegacyOnDisk"/>).</summary>
    public string? LegacyValue { get; init; }

    /// <summary>One sentence on what the legacy build costs against the default, for the warning shown when it stands in.</summary>
    public string LegacyCost { get; init; } = "";

    /// <summary>The build a new install fetches and uses.</summary>
    public SideModelBuild Default => Builds[0];

    /// <summary>The build <see cref="LegacyValue"/> names, or null.</summary>
    public SideModelBuild? Legacy => LegacyValue is null ? null : Find(LegacyValue);

    /// <summary>The build <see cref="Setting"/> names, or null while it is unset.</summary>
    /// <exception cref="ArgumentException">The setting holds a value that names no build.</exception>
    public SideModelBuild? Named
    {
        get
        {
            string? value = Setting.Value;
            if (string.IsNullOrWhiteSpace(value))
                return null;
            return Find(value.Trim()) ?? throw new ArgumentException(
                $"{Setting.Id}='{value}' names no build of the {Name}. Use one of "
                + $"{string.Join(", ", Builds.Select(build => $"'{build.Value}'"))}, or leave it unset.");
        }
    }

    /// <summary>The build in use: the one <see cref="Setting"/> names. Unset, the default, except that an install with the legacy
    /// build on disk and the default not there keeps the legacy build rather than be handed a download nobody asked for.</summary>
    public SideModelBuild Selected => Pick().Build;

    /// <summary><see cref="Selected"/>, with why it is the one.</summary>
    public (SideModelBuild Build, SideModelPick Why) Pick()
    {
        if (Named is { } named)
            return (named, SideModelPick.Named);
        if (Legacy is { } legacy && !ModelDownloader.IsOnDisk(Default.Set) && ModelDownloader.IsOnDisk(legacy.Set))
            return (legacy, SideModelPick.LegacyOnDisk);
        return (Default, SideModelPick.Default);
    }

    /// <summary><paramref name="assets"/> with the default build's files replaced by those of <see cref="Selected"/>, at the position
    /// of the first, when another build is in use and the list holds every file of the default; otherwise
    /// <paramref name="assets"/> itself.</summary>
    public IReadOnlyList<ModelAsset> Apply(IReadOnlyList<ModelAsset> assets)
    {
        ArgumentNullException.ThrowIfNull(assets);
        IReadOnlyList<ModelAsset> defaults = Default.Set.Files;
        if (!defaults.All(assets.Contains))
            return assets;
        SideModelBuild selected = Selected;
        if (ReferenceEquals(selected, Default))
            return assets;
        List<ModelAsset> result = new(assets.Count);
        bool placed = false;
        foreach (ModelAsset asset in assets)
        {
            if (!defaults.Contains(asset))
            {
                result.Add(asset);
            }
            else if (!placed)
            {
                result.AddRange(selected.Set.Files);
                placed = true;
            }
        }
        return result;
    }

    private SideModelBuild? Find(string value) =>
        Builds.FirstOrDefault(build => string.Equals(build.Value, value, StringComparison.OrdinalIgnoreCase));
}
