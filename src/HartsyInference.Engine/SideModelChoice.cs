using HartsyInference.Core.Configuration;

namespace HartsyInference.Engine;

/// <summary>A side model with two builds: the default, and another that a setting selects in its place (a smaller download at a
/// precision cost, say). <see cref="Selected"/> is the one rule for which build is in use, and both sides read it: the recipe loads it
/// (<see cref="ModelDownloader.EnsureSideModelSetAsync(SideModelChoice, Action{ModelAsset, double}?, CancellationToken)"/>) and a
/// catalog entry, which lists the default build's files, is offered for download as it (<see cref="SideModels.Selected"/>).</summary>
public sealed record SideModelChoice
{
    /// <summary>What the side model is, for messages.</summary>
    public required string Name { get; init; }

    /// <summary>The build a new install fetches and uses.</summary>
    public required SideModelSet Default { get; init; }

    /// <summary>The build used when <see cref="Setting"/> names it, or when <see cref="OptInStandsIn"/>.</summary>
    public required SideModelSet OptIn { get; init; }

    /// <summary>The setting that names a build: <see cref="DefaultValue"/>, <see cref="OptInValue"/>, or unset.</summary>
    public required Knob<string?> Setting { get; init; }

    /// <summary>The value of <see cref="Setting"/> that names <see cref="Default"/>.</summary>
    public required string DefaultValue { get; init; }

    /// <summary>The value of <see cref="Setting"/> that names <see cref="OptIn"/>.</summary>
    public required string OptInValue { get; init; }

    /// <summary>One sentence on what <see cref="OptIn"/> costs against <see cref="Default"/>, for the warning shown when it stands in.</summary>
    public required string OptInCost { get; init; }

    /// <summary>The build <see cref="Setting"/> names, or null while it is unset. Values are matched ignoring case.</summary>
    /// <exception cref="ArgumentException">The setting holds a value that names neither build.</exception>
    public SideModelSet? Named
    {
        get
        {
            string? value = Setting.Value;
            if (string.IsNullOrWhiteSpace(value))
                return null;
            if (string.Equals(value, DefaultValue, StringComparison.OrdinalIgnoreCase))
                return Default;
            if (string.Equals(value, OptInValue, StringComparison.OrdinalIgnoreCase))
                return OptIn;
            throw new ArgumentException(
                $"{Setting.Id}='{value}' names no build of the {Name}. Use '{DefaultValue}' or '{OptInValue}', or leave it unset.");
        }
    }

    /// <summary>True when the setting is unset and <see cref="OptIn"/> is on disk while <see cref="Default"/> is not: an install
    /// that predates the default. It keeps the build it has rather than be handed a download nobody asked for.</summary>
    public bool OptInStandsIn => Named is null && !ModelDownloader.IsOnDisk(Default) && ModelDownloader.IsOnDisk(OptIn);

    /// <summary>The build in use: the one <see cref="Setting"/> names; unset, <see cref="OptIn"/> when
    /// <see cref="OptInStandsIn"/> and <see cref="Default"/> otherwise.</summary>
    public SideModelSet Selected => Named ?? (OptInStandsIn ? OptIn : Default);

    /// <summary><paramref name="assets"/> with <see cref="Default"/>'s files replaced by <see cref="OptIn"/>'s, at the position of the
    /// first, when <see cref="Selected"/> is the other build and the list holds every file of the default; otherwise
    /// <paramref name="assets"/> itself.</summary>
    public IReadOnlyList<ModelAsset> Apply(IReadOnlyList<ModelAsset> assets)
    {
        ArgumentNullException.ThrowIfNull(assets);
        if (!Default.Files.All(assets.Contains) || !ReferenceEquals(Selected, OptIn))
            return assets;
        List<ModelAsset> selected = new(assets.Count);
        bool placed = false;
        foreach (ModelAsset asset in assets)
        {
            if (!Default.Files.Contains(asset))
            {
                selected.Add(asset);
            }
            else if (!placed)
            {
                selected.AddRange(OptIn.Files);
                placed = true;
            }
        }
        return selected;
    }
}
