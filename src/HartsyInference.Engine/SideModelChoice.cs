using HartsyInference.Core.Configuration;

namespace HartsyInference.Engine;

/// <summary>A side model with two builds: the default, and another that a setting selects in its place (a smaller download at a
/// precision cost, say). Unset, the setting means the default, except that an install holding only the other build keeps using it
/// (<see cref="ModelDownloader.EnsureSideModelSetAsync(SideModelChoice, Action{ModelAsset, double}?, CancellationToken)"/>) rather than
/// start a download nobody asked for. A catalog entry lists the default build's files; <see cref="SideModels.Selected"/> swaps them for
/// the other build's while the setting names it, so what is offered for download and what the recipe loads are the same build.</summary>
public sealed record SideModelChoice
{
    /// <summary>What the side model is, for messages.</summary>
    public required string Name { get; init; }

    /// <summary>The build a new install fetches and uses.</summary>
    public required SideModelSet Default { get; init; }

    /// <summary>The build used only when <see cref="Setting"/> names it, or when it alone is on disk and the setting is unset.</summary>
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

    /// <summary><paramref name="assets"/> with <see cref="Default"/>'s files replaced by <see cref="OptIn"/>'s, at the position of the
    /// first, when the setting names the other build and the list holds every file of the default; otherwise
    /// <paramref name="assets"/> itself.</summary>
    public IReadOnlyList<ModelAsset> Apply(IReadOnlyList<ModelAsset> assets)
    {
        ArgumentNullException.ThrowIfNull(assets);
        if (!ReferenceEquals(Named, OptIn) || !Default.Files.All(assets.Contains))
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
