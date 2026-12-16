namespace HartsyInference.Engine.Recipes;

/// <summary>One music family's recipe: the defaults its loader and pipeline run at, and the limits a request must
/// satisfy. The music counterpart of <see cref="IVideoRecipe"/>; the checkpoint loader stays in
/// <c>Audio/Music/MusicCatalog</c>.</summary>
public interface IMusicRecipe
{
    /// <summary>Short recipe name for diagnostics (the catalog family id).</summary>
    string Name { get; }

    /// <summary>Whether this recipe handles the family identified by <paramref name="familyId"/>.</summary>
    bool Matches(string familyId);

    /// <summary>The family-level defaults; for a family with variants, the values none of them override.</summary>
    MusicDefaults Defaults { get; }

    /// <summary>What this family can generate.</summary>
    MusicConstraints Constraints { get; }

    /// <summary>The variant ids whose defaults differ from <see cref="Defaults"/>; empty when the family has one set.</summary>
    IReadOnlyList<string> Variants => [];

    /// <summary>The defaults <paramref name="variant"/> runs at; the default is the family-level <see cref="Defaults"/>.</summary>
    MusicDefaults DefaultsFor(string variant) => Defaults;

    /// <summary>The limits <paramref name="variant"/> runs under; the default is the family-level <see cref="Constraints"/>.</summary>
    MusicConstraints ConstraintsFor(string variant) => Constraints;

    /// <summary>Names the variant a placed checkpoint file really is, read from its header alone, so the limits and inputs of that variant
    /// apply before the file is loaded; null when it is the family's own default or cannot be told. Never throws for a missing or unreadable file.</summary>
    string? VariantOf(string checkpointPath) => null;

    /// <summary>Checks the family's own values before any model loads: <see cref="ArgumentException"/> for a bad value, <see cref="NotSupportedException"/>
    /// for a combination the model cannot run. Only what needs neither a decoded source clip nor the loaded model. Called with the recipe defaults
    /// already applied and the resolved <paramref name="variant"/> (the name <see cref="VariantOf"/> gave a placed file, else the selector's; empty when unknown); the default accepts everything.</summary>
    void ValidateRequest(Requests.MusicRequest request, string variant)
    {
    }
}
