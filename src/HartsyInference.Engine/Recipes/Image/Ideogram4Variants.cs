using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Ideogram 4 against Ideogram 4.6 dev. The 4.6 transformer carries a reference image projection the other lacks, so the weights
/// decide; a hint counts only where no header can be read. SwarmUI classes both as <c>ideogram-4</c>.</summary>
public static class Ideogram4Variants
{
    /// <summary>Text-to-image with a separate unconditional transformer (default).</summary>
    public static ModelVariant V4 { get; } = new ModelVariant
    {
        Id = "4",
        DisplayName = "Ideogram 4",
        StructuralMatch = probe => HasKey(probe.Keys, "embed_image_indicator.weight") && !HasKey(probe.Keys, Ideogram4Config.ReferenceMarker),
    };

    /// <summary>Editing and text-to-image in 12 steps with one transformer and no guidance.</summary>
    public static ModelVariant V46 { get; } = new ModelVariant
    {
        Id = "4.6-dev",
        DisplayName = "Ideogram 4.6 dev",
        HintAliases = [CatalogId, "ideogram4.6", "ideogram-4.6", "ideogram-4.6-dev"],
        StructuralMatch = probe => HasKey(probe.Keys, Ideogram4Config.ReferenceMarker),
    };

    /// <summary>The catalog id of the 4.6 entry.</summary>
    public const string CatalogId = "ideogram4.6-dev";

    /// <summary>The catalog <see cref="Ideogram4Recipe"/> declares.</summary>
    public static ModelVariantCatalog Catalog { get; } = new ModelVariantCatalog("ideogram4", V4, [V46, V4]);

    private static bool HasKey(IEnumerable<string> keys, string name) =>
        keys.Any(key => CheckpointConvertUtils.StripTransformerPrefix(key) == name);
}
