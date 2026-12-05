using HartsyInference.Engine.Variants;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>The Ming-Image builds a caller can name. Each variant is one release and one capability. No variant carries
/// structural, metadata or filename rules: the package resolver (<see cref="MingImagePackageResolver"/>) decides identity from
/// the manifest and the component configs, and an unidentified single file takes its variant from the caller only.</summary>
public static class MingImageVariants
{
    /// <summary>Ming-Image 0.2 Design: the text-to-image build and the family default.</summary>
    public static ModelVariant Design02 { get; } = new ModelVariant
    {
        Id = "0.2-design",
        DisplayName = "Ming-Image 0.2 Design",
        HintAliases = ["ming-image-0.2-design", "ming-0.2-design"],
    };

    /// <summary>Ming-Image 0.2 Design-Layer: layer decomposition. Identified, refused for generation.</summary>
    public static ModelVariant DesignLayer02 { get; } = new ModelVariant
    {
        Id = "0.2-design-layer",
        DisplayName = "Ming-Image 0.2 Design-Layer",
        HintAliases = ["ming-image-0.2-design-layer", "ming-0.2-design-layer"],
    };

    /// <summary>Ming-Image 0.1 Design: identified, refused for generation.</summary>
    public static ModelVariant Design01 { get; } = new ModelVariant
    {
        Id = "0.1-design",
        DisplayName = "Ming-Image 0.1 Design",
        HintAliases = ["ming-image-0.1-design", "ming-0.1-design"],
    };

    /// <summary>Ming-Image 0.1 Design-Layer: identified, refused for generation.</summary>
    public static ModelVariant DesignLayer01 { get; } = new ModelVariant
    {
        Id = "0.1-design-layer",
        DisplayName = "Ming-Image 0.1 Design-Layer",
        HintAliases = ["ming-image-0.1-design-layer", "ming-0.1-design-layer"],
    };

    /// <summary>The variants the family declares. The default is the only one a caller gets without naming a build, and the
    /// resolver never falls back to it for an unidentified file.</summary>
    public static ModelVariantCatalog Catalog { get; } = new ModelVariantCatalog("ming-image", Design02,
        [Design02, DesignLayer02, Design01, DesignLayer01]);

    /// <summary>The release and capability a variant names.</summary>
    public static (MingImageRelease Release, MingImageCapability Capability) Describe(ModelVariant variant) => variant.Id switch
    {
        "0.2-design" => (MingImageRelease.V0_2, MingImageCapability.Design),
        "0.2-design-layer" => (MingImageRelease.V0_2, MingImageCapability.DesignLayer),
        "0.1-design" => (MingImageRelease.V0_1, MingImageCapability.Design),
        "0.1-design-layer" => (MingImageRelease.V0_1, MingImageCapability.DesignLayer),
        _ => throw new ArgumentException($"'{variant.Id}' is not a Ming-Image variant.", nameof(variant)),
    };
}
