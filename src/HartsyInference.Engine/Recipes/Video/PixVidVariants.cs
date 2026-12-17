using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>PixVid's text-to-video models by the size they generate, which the patch size tells: 16 pixels for the 480p models, 32 for 960p.</summary>
public static class PixVidVariants
{
    /// <summary>The 480p models, 1.3B and 14B (default).</summary>
    public static ModelVariant P480 { get; } = new ModelVariant { Id = "480p", DisplayName = "PixVid 480p" };

    /// <summary>The 14B model for 1664x960 clips.</summary>
    public static ModelVariant P960 { get; } = new ModelVariant
    {
        Id = "960p",
        DisplayName = "PixVid 960p",
        StructureRequired = true,
        StructuralMatch = probe => probe.Shapes.Any(entry => entry.Key.EndsWith("w_x.weight", StringComparison.Ordinal) && Is960(entry.Value)),
    };

    /// <summary>The catalog <see cref="PixVidRecipe"/> declares.</summary>
    public static ModelVariantCatalog Catalog { get; } = new ModelVariantCatalog("pixvid", P480, [P960, P480]);

    // The world model has 32-pixel patches too, on a narrower transformer.
    private static bool Is960(TensorShape patches) => patches.Rank == 5 && patches[0] == 5120 && patches[4] == 32;
}
