using HartsyInference.Engine.Variants;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>LongCat-Image builds. Every one shares the 10 + 20 block DiT and its keys, so nothing structural tells them apart: a
/// hint (<c>-m longcat-image:dev</c>), <c>hartsy.model_id</c> or, as the logged last resort, the file name decides. SwarmUI has
/// one class, <c>longcat-image</c>, and no edit class. The edit builds also answer to their catalog ids.</summary>
public static class LongCatImageVariants
{
    /// <summary>Catalog id of the edit build, accepted as a hint (the registry resolves a catalog entry by its id).</summary>
    public const string EditCatalogId = "longcat-image-edit";

    /// <summary>Catalog id of the distilled edit build.</summary>
    public const string EditTurboCatalogId = "longcat-image-edit-turbo";

    /// <summary>Text-to-image base (default).</summary>
    public static ModelVariant Base { get; } = new ModelVariant { Id = "base", DisplayName = "LongCat-Image" };

    /// <summary>The mid-training checkpoint Meituan releases for fine-tuning; same architecture and sampling as <see cref="Base"/>.</summary>
    public static ModelVariant Dev { get; } = new ModelVariant { Id = "dev", DisplayName = "LongCat-Image-Dev", FilenameTokenSets = [["dev"]] };

    /// <summary>Instruction-based editing: a reference image's VAE latents ride behind the target tokens and its Qwen2.5-VL vision tokens join the prompt.</summary>
    public static ModelVariant Edit { get; } = new ModelVariant
    {
        Id = "edit",
        DisplayName = "LongCat-Image-Edit",
        HintAliases = [EditCatalogId],
        FilenameTokenSets = [["edit"]],
    };

    /// <summary>The 8-step distilled edit build (guidance 1, one forward per step).</summary>
    public static ModelVariant EditTurbo { get; } = new ModelVariant
    {
        Id = "edit-turbo",
        DisplayName = "LongCat-Image-Edit-Turbo",
        HintAliases = [EditTurboCatalogId],
        FilenameTokenSets = VariantTokens.DistilledWith("edit"),
    };

    /// <summary>The catalog <see cref="LongCatImageRecipe"/> declares.</summary>
    public static ModelVariantCatalog Catalog { get; } = new ModelVariantCatalog("longcat-image", Base, [EditTurbo, Edit, Dev, Base]);

    /// <summary>Whether <paramref name="variant"/> is an edit build.</summary>
    public static bool IsEdit(ResolvedModelVariant? variant) => variant is not null && (variant.Is(Edit) || variant.Is(EditTurbo));

    /// <summary>Whether <paramref name="variant"/> is the step-distilled edit build, whose scheduler shift is fixed at 1.15 and which samples without CFG.</summary>
    public static bool IsTurbo(ResolvedModelVariant? variant) => variant is not null && variant.Is(EditTurbo);
}
