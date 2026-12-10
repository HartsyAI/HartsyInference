using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>A catalog id is what <c>-m</c> takes, and the family a catalog selection resolves to is that id. A recipe that
/// serves the entry has to list the id in its <c>Matches</c>, or the selection stops at "has no registered recipe"
/// before any file is read (as <c>qwen-image-layered</c> did).</summary>
public sealed class CatalogRecipeResolutionTests
{
    /// <summary>Image catalog ids no registered recipe serves yet, by name, so a new one is still caught.</summary>
    private static readonly HashSet<string> KnownUnresolvedImage = new(StringComparer.OrdinalIgnoreCase)
    {
    };

    /// <summary>Video catalog ids no registered recipe serves yet, by name.</summary>
    private static readonly HashSet<string> KnownUnresolvedVideo = new(StringComparer.OrdinalIgnoreCase)
    {
        // Cosmos-Predict1 Video2World has model code in HartsyInference.Video but no IVideoRecipe yet, so -m on these ids
        // stops at "has no registered video recipe". A missing recipe, not a missing Matches alias.
        "cosmos-predict1-5b-v2w",
        "cosmos-predict1-13b-v2w",
    };

    [Fact]
    public void EveryImageCatalogId_ResolvesToARegisteredImageRecipe()
    {
        List<string> unresolved = [.. ModelCatalog.ForModality(Modality.Image)
            .Where(entry => RecipeRegistry.Resolve(InferenceEngine.ResolveFamilyId(Spec(entry))) is null)
            .Select(entry => entry.Id)];

        Assert.Equal(Sorted(KnownUnresolvedImage), Sorted(unresolved));
    }

    [Fact]
    public void EveryVideoCatalogId_ResolvesToARegisteredVideoRecipe()
    {
        List<string> unresolved = [.. ModelCatalog.ForModality(Modality.Video)
            .Where(entry => RecipeResolution.ResolveVideo(Spec(entry)).Recipe is null)
            .Select(entry => entry.Id)];

        Assert.Equal(Sorted(KnownUnresolvedVideo), Sorted(unresolved));
    }

    private static ModelSpec Spec(CatalogEntry entry) => new() { Requested = entry.Id, Modality = entry.Modality, Catalog = entry };

    private static List<string> Sorted(IEnumerable<string> ids) => [.. ids.Order(StringComparer.OrdinalIgnoreCase)];
}
