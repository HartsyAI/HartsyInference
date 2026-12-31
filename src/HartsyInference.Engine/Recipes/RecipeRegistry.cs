namespace HartsyInference.Engine.Recipes;

/// <summary>The registry of architecture recipes. Services resolve a checkpoint's family id (catalog slug) to the
/// matching recipe here; families whose recipe has been lifted are drivable, the rest resolve to null (and the caller
/// surfaces a clear not-yet-wired error). One place to register every family as it lands.</summary>
public static class RecipeRegistry
{
    // Resolve walks an immutable snapshot; Register swaps in a new one under the lock, so neither sees a half-done change.
    private static readonly object _registerLock = new();
    private static IArchitectureRecipe[] _recipes = [.. Validated(BuildDefaults())];

    /// <summary>The families this build ships, captured before <see cref="Register"/> can add to them —
    /// a catalogue-wide invariant must not be widened by a recipe a test or an out-of-tree package registered
    /// at runtime, and there is no unregister to undo one.</summary>
    public static IReadOnlyList<string> DefaultNames { get; } = [.. _recipes.Select(r => r.Name)];

    /// <summary>The recipe that handles <paramref name="familyId"/>, or null when none is registered yet.</summary>
    public static IArchitectureRecipe? Resolve(string familyId)
    {
        foreach (IArchitectureRecipe recipe in Volatile.Read(ref _recipes))
        {
            if (recipe.Matches(familyId))
                return recipe;
        }
        return null;
    }

    /// <summary>Registers an additional recipe (last-registered wins on ties). Used by tests and out-of-tree families.</summary>
    public static void Register(IArchitectureRecipe recipe)
    {
        ArgumentNullException.ThrowIfNull(recipe);
        IReadOnlyList<string> problems = RecipeRegistryValidator.Problems(recipe);
        if (problems.Count > 0)
        {
            throw new ArgumentException($"Recipe '{recipe.Name}' is invalid: {string.Join(" ", problems)}", nameof(recipe));
        }
        lock (_registerLock)
        {
            Volatile.Write(ref _recipes, [recipe, .. _recipes]);
        }
    }

    /// <summary>The architectures a lifted recipe currently covers.</summary>
    public static IReadOnlyCollection<string> RegisteredNames => Volatile.Read(ref _recipes).Select(r => r.Name).ToList();

    /// <summary>Refuses to serve a built-in registry whose declarations break their own contract.</summary>
    private static List<IArchitectureRecipe> Validated(List<IArchitectureRecipe> recipes)
    {
        RecipeRegistryValidator.ThrowIfInvalid(recipes);
        return recipes;
    }

    private static List<IArchitectureRecipe> BuildDefaults() => new List<IArchitectureRecipe>
    {
        new Image.SdxlRecipe(),
        new Image.SdxlRefinerRecipe(),
        new Image.ZImageRecipe(),
        new Image.ChromaRecipe(),
        new Image.Sd15Recipe(),
        new Image.Sd3Recipe(),
        new Image.AuraFlowRecipe(),
        new Image.FLiteRecipe(),
        new Image.Flux1Recipe(),
        new Image.Flux2Recipe(),
        new Image.Flux3Recipe(),
        new Image.DreamLite2Recipe(),
        new Image.MossImageRecipe(),
        new Image.Lumina2Recipe(),
        new Image.QwenImageRecipe(),
        new Image.QwenImage21Recipe(),
        new Image.HunyuanImageRecipe(),
        new Image.OmniGen2Recipe(),
        new Image.Krea2Recipe(),
        new Image.MiniMaxH3ImageRecipe(),
        new Image.MageFlowRecipe(),
        new Image.LongCatImageRecipe(),
        new Image.OvisImageRecipe(),
        new Image.HiDreamRecipe(),
        new Image.Ideogram4Recipe(),
        new Image.ErnieImageRecipe(),
        new Image.Kandinsky5Recipe(),
        new Image.AnimaRecipe(),
        new Image.LanceImageRecipe(),
        new Image.ChromaRadianceRecipe(),
        new Image.ZetaChromaRecipe(),
        new Image.BooguImageRecipe(),
        new Image.LensRecipe(),
        new Image.Fibo2Recipe(),
        new Image.MingImageRecipe(),
    };
}
