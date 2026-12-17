namespace HartsyInference.Engine.Recipes;

/// <summary>The registry of video architecture recipes — the video counterpart of <see cref="RecipeRegistry"/>.
/// One place to register every video family as it lands.</summary>
public static class VideoRecipeRegistry
{
    // Resolve walks an immutable snapshot; Register swaps in a new one under the lock, so neither sees a half-done change.
    private static readonly object _registerLock = new();
    private static IVideoRecipe[] _recipes = [.. Validated(BuildDefaults())];

    /// <summary>The families this build ships, captured before <see cref="Register"/> can add to them —
    /// a catalogue-wide invariant must not be widened by a recipe a test or an out-of-tree package registered
    /// at runtime, and there is no unregister to undo one.</summary>
    public static IReadOnlyList<string> DefaultNames { get; } = [.. _recipes.Select(r => r.Name)];

    /// <summary>The recipe that handles <paramref name="familyId"/>, or null when none is registered yet.</summary>
    public static IVideoRecipe? Resolve(string familyId)
    {
        foreach (IVideoRecipe recipe in Volatile.Read(ref _recipes))
        {
            if (recipe.Matches(familyId))
                return recipe;
        }
        return null;
    }

    /// <summary>Registers an additional recipe (last-registered wins on ties).</summary>
    public static void Register(IVideoRecipe recipe)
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

    /// <summary>The video families a lifted recipe currently covers.</summary>
    public static IReadOnlyCollection<string> RegisteredNames => Volatile.Read(ref _recipes).Select(r => r.Name).ToList();

    /// <summary>Refuses to serve a built-in registry whose declarations break their own contract.</summary>
    private static List<IVideoRecipe> Validated(List<IVideoRecipe> recipes)
    {
        RecipeRegistryValidator.ThrowIfInvalid(recipes);
        return recipes;
    }

    private static List<IVideoRecipe> BuildDefaults() => new List<IVideoRecipe>
    {
        // The Wan compat classes are shared by the plain backbone and the VACE / Animate / S2V conditioning variants;
        // WanVideoRecipe sniffs the checkpoint header and delegates, and the variants are also directly addressable.
        new Video.WanVideoRecipe("wan"),
        new Video.WanVideoRecipe(Video.WanVideoRecipe.Wan22_5BCompatClassId),
        new Video.WanVideoRecipe(Video.WanVideoRecipe.Wan21_1_3BCompatClassId),
        new Video.WanVideoRecipe(Video.WanVideoRecipe.Wan21_14BCompatClassId),
        new Video.WanVaceRecipe(),
        new Video.WanAnimateRecipe(),
        new Video.WanAnimate2Recipe(),
        new Video.WanS2VRecipe(),
        new Video.BerniniRecipe(),
        new Video.LtxVideoRecipe(),
        new Video.LtxVideo2Recipe(),
        // Separate registration because the distilled 2.5 sampling contract is indistinguishable from dev in the
        // checkpoint — the model id is the only thing carrying that intent.
        new Video.LtxVideo2Recipe(distilled: true),
        new Video.LanceVideoRecipe(),
        new Video.Kandinsky5VideoRecipe(),
        new Video.HunyuanVideoRecipe(),
        new Video.MovieRollRecipe(),
        new Video.FastFramesRecipe(),
        new Video.PixVidRecipe(),
        new Video.MiniMaxH3Recipe(),
        new Video.DuoRecipe(),
        new Video.DuoRecipe(distilled: true),
        new Video.LongCatVideoRecipe(),
        new Video.LongCatVideoDistilledRecipe(),
        new Video.LongCatAvatarRecipe(),
    };
}
