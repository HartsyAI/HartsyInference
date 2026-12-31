namespace HartsyInference.Engine.Recipes;

/// <summary>The registry of music recipes, the audio counterpart of <see cref="VideoRecipeRegistry"/>: one place to
/// register every music family, validated when it loads.</summary>
public static class MusicRecipeRegistry
{
    // Resolve walks an immutable snapshot; Register swaps in a new one under the lock, so neither sees a half-done change.
    private static readonly object _registerLock = new();
    private static IMusicRecipe[] _recipes = [.. Validated(BuildDefaults())];

    /// <summary>The families this build ships, captured before <see cref="Register"/> can add to them.</summary>
    public static IReadOnlyList<string> DefaultNames { get; } = [.. _recipes.Select(r => r.Name)];

    /// <summary>The recipe that handles <paramref name="familyId"/>, or null when none is registered.</summary>
    public static IMusicRecipe? Resolve(string familyId)
    {
        foreach (IMusicRecipe recipe in Volatile.Read(ref _recipes))
        {
            if (recipe.Matches(familyId))
                return recipe;
        }
        return null;
    }

    /// <summary>The longest clip <paramref name="familyId"/> renders, for a loader that clamps to the same number the request check enforces.</summary>
    internal static double MaxDurationSeconds(string familyId) =>
        Resolve(familyId)?.Constraints.MaxDurationSeconds
        ?? throw new InvalidOperationException($"The music family '{familyId}' declares no duration limit.");

    /// <summary>Registers an additional recipe (last-registered wins on ties).</summary>
    public static void Register(IMusicRecipe recipe)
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

    /// <summary>The music families a recipe currently covers.</summary>
    public static IReadOnlyCollection<string> RegisteredNames => Volatile.Read(ref _recipes).Select(r => r.Name).ToList();

    /// <summary>Refuses to serve a built-in registry whose declarations break their own contract.</summary>
    private static List<IMusicRecipe> Validated(List<IMusicRecipe> recipes)
    {
        RecipeRegistryValidator.ThrowIfInvalid(recipes);
        return recipes;
    }

    private static List<IMusicRecipe> BuildDefaults() => new List<IMusicRecipe>
    {
        new Music.MusicGenMusicRecipe("musicgen"),
        new Music.MusicGenMusicRecipe("audiogen"),
        new Music.AceStepMusicRecipe(),
        new Music.AceFlashMusicRecipe(),
        new Music.YueMusicRecipe(),
        new Music.GroovaMusicRecipe(),
        new Music.Yue2MusicRecipe(),
        new Music.HeartMulaMusicRecipe(),
        new Music.MiniMaxMusic3MusicRecipe(),
        new Music.StableAudioMusicRecipe(),
        new Music.StableAudioOpen1MusicRecipe(),
        new Music.ControlFoleyMusicRecipe(),
    };
}
