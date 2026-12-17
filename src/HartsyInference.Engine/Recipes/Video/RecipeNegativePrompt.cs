namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The negative prompt a video recipe runs with when the caller gives none.</summary>
internal static class RecipeNegativePrompt
{
    /// <summary>The request's own negative, or the family's upstream default when it is null or blank. Blank counts as not given
    /// because hosts such as SwarmUI send an unset negative as an empty string, and upstream references test it as falsy.</summary>
    internal static string OrDefault(string? requested, string upstreamDefault) =>
        string.IsNullOrWhiteSpace(requested) ? upstreamDefault : requested;
}
