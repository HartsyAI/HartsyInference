namespace HartsyInference.Engine;

/// <summary>Common location for engine-owned caches outside model snapshots.</summary>
internal static class EngineCache
{
    internal static string Resolve(string? path) => !string.IsNullOrWhiteSpace(path)
        ? Path.GetFullPath(path)
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "hartsyinference");
}
