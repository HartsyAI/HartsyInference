using HartsyInference.ThreeD.Pipelines;

namespace HartsyInference.ThreeD.Tests;

/// <summary>Finds the real-checkpoint files the integration tests read, without failing when they are absent: the test attributes use it to report a test as skipped (with the place
/// that was looked in) instead of failed.</summary>
internal static class CheckpointLocator
{
    /// <summary>True under <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> (a mandatory campaign): a missing checkpoint must fail the test, not skip it.</summary>
    public static bool Required => Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1";

    /// <summary>The UniRig checkpoint at <paramref name="relativePath"/> under <c>HARTSY_UNIRIG_DIR</c>, or under <c>Models/3D/unirig</c> above the test directory; null when it is not there.</summary>
    public static string? UniRig(string relativePath)
    {
        string? root = Environment.GetEnvironmentVariable("HARTSY_UNIRIG_DIR");
        if (string.IsNullOrWhiteSpace(root))
        {
            DirectoryInfo? dir = new(AppContext.BaseDirectory);
            while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "Models", "3D", "unirig")))
            {
                dir = dir.Parent;
            }

            if (dir is null)
            {
                return null;
            }

            root = Path.Combine(dir.FullName, "Models", "3D", "unirig");
        }

        return UniRigPipeline.FindCheckpoint(root, relativePath);
    }

    /// <summary>The CoLa3D checkpoint <paramref name="fileName"/> in <c>Models/CoLa3D</c> above the test directory; null when it is not there.</summary>
    public static string? CoLa3D(string fileName)
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "Models", "CoLa3D")))
        {
            dir = dir.Parent;
        }

        string? path = dir is null ? null : Path.Combine(dir.FullName, "Models", "CoLa3D", fileName);
        return path is not null && File.Exists(path) ? path : null;
    }
}
