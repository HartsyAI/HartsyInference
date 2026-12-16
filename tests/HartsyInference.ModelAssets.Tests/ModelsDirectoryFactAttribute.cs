using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>A <see cref="FactAttribute"/> for a real checkpoint under a <c>Models</c> folder above the test binary,
/// reported as <i>skipped</i> when the file is not there. xunit 2.x has no runtime skip, so the skip is set at
/// discovery. With <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> it is never skipped: the test runs and its own assertion
/// fails on the missing file.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class ModelsDirectoryFactAttribute : FactAttribute
{
    /// <param name="relativePath">The file under <c>Models</c>, for example <c>CoLa3D/ss_flow_q8.pt</c>.</param>
    public ModelsDirectoryFactAttribute(string relativePath)
    {
        if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") != "1" && Find(relativePath) is null)
        {
            Skip = $"SKIPPED: Models/{relativePath} is not above the test directory; the real-weight check did not run.";
        }
    }

    /// <summary>The file at <c>Models/<paramref name="relativePath"/></c> in the nearest directory above the test
    /// binary that has it, or null.</summary>
    public static string? Find(string relativePath)
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string path = Path.Combine(dir.FullName, "Models", relativePath);
            if (File.Exists(path))
            {
                return path;
            }
        }
        return null;
    }
}
