using Xunit;

namespace HartsyInference.Tests.Shared;

/// <summary>A <see cref="FactAttribute"/> reported as skipped where the temp folder's filesystem ignores case (Windows and macOS by default).
/// Probed once, at discovery, by creating a folder and looking it up in another case. A case-sensitive store (Linux) runs the test.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CaseSensitiveFactAttribute : FactAttribute
{
    private static readonly string? Unavailable = Probe();

    public CaseSensitiveFactAttribute()
    {
        if (Unavailable is not null)
        {
            Skip = $"SKIPPED: the filesystem ignores case here ({Unavailable}), so two folders differing only in case cannot exist. "
                + "The check ran on a case-sensitive filesystem only.";
        }
    }

    /// <summary>Why the filesystem is case-insensitive, or null when two folders differing only in case can exist.</summary>
    private static string? Probe()
    {
        string directory = Path.Combine(Path.GetTempPath(), "hartsy-case-probe-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string upper = Path.Combine(directory, "CASEPROBE");
            Directory.CreateDirectory(upper);
            return Directory.Exists(Path.Combine(directory, "caseprobe")) ? "a folder is found under another case" : null;
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
