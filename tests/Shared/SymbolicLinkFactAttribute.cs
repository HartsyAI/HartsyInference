using Xunit;

namespace HartsyInference.Tests.Shared;

/// <summary>A <see cref="FactAttribute"/> reported as skipped where this process cannot create a symbolic link (Windows without admin rights or
/// developer mode). Probed once, at discovery, by creating and deleting a link in the temp folder.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class SymbolicLinkFactAttribute : FactAttribute
{
    private static readonly string? Unavailable = Probe();

    public SymbolicLinkFactAttribute()
    {
        if (Unavailable is not null)
        {
            Skip = $"SKIPPED: this process cannot create a symbolic link ({Unavailable}); on Windows that needs admin rights or developer mode. "
                + "The real-link check did not run.";
        }
    }

    /// <summary>Why a link cannot be created here, or null when one can.</summary>
    private static string? Probe()
    {
        string directory = Path.Combine(Path.GetTempPath(), "hartsy-link-probe-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string target = Path.Combine(directory, "target");
            File.WriteAllText(target, "x");
            File.CreateSymbolicLink(Path.Combine(directory, "link"), target);
            return null;
        }
        catch (Exception error) when (error is UnauthorizedAccessException or IOException or PlatformNotSupportedException)
        {
            return error.Message;
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
