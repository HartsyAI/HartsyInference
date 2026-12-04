using Xunit;

namespace HartsyInference.Tests.Shared;

/// <summary>A <see cref="FactAttribute"/> that is reported as <i>skipped</i> (never passed) when a local file is absent. Use it with
/// <c>[Trait("Category", "Integration")]</c> for a test that reads a real checkpoint on this PC. xunit 2.x has no runtime skip, so the
/// skip is set at discovery. Absence is not evidence: the skip message says so.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class PresentFileFactAttribute : FactAttribute
{
    /// <param name="path">The file the test needs. Checked once, at discovery.</param>
    public PresentFileFactAttribute(string path)
    {
        if (!File.Exists(path))
        {
            Skip = $"SKIPPED: '{path}' is not on this machine; the real-file check did not run.";
        }
    }
}
