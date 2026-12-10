namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>A fact that is reported as skipped, with the reason, when its file is not on this machine (the repo's skip convention for local weights).</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
public sealed class RequiresFileFactAttribute : FactAttribute
{
    public RequiresFileFactAttribute(string directory, string fileName)
    {
        string path = Path.Combine(directory, fileName);
        if (!File.Exists(path)) Skip = $"SKIPPED: {path} is not on this machine; the real-header check did not run.";
    }
}
