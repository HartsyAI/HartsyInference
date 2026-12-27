namespace HartsyInference.LLM.Tests;

/// <summary>Resolves the PTX copied to the test output by the CUDA project.</summary>
internal static class CudaPtxDirectory
{
    public static string Resolve() => Path.Combine(AppContext.BaseDirectory, "Ptx");
}
