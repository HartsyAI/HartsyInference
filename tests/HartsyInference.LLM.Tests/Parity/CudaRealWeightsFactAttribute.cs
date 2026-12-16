using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A fact that needs a CUDA device and the real weights named by environment variables (each an existing file); skipped, with the reason, otherwise.</summary>
public sealed class CudaRealWeightsFactAttribute : FactAttribute
{
    public CudaRealWeightsFactAttribute(params string[] environmentVariables)
    {
        Skip = DeviceProbe.CudaSkipReason(1);
        if (Skip is not null) return;
        foreach (string name in environmentVariables)
        {
            string? path = Environment.GetEnvironmentVariable(name);
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            {
                Skip = $"SKIPPED: {name} is unset or not an existing file; real-weight check did not run.";
                return;
            }
        }
    }
}
