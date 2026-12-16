using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A <see cref="FactAttribute"/> reported as skipped (never passed) when the CUDA devices it needs do not open. Skips with a reason
/// rather than returning early, so a one-GPU machine reports a multi-device test as skipped.</summary>
public sealed class CudaFactAttribute : FactAttribute
{
    /// <summary>Set to 1 to run the tests that fill the whole device: only on a GPU nothing else uses for the run.</summary>
    public const string ExclusiveGpuVariable = "HARTSY_GPU_EXCLUSIVE";

    /// <param name="devices">CUDA devices the test needs.</param>
    /// <param name="exclusiveRefusingGpu">The test fills the device and needs the driver to refuse an allocation past the free memory. It runs
    /// only when <see cref="ExclusiveGpuVariable"/> is 1 (another process on the GPU would fail, or free memory under it) and not under a
    /// WDDM driver (Windows or WSL), which can place such an allocation in host memory instead (the RTX 3060 here did, with 1 MiB free).</param>
    public CudaFactAttribute(int devices = 1, bool exclusiveRefusingGpu = false)
    {
        Skip = DeviceProbe.CudaSkipReason(devices) ?? (exclusiveRefusingGpu ? ExclusiveSkipReason() : null);
    }

    private static string? ExclusiveSkipReason()
    {
        if (OperatingSystem.IsWindows() || IsWsl())
            return "Needs a driver that refuses an allocation past the free device memory; a WDDM driver (Windows, WSL) may page it to the host.";
        return Environment.GetEnvironmentVariable(ExclusiveGpuVariable) == "1"
            ? null
            : $"Fills the whole device; runs only with {ExclusiveGpuVariable}=1 on a GPU nothing else uses for the run.";
    }

    private static bool IsWsl()
    {
        if (!OperatingSystem.IsLinux()) return false;
        try
        {
            return File.ReadAllText("/proc/version").Contains("microsoft", StringComparison.OrdinalIgnoreCase);
        }
        catch (IOException)
        {
            return false;
        }
    }
}
