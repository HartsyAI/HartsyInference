using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A <see cref="FactAttribute"/> reported as skipped (never passed) when the CUDA devices it needs do not open. Skips with a reason
/// rather than returning early, so a one-GPU machine reports a multi-device test as skipped.</summary>
public sealed class CudaFactAttribute : FactAttribute
{
    /// <param name="devices">CUDA devices the test needs.</param>
    /// <param name="refusedAllocations">The test needs the driver to refuse an allocation past the free device memory. A Windows (WDDM)
    /// driver can place it in host memory instead (the RTX 3060 here did, with 1 MiB free), so such a test is skipped there.</param>
    public CudaFactAttribute(int devices = 1, bool refusedAllocations = false)
    {
        Skip = DeviceProbe.CudaSkipReason(devices)
            ?? (refusedAllocations && OperatingSystem.IsWindows()
                ? "Needs a driver that refuses an allocation past the free device memory; a Windows (WDDM) driver may page it to the host."
                : null);
    }
}
