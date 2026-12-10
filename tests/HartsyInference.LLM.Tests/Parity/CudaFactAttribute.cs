using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A <see cref="FactAttribute"/> reported as skipped (never passed) when the CUDA devices it needs do not open. Skips with a reason
/// rather than returning early, so a one-GPU machine reports a multi-device test as skipped.</summary>
public sealed class CudaFactAttribute : FactAttribute
{
    /// <param name="devices">CUDA devices the test needs.</param>
    public CudaFactAttribute(int devices = 1)
    {
        Skip = DeviceProbe.CudaSkipReason(devices);
    }
}
