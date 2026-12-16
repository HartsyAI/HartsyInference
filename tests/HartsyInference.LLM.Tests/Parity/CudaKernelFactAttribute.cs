using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A CUDA check of an sm_80 kernel module, reported as skipped (never passed) where the module cannot run by design: no CUDA device, a
/// card below SM 8.0, or the PTX file not built (<see cref="DeviceProbe.CudaSm80KernelSkipReason"/>). Where it can run, the test asserts the
/// kernel's route was taken.</summary>
public sealed class CudaKernelFactAttribute : FactAttribute
{
    /// <param name="ptxFiles">The PTX files the kernel loads from.</param>
    public CudaKernelFactAttribute(params string[] ptxFiles)
    {
        Skip = DeviceProbe.CudaSm80KernelSkipReason(ptxFiles);
    }
}
