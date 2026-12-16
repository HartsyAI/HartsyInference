using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>The parameterized form of <see cref="CudaKernelFactAttribute"/>.</summary>
public sealed class CudaKernelTheoryAttribute : TheoryAttribute
{
    /// <param name="ptxFiles">The PTX files the kernel loads from.</param>
    public CudaKernelTheoryAttribute(params string[] ptxFiles)
    {
        Skip = DeviceProbe.CudaSm80KernelSkipReason(ptxFiles);
    }
}
