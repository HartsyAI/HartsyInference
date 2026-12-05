using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A <see cref="FactAttribute"/> reported as skipped (never passed) unless two CUDA devices open and the block-op PTX is present.</summary>
public sealed class CudaMultiGpuFactAttribute : FactAttribute
{
    public CudaMultiGpuFactAttribute()
    {
        if (!DeviceProbe.CudaReady)
        {
            Skip = $"SKIPPED: no usable CUDA device or block-op PTX ({DeviceProbe.CudaFailure}); two-GPU check did not run.";
        }
        else if (CudaTopology.Probe().Count < 2)
        {
            Skip = "SKIPPED: fewer than two CUDA devices; two-GPU check did not run.";
        }
    }
}
