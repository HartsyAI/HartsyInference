using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;

namespace HartsyInference.LLM.Tests.Parity;

[Trait("Category", "GpuIntegration")]
public sealed class StepGraphAllocationTests
{
    [CudaFact]
    public void RepeatedStepGraphsReleaseTheirLastLaunchAndKeepTheOutputReadable()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Tensor input = new(new TensorShape(1024), DType.F32);
        using Tensor source = new(input.Shape, DType.F32);
        input.AsSpan<float>().Fill(1);
        backend.AddScalar(source, input, 2);
        backend.Sync();
        for (int i = 0; i < 8; i++)
        {
            using Tensor output = new(source.Shape, DType.F32);
            backend.StepGraphBegin();
            backend.AddScalar(output, source, i);
            backend.StepGraphEndAndLaunch();
            backend.StepGraphLaunch();
            Assert.Contains(backend.TransferState.ActivationCache[output].Buffer, backend.TransferState.GraphAllocations);
            backend.StepGraphReset();
            Assert.Empty(backend.TransferState.GraphAllocations);
            Assert.False(backend.TransferState.ActivationCache.ContainsKey(output));
            Assert.Equal(3f + i, output.AsSpan<float>()[0]);
        }
    }
}
