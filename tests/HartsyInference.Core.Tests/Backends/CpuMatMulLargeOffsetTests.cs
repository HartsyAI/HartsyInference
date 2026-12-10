using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>A matrix whose last rows start past element 2³¹, as a 3×3 convolution over 64 channels of a 2048×2048 map makes one. It takes 8.6 GB, because the
/// product reads every element, so it does not run by default: <c>dotnet test --filter FullyQualifiedName~CpuMatMulLargeOffset</c> with
/// <c>HARTSY_LARGE_MEMORY_TESTS=1</c>. With 32-bit offsets it ends the process with an access violation.</summary>
[Trait("Category", "Slow")]
public sealed unsafe class CpuMatMulLargeOffsetTests
{
    [LargeMemoryFact]
    public void MatMul_ReadsRowsPastTwoToTheThirtyFirstElement()
    {
        const int K = 65536, N = 32784;
        using Tensor a = new(new TensorShape(1, K), DType.F32), b = new(new TensorShape(K, N), DType.F32), output = new(new TensorShape(1, N), DType.F32);
        a.AsSpan<float>().Fill(2f);
        float* last = (float*)b.DataPointer + (long)(K - 1) * N;
        NativeMemory.Clear((float*)b.DataPointer, (nuint)b.ElementCount * sizeof(float));
        for (int j = 0; j < N; j++) last[j] = j;
        using CpuBackend backend = new();

        backend.MatMul(output, a, b);

        ReadOnlySpan<float> row = output.AsReadOnlySpan<float>();
        for (int j = 0; j < N; j++) Assert.Equal(2f * j, row[j]);
    }

    private sealed class LargeMemoryFactAttribute : FactAttribute
    {
        public LargeMemoryFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("HARTSY_LARGE_MEMORY_TESTS") != "1") Skip = "SKIPPED: needs 9 GB of free memory; set HARTSY_LARGE_MEMORY_TESTS=1 to run it.";
        }
    }
}
