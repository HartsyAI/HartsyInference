using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Tensors with more than 2³¹ elements, whose last rows 32-bit offsets cannot reach. Each test takes 8.6 GB, because the op reads every element, so
/// they do not run by default: <c>dotnet test --filter FullyQualifiedName~CpuLargeTensor</c> with <c>HARTSY_LARGE_MEMORY_TESTS=1</c>.</summary>
[Trait("Category", "Slow")]
public sealed unsafe class CpuLargeTensorTests
{
    /// <summary>A 3×3 convolution over 64 channels of a 2048×2048 map makes such a matrix. With 32-bit offsets this ends the process with an access violation.</summary>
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

    /// <summary>With a 32-bit element count the batch came out negative and the op returned without adding anything.</summary>
    [LargeMemoryFact]
    public void BroadcastAdd_ReachesTheLastChannelPastTwoToTheThirtyFirstElement()
    {
        const int Channels = 33, Spatial = 1 << 26;
        using Tensor hidden = new(new TensorShape(1, Channels, Spatial), DType.F32), bias = new(new TensorShape(1, Channels), DType.F32);
        NativeMemory.Clear((float*)hidden.DataPointer, (nuint)hidden.ElementCount * sizeof(float));
        for (int c = 0; c < Channels; c++) bias.AsSpan<float>()[c] = c + 1;
        using CpuBackend backend = new();

        backend.BroadcastAdd(hidden, bias, Channels, Spatial);

        float* values = (float*)hidden.DataPointer;
        for (int c = 0; c < Channels; c++)
        {
            Assert.Equal(c + 1f, values[(long)c * Spatial]);
            Assert.Equal(c + 1f, values[(long)(c + 1) * Spatial - 1]);
        }
    }

    private sealed class LargeMemoryFactAttribute : FactAttribute
    {
        public LargeMemoryFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("HARTSY_LARGE_MEMORY_TESTS") != "1") Skip = "SKIPPED: needs 9 GB of free memory; set HARTSY_LARGE_MEMORY_TESTS=1 to run it.";
        }
    }
}
