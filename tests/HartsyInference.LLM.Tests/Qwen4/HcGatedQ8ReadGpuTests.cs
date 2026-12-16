using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The CUDA gated residual read on Q8_0 projections (as the qwen4exp GGUF stores them) against the same read on their F32 decode
/// (<see cref="GgufDequantizer"/>, the decode the trunk's GGUF reader runs): the same bits, at Qwen4's stream shape (4 groups of 2048,
/// rank 256), through the fused kernels (1 and 8 rows) and the composed ops (9 rows), with and without the inject projection. Skipped
/// when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class HcGatedQ8ReadGpuTests
{
    private const int N = 4, Dim = 2048, Rank = 256, D = N * Dim;

    [CudaTheory]
    [InlineData(1, true)]
    [InlineData(8, true)]
    [InlineData(1, false)]
    [InlineData(9, true)]
    public void Q8Read_GivesTheF32ReadOfTheDecodedWeights(int rows, bool withInject)
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend backend = cuda;
        Random rng = new(rows * 17 + (withInject ? 3 : 0));
        using Tensor downQ = Quantize(Fill(rng, Rank * D, 0.02f), Rank, D);
        using Tensor upQ = Quantize(Fill(rng, D * Rank, 0.05f), D, Rank);
        using Tensor? injectQ = withInject ? Quantize(Fill(rng, N * D, 0.02f), N, D) : null;
        using Tensor downF = GgufDequantizer.Dequantize(downQ, DType.F32);
        using Tensor upF = GgufDequantizer.Dequantize(upQ, DType.F32);
        using Tensor? injectF = injectQ is null ? null : GgufDequantizer.Dequantize(injectQ, DType.F32);
        using Tensor x = HostMath.Tensor(Fill(rng, rows * D, 1f), rows, N, Dim);
        using Tensor norm = HostMath.Tensor(Fill(rng, D, 0.1f).Select(static v => 1f + v).ToArray(), D);

        using Tensor mixedF = new(new TensorShape(rows, Dim), DType.F32);
        using Tensor? injF = withInject ? new Tensor(new TensorShape(rows, N), DType.F32) : null;
        backend.HcGatedRead(mixedF, injF, x, norm, downF, upF, injectF, 1e-6f);
        using Tensor mixedQ = new(new TensorShape(rows, Dim), DType.F32);
        using Tensor? injQ = withInject ? new Tensor(new TensorShape(rows, N), DType.F32) : null;
        long upRows = cuda.Kernels!.HcGatedUpRowsLaunches;
        backend.HcGatedRead(mixedQ, injQ, x, norm, downQ, upQ, injectQ, 1e-6f);
        cuda.Sync();
        // The fused rows (at most HcGatedMaxRows) take the up-rows kernel; more rows take the many-row read. A silent fallback fails here.
        Assert.Equal(rows <= CudaKernels.HcGatedMaxRows ? 1 : 0, cuda.Kernels.HcGatedUpRowsLaunches - upRows);

        AssertSameBits(mixedF.AsReadOnlySpan<float>(), mixedQ.AsReadOnlySpan<float>(), "mixed");
        if (withInject) AssertSameBits(injF!.AsReadOnlySpan<float>(), injQ!.AsReadOnlySpan<float>(), "inject");
        Assert.Contains(mixedQ.AsReadOnlySpan<float>().ToArray(), v => v != 0f);
    }

    private static unsafe Tensor Quantize(float[] values, int rows, int cols)
    {
        Tensor packed = new(new TensorShape(rows, cols), DType.Q8_0);
        fixed (float* src = values) GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(src, (byte*)packed.DataPointer, values.Length);
        return packed;
    }

    private static float[] Fill(Random rng, int count, float scale)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return values;
    }

    private static void AssertSameBits(ReadOnlySpan<float> want, ReadOnlySpan<float> got, string what)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]))
                Assert.Fail($"{what}[{i}]: the F32 read gives {want[i]:R}, the Q8_0 read {got[i]:R}.");
        }
    }
}
