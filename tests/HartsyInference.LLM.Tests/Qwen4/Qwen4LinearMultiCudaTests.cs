using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The grouped Q8_0 decode projections (<see cref="IBackend.LinearMulti"/> on CUDA: one activation quantize and one launch over
/// every weight's rows) against one <see cref="IBackend.Linear"/> per weight, at the Qwen4 Gated DeltaNet and attention widths: the same
/// bits, for one decode row and for a short verify-shaped block of rows.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4LinearMultiCudaTests
{
    [CudaTheory]
    [InlineData(1, new[] { 4096, 4096, 4096 })]
    [InlineData(3, new[] { 4096, 4096, 4096 })]
    [InlineData(1, new[] { 8192, 512, 512 })]
    [InlineData(4, new[] { 8192, 512, 512 })]
    public void GroupedQ8_0Projections_EqualOneLinearPerWeight_BitForBit(int rows, int[] widths)
    {
        const int K = 2048;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Random rng = new(rows * 31 + widths[0]);
        Tensor[] weights = [.. widths.Select(n => Q8(n, K, rng))];
        float[] input = [.. Enumerable.Range(0, rows * K).Select(_ => (float)(rng.NextDouble() - 0.5))];
        using Tensor x = HartsyInference.LLM.Transformer.HostMath.Tensor(input, rows, K);
        Tensor[] grouped = [.. widths.Select(n => new Tensor(new TensorShape(rows, n), DType.F32))];
        Tensor[] single = [.. widths.Select(n => new Tensor(new TensorShape(rows, n), DType.F32))];
        try
        {
            for (int i = 0; i < weights.Length; i++) backend.Linear(single[i], x, weights[i], null);
            LinearOp[] ops = [.. weights.Select((w, i) => new LinearOp(grouped[i], w, null))];
            // The first call also sets up the backend's activation scratch; the second is counted.
            backend.LinearMulti(x, ops);
            long before = backend.KernelLaunches;
            backend.LinearMulti(x, ops);
            // One activation quantize and one GEMV launch for the group.
            if (before >= 0) Assert.Equal(2, backend.KernelLaunches - before);
            for (int i = 0; i < weights.Length; i++)
                Assert.True(single[i].AsReadOnlySpan<float>().SequenceEqual(grouped[i].AsReadOnlySpan<float>()), $"weight {i} differs");
        }
        finally
        {
            foreach (Tensor t in weights.Concat(grouped).Concat(single)) t.Dispose();
        }
    }

    private static unsafe Tensor Q8(int n, int k, Random rng)
    {
        float[] values = new float[(long)n * k];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() - 0.5) * 0.04f;
        Tensor q = new(new TensorShape(n, k), DType.Q8_0);
        fixed (float* s = values) GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(s, (byte*)q.DataPointer, values.Length);
        return q;
    }
}
