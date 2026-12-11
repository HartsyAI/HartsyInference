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
[Collection("ProcessPool")]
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
            backend.LinearMulti(x, [.. weights.Select((w, i) => new LinearOp(grouped[i], w, null))]);
            for (int i = 0; i < weights.Length; i++)
                Assert.True(single[i].AsReadOnlySpan<float>().SequenceEqual(grouped[i].AsReadOnlySpan<float>()), $"weight {i} differs");
        }
        finally
        {
            foreach (Tensor t in weights.Concat(grouped).Concat(single)) t.Dispose();
        }
    }

    /// <summary>A host input and weights that are not resident come up for each call only: repeated calls give the stream-ordered pool back
    /// what they took. Fresh weights under the 1 MiB residency floor are uploaded on every call (about 1.7 MB a call; twenty leaked calls would
    /// hold about 33 MB).</summary>
    [CudaFact]
    public void GroupedQ8_0Projections_OfHostTensors_FreeTheirUploads()
    {
        const int K = 2048, Rows = 256, Calls = 20;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        IBackend be = backend;
        Random rng = new(17);
        void Call()
        {
            Tensor[] weights = [Q8(Rows, K, rng), Q8(Rows, K, rng), Q8(Rows, K, rng)];
            Tensor[] outs = [.. weights.Select(static w => new Tensor(new TensorShape(1, w.Shape[0]), DType.F32))];
            try
            {
                using Tensor x = HartsyInference.LLM.Transformer.HostMath.Tensor([.. Enumerable.Range(0, K).Select(_ => (float)rng.NextDouble())], 1, K);
                be.LinearMulti(x, [.. weights.Select((w, i) => new LinearOp(outs[i], w, null))]);
            }
            finally
            {
                foreach (Tensor t in outs.Concat(weights)) t.Dispose();
            }
        }
        Call();
        be.Sync();
        long before = be.GetDeviceMemoryUsage().PoolUsedBytes;
        for (int i = 0; i < Calls; i++) Call();
        be.Sync();
        long grown = be.GetDeviceMemoryUsage().PoolUsedBytes - before;
        Assert.True(grown < 2L << 20, $"the pool holds {grown >> 10} KiB more after {Calls} calls");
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

// The device pool is one per process: the pool-growth check runs alone, so other classes' allocations cannot count against it.
[CollectionDefinition("ProcessPool", DisableParallelization = true)]
public sealed class ProcessPoolCollection;
