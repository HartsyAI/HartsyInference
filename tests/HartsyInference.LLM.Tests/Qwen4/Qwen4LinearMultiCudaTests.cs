using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The grouped Q8_0 decode projections (<see cref="IBackend.LinearMulti"/> on CUDA: one activation quantize and one launch over
/// every weight's rows) against one <see cref="IBackend.Linear"/> per weight, at the Qwen4 Gated DeltaNet and attention widths and at the
/// attention widths of other decoders that reach it through the shared attention layer: the same bits, for one decode row and for a short
/// verify-shaped block of rows.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(ProcessPoolCollection.Name)]
public sealed class Qwen4LinearMultiCudaTests
{
    // Qwen4's widths, then the q/k/v groups the shared AttentionLayer hands LinearMulti for other Q8_0 GGUF decoders (it serves them too):
    // Qwen3-4B (2560 wide, 32 query and 8 key heads of 128), Gemma-3-1B (1152 wide, 4 query heads and 1 key head of 256) and its k/v pair.
    [CudaTheory]
    [InlineData(1, 2048, new[] { 4096, 4096, 4096 })]
    [InlineData(3, 2048, new[] { 4096, 4096, 4096 })]
    [InlineData(1, 2048, new[] { 8192, 512, 512 })]
    [InlineData(4, 2048, new[] { 8192, 512, 512 })]
    [InlineData(1, 2560, new[] { 4096, 1024, 1024 })]
    [InlineData(2, 2560, new[] { 4096, 1024, 1024 })]
    [InlineData(1, 1152, new[] { 1024, 256, 256 })]
    [InlineData(1, 1152, new[] { 256, 256 })]
    // Inkling 2 Mini groups Q, relative, sink and gate, and pairs each of K and V with its own dynamic taps.
    [InlineData(1, 2304, new[] { 3072, 384, 24, 3072 })]
    [InlineData(4, 2304, new[] { 3072, 384, 24, 3072 })]
    [InlineData(1, 2304, new[] { 1024, 32 })]
    [InlineData(4, 2304, new[] { 1024, 32 })]
    [InlineData(1, 2304, new[] { 1024, 1024 })]
    [InlineData(4, 2304, new[] { 1024, 1024 })]
    public void GroupedQ8_0Projections_EqualOneLinearPerWeight_BitForBit(int rows, int k, int[] widths)
    {
        Assert.True(CudaKernels.MulMatVecQ8_0MultiServes(widths, k), "the grouped kernel does not serve these widths; the case is not exercised");
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Random rng = new(rows * 31 + widths[0]);
        Tensor[] weights = [.. widths.Select(n => Q8(n, k, rng))];
        float[] input = [.. Enumerable.Range(0, rows * k).Select(_ => (float)(rng.NextDouble() - 0.5))];
        using Tensor x = HartsyInference.LLM.Transformer.HostMath.Tensor(input, rows, k);
        Tensor[] grouped = [.. widths.Select(n => new Tensor(new TensorShape(rows, n), DType.F32))];
        Tensor[] single = [.. widths.Select(n => new Tensor(new TensorShape(rows, n), DType.F32))];
        try
        {
            for (int i = 0; i < weights.Length; i++) backend.Linear(single[i], x, weights[i], null);
            long launchesBefore = backend.KernelLaunches;
            backend.LinearMulti(x, [.. weights.Select((w, i) => new LinearOp(grouped[i], w, null))]);
            // The grouped route is one activation quantize and one launch; one Linear per weight would launch at least once per weight.
            Assert.True(launchesBefore >= 0, "the backend counts no launches; the route cannot be checked");
            long launches = backend.KernelLaunches - launchesBefore;
            Assert.True(launches <= 2, $"{launches} launches: the grouped route did not run");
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
