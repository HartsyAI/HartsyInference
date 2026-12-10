using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Qwen4;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A captured Q8_0 decode GEMV bakes the dp4a activation scratch's address. A later eager call with more rows grows
/// that scratch; the graph's buffer must stay allocated until the graph is disposed, or the next replay quantizes into memory the
/// pool has handed to someone else.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Dp4aScratchLeaseTests
{
    private const int K = 4096, N = 64, GrowRows = 8, Victims = 16;
    private const float Pattern = 12345.5f;

    [CudaFact]
    public void GrowthAfterACaptureKeepsTheGraphsScratchAndTouchesNoOtherBuffer()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Tensor weight = Q8Weight(new Random(3));
        backend.PreloadWeights([weight]);
        using Tensor x1 = Resident(backend, 1, new Random(4));
        using Tensor x8 = Resident(backend, GrowRows, new Random(5));
        using Tensor eager = new(new TensorShape(1, N), DType.F32);
        backend.Linear(eager, x1, weight, null);
        backend.Sync();
        float[] expected = eager.AsReadOnlySpan<float>().ToArray();
        long capturedBytes = backend.Dp4aScratchBytes;
        Assert.True(capturedBytes > 0, "the m=1 GEMV took no dp4a scratch; the test does not reach the path it guards");

        Tensor? replayed = null;
        object graph = backend.CaptureGraph(() =>
        {
            replayed = new Tensor(new TensorShape(1, N), DType.F32);
            backend.Linear(replayed, x1, weight, null);
        })!;
        List<Tensor> victims = [];
        try
        {
            using Tensor grown = new(new TensorShape(GrowRows, N), DType.F32);
            backend.Linear(grown, x8, weight, null);
            Assert.True(backend.Dp4aScratchBytes > capturedBytes, "the 8-row GEMV did not grow the scratch");
            Assert.Equal(capturedBytes, backend.Dp4aScratchRetainedBytes);
            // Buffers of the captured scratch's size, allocated right after the growth: the pool hands one the freed block if the
            // graph's scratch was freed.
            using Tensor source = new(new TensorShape((int)(capturedBytes / sizeof(float))), DType.F32);
            source.AsSpan<float>().Fill(Pattern);
            for (int i = 0; i < Victims; i++)
            {
                Tensor victim = new(source.Shape, DType.F32);
                backend.Scale(victim, source, 1f);
                victims.Add(victim);
            }
            backend.LaunchGraph(graph);
            backend.Sync();
            using Tensor copy = new(replayed!.Shape, DType.F32);
            backend.Scale(copy, replayed, 1f);
            Assert.True(copy.AsReadOnlySpan<float>().SequenceEqual(expected), "the replay after the growth gave other bits");
            for (int i = 0; i < victims.Count; i++)
            {
                ReadOnlySpan<float> values = victims[i].AsReadOnlySpan<float>();
                for (int e = 0; e < values.Length; e++)
                    Assert.True(values[e] == Pattern, $"victim {i} element {e} is {values[e]}: the replay wrote into a buffer the growth freed");
            }
        }
        finally
        {
            foreach (Tensor victim in victims) victim.Dispose();
            backend.DisposeGraph(graph);
            replayed?.Dispose();
        }
        Assert.Equal(0, backend.Dp4aScratchRetainedBytes);
    }

    private static unsafe Tensor Q8Weight(Random random)
    {
        float[] values = new float[N * K];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() - 0.5) * 0.1f;
        Tensor q = new(new TensorShape(N, K), DType.Q8_0);
        fixed (float* s = values) GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(s, (byte*)q.DataPointer, (long)N * K);
        return q;
    }

    /// <summary>A device-resident activation: a capture cannot upload from the host, so it is an op's output.</summary>
    private static Tensor Resident(CudaBackend backend, int rows, Random random)
    {
        using Tensor host = new(new TensorShape(rows, K), DType.F32);
        Span<float> values = host.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() - 0.5);
        Tensor resident = new(host.Shape, DType.F32);
        backend.Tanh(resident, host);
        return resident;
    }
}
