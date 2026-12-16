using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>A device-position decode of one query row over a grouped head-dim-256 cache that does not grant the fast exponential (every
/// caller but Qwen4: the shared attention layer's graph decode of Gemma-3 and Qwen3.5, for one) keeps the split kernel it had before the
/// grouped decode route existed (V.3), eagerly and captured, and a replay gives the eager call's bits. Shapes: Gemma-3-1B's 4 query heads
/// over 1 key head, 8 over 2, and 16 over 2. Tolerance against the host-length decode, fixed before the run: 2e-5 of the largest output.
/// Skipped when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4.Qwen4StepGraphCollection.Name)]
public sealed class UngrantedDeviceDecodeRouteCudaTests
{
    private const int HeadDim = 256, Capacity = 1024, Length = 700;

    [CudaTheory]
    [InlineData(4, 1)]
    [InlineData(8, 2)]
    [InlineData(16, 2)]
    public void AnUngrantedGroupedDecode_KeepsTheSplitRoute_EagerAndCaptured(int heads, int kvHeads)
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        Random rng = new(heads * 7 + kvHeads);
        using Tensor k = HostMath.Tensor(Fill(rng, kvHeads * Capacity * HeadDim), 1, kvHeads, Capacity, HeadDim);
        using Tensor v = HostMath.Tensor(Fill(rng, kvHeads * Capacity * HeadDim), 1, kvHeads, Capacity, HeadDim);
        using Tensor q = HostMath.Tensor(Fill(rng, heads * HeadDim), 1, heads, 1, HeadDim);
        be.PreloadWeights([k, v, q]);
        float scale = 1f / MathF.Sqrt(HeadDim);
        ulong pos = be.AllocDevicePos();
        object? graph = null;
        Tensor? captured = null;
        try
        {
            be.WriteDevicePos(pos, Length, Length - 1);
            using Tensor eager = new(new TensorShape(1, heads, 1, HeadDim), DType.F32);
            be.Attention(AttentionCall.FromFlashAttentionDev(eager, q, k, v, Length, causal: true, qOffset: Length - 1, scale, pos, 0f, 0));
            Assert.Equal("V.3", CudaBackend.LastAttentionRoute);
            float[] want = eager.AsReadOnlySpan<float>().ToArray();

            using Tensor host = new(new TensorShape(1, 1, heads * HeadDim), DType.F32);
            be.Attention(AttentionCall.FromDecodeWithLengths(host, q, k, v, [Length], causal: true, scale));
            float[] reference = host.AsReadOnlySpan<float>().ToArray();
            float max = reference.Max(static x => MathF.Abs(x));
            for (int i = 0; i < want.Length; i++)
                Assert.True(MathF.Abs(reference[i] - want[i]) <= 2e-5f * max, $"[{i}]: {reference[i]} against {want[i]} (largest {max})");

            graph = be.CaptureGraph(() =>
            {
                captured = new Tensor(new TensorShape(1, heads, 1, HeadDim), DType.F32);
                be.Attention(AttentionCall.FromFlashAttentionDev(captured, q, k, v, Length, causal: true, qOffset: Length - 1, scale, pos, 0f, 0));
            });
            Assert.NotNull(graph);
            Assert.Equal("V.3", CudaBackend.LastAttentionRoute);
            be.LaunchGraph(graph!);
            using Tensor copy = new(new TensorShape(1, heads, 1, HeadDim), DType.F32);
            be.Scale(copy, captured!, 1f);
            Assert.True(want.AsSpan().SequenceEqual(copy.AsReadOnlySpan<float>()), "the replay differs from the eager call");
        }
        finally
        {
            if (graph is not null) be.DisposeGraph(graph);
            captured?.Dispose();
            be.FreeDevicePos(pos);
        }
    }

    private static float[] Fill(Random rng, int count)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
        return values;
    }
}
