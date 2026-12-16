using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The device-position decode a Qwen4 step below the selection budget runs (<see cref="AttentionCall.FromFlashAttentionDev"/>, one
/// query row, 16 query heads over 2 key heads of 256, the length read from the position buffer) against the decode with host lengths over
/// the same cache, at lengths from one key to past half the capacity, eagerly and replayed from one captured graph as the position moves.
/// Tolerance, fixed before the run: every output within 2e-5 of the largest magnitude (F32 attention, split partials merged in another
/// grouping). Skipped when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4DeviceDecodeAttentionCudaTests
{
    private const int Heads = 16, KvHeads = 2, HeadDim = 256, Capacity = 2560;
    private const float Tolerance = 2e-5f;
    private static readonly AttentionNumerics FastExp = new() { FastExp = true };

    [CudaFact]
    public void DevicePositionDecode_MatchesHostLengths_EagerAndReplayed()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        Random rng = new(19);
        using Tensor k = HostMath.Tensor(Fill(rng, KvHeads * Capacity * HeadDim), 1, KvHeads, Capacity, HeadDim);
        using Tensor v = HostMath.Tensor(Fill(rng, KvHeads * Capacity * HeadDim), 1, KvHeads, Capacity, HeadDim);
        using Tensor q = HostMath.Tensor(Fill(rng, Heads * HeadDim), 1, Heads, 1, HeadDim);
        be.PreloadWeights([k, v, q]);
        float scale = 1f / MathF.Sqrt(HeadDim);
        ulong pos = be.AllocDevicePos();
        Tensor? captured = null;
        object? graph = null;
        try
        {
            foreach (int length in new[] { 1, 63, 513, 1400 })
            {
                be.WriteDevicePos(pos, length, length - 1);
                float[] want = HostLengths(be, q, k, v, length, scale);
                using Tensor eager = new(new TensorShape(1, Heads, 1, HeadDim), DType.F32);
                be.Attention(AttentionCall.FromFlashAttentionDev(eager, q, k, v, length, causal: true, qOffset: length - 1, scale, pos, 0f, 0)
                    with { Numerics = FastExp });
                Assert.Equal("V.6", CudaBackend.LastAttentionRoute);
                AssertClose(want, eager.AsReadOnlySpan<float>().ToArray(), $"eager, {length} keys");

                // A call that does not grant the fast exponential (every other model's) keeps the split kernel.
                using Tensor plain = new(new TensorShape(1, Heads, 1, HeadDim), DType.F32);
                be.Attention(AttentionCall.FromFlashAttentionDev(plain, q, k, v, length, causal: true, qOffset: length - 1, scale, pos, 0f, 0));
                Assert.NotEqual("V.6", CudaBackend.LastAttentionRoute);
                AssertClose(want, plain.AsReadOnlySpan<float>().ToArray(), $"without the grant, {length} keys");

                // One graph captured at the first length replays every later one: the launch must not depend on the position.
                if (graph is null)
                {
                    graph = be.CaptureGraph(() =>
                    {
                        captured = new Tensor(new TensorShape(1, Heads, 1, HeadDim), DType.F32);
                        be.Attention(AttentionCall.FromFlashAttentionDev(captured, q, k, v, length, causal: true, qOffset: length - 1,
                            scale, pos, 0f, 0) with { Numerics = FastExp });
                    });
                    Assert.NotNull(graph);
                }
                be.LaunchGraph(graph!);
                using Tensor copy = new(new TensorShape(1, Heads, 1, HeadDim), DType.F32);
                be.Scale(copy, captured!, 1f);
                AssertClose(want, copy.AsReadOnlySpan<float>().ToArray(), $"replayed, {length} keys");
            }
        }
        finally
        {
            if (graph is not null) be.DisposeGraph(graph);
            be.FreeDevicePos(pos);
        }
    }

    private static float[] HostLengths(IBackend be, Tensor q, Tensor k, Tensor v, int length, float scale)
    {
        using Tensor ctx = new(new TensorShape(1, 1, Heads * HeadDim), DType.F32);
        be.Attention(AttentionCall.FromDecodeWithLengths(ctx, q, k, v, [length], causal: true, scale));
        return ctx.AsReadOnlySpan<float>().ToArray();
    }

    private static void AssertClose(float[] want, float[] got, string what)
    {
        float max = want.Max(static x => MathF.Abs(x));
        Assert.True(max > 0f, $"{what}: the reference is all zeros");
        for (int i = 0; i < want.Length; i++)
            Assert.True(MathF.Abs(want[i] - got[i]) <= Tolerance * max, $"{what}[{i}]: {want[i]} against {got[i]} (largest {max}).");
    }

    private static float[] Fill(Random rng, int count)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2 - 1);
        return values;
    }
}
