using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The exact reference behind <see cref="SdpaTiledStridedBatchedGpuTests"/> agrees with the contract's host reference, for every
/// bias layout those tests use, and its error expectations order as the formats do.</summary>
public sealed class TiledAttentionErrorModelTests
{
    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 3)]
    [InlineData(2, 1)]
    [InlineData(0, 0)]
    public void ReferenceMatchesTheHostReference(int biasBatch, int biasHeads)
    {
        const int B = 2, H = 3, Sq = 9, Skv = 11, D = 8;
        Random rng = new(17);
        using Tensor q = Filled(rng, new TensorShape(B, H, Sq, D)), k = Filled(rng, new TensorShape(B, H, Skv, D));
        using Tensor v = Filled(rng, new TensorShape(B, H, Skv, D));
        using Tensor? bias = biasBatch == 0 ? null : Filled(rng, new TensorShape(biasBatch, biasHeads, 1, Skv));
        using Tensor expected = new(q.Shape, DType.F32);
        float scale = 1f / MathF.Sqrt(D);
        AttentionCall call = AttentionCall.FromScaledDotProductAttention(expected, q, k, v, bias, scale, false);
        AttentionHostReference.Run(in call);

        long[] rows = TiledAttentionErrorModel.PickRows(B * H, Sq, tile: 4);
        Assert.Equal(B * H * Sq, rows.Length);
        TiledAttentionErrorModel.Sample model = TiledAttentionErrorModel.Run(q.AsReadOnlySpan<float>().ToArray(),
            k.AsReadOnlySpan<float>().ToArray(), v.AsReadOnlySpan<float>().ToArray(), bias?.AsReadOnlySpan<float>().ToArray(),
            Math.Max(1, biasBatch), Math.Max(1, biasHeads), H, Sq, Skv, D, scale, rows, outputUnit: 0);

        Assert.True(model.RelativeError(expected.AsReadOnlySpan<float>().ToArray()) < 1e-6);
        double f32 = model.Expected(model.F32Variance), tf32 = model.Expected(model.Tf32Variance);
        double order = model.Expected(model.AccumulationVariance);
        Assert.True(order > 0 && order <= f32 && f32 * 100 < tf32, $"order {order:E3}, F32 {f32:E3}, TF32 {tf32:E3}");
    }

    [Fact]
    public void PickRowsSamplesEveryHeadAtItsTileBoundary()
    {
        long[] rows = TiledAttentionErrorModel.PickRows(batchHeads: 4, sq: 4096, tile: 128);
        Assert.Equal(4 * 16, rows.Length);
        for (int bh = 0; bh < 4; bh++)
            foreach (int r in (int[])[0, 127, 128, 2048, 4095])
                Assert.Contains((long)bh * 4096 + r, rows);
    }

    private static Tensor Filled(Random rng, TensorShape shape)
    {
        Tensor t = new(shape, DType.F32);
        Span<float> values = t.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
        return t;
    }
}
