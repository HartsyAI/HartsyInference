using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;
using Xunit;

namespace HartsyInference.LLM.Tests.Transformer;

/// <summary>The backend-run mixes (<see cref="HyperConnection.MixesOn"/>: Linear, HcScaleMixesByRms, HcSplitSinkhorn on tensors) against the
/// host <see cref="HyperConnection.Mixes"/> on ERNIE-5.5's stream shape, for both RMS-epsilon placements.</summary>
public sealed class HyperConnectionMixesOnTests
{
    private const int Hc = 4, Dim = 64, Tokens = 5;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MixesOn_MatchesTheHostMixes(bool outsideSqrt)
    {
        HyperConnectionConfig cfg = HyperConnectionConfig.Ernie55(Hc, Dim, 20, 1e-6f, 1e-6f, 1f, 1e-6f) with
        {
            MixRms = outsideSqrt ? RmsEpsPlacement.OutsideSqrt : RmsEpsPlacement.InsideSqrt,
        };
        int flat = Hc * Dim, mix = (2 + Hc) * Hc;
        Random rng = new(outsideSqrt ? 3 : 4);
        float[] stream = Values(rng, Tokens * flat, 1f);
        float[] fn = Values(rng, mix * flat, 0.05f);
        float[] scale = [0.3f, 0.2f, 0.4f];
        float[] bias = Values(rng, mix, 0.1f);

        HyperConnection host = new(new CpuBackend(), cfg, fn, scale, bias);
        float[] hPre = new float[Tokens * Hc], hPost = new float[Tokens * Hc], hComb = new float[Tokens * Hc * Hc];
        host.Mixes(stream, Tokens, hPre, hPost, hComb);

        using CpuBackend cpu = new();
        using Tensor s = Make(stream, Tokens, flat);
        using Tensor f = Make(fn, mix, flat);
        using Tensor sc = Make(scale, 3);
        using Tensor b = Make(bias, mix);
        using Tensor pre = new(new TensorShape(Tokens, Hc), DType.F32);
        using Tensor post = new(new TensorShape(Tokens, Hc), DType.F32);
        using Tensor comb = new(new TensorShape(Tokens, Hc, Hc), DType.F32);
        HyperConnection.MixesOn(cpu, cfg, s, f, sc, b, Tokens, pre, post, comb);

        AssertClose(hPre, pre.AsReadOnlySpan<float>());
        AssertClose(hPost, post.AsReadOnlySpan<float>());
        AssertClose(hComb, comb.AsReadOnlySpan<float>());
    }

    private static void AssertClose(float[] want, ReadOnlySpan<float> got)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
            Assert.True(MathF.Abs(want[i] - got[i]) <= 1e-4f * MathF.Max(1f, MathF.Abs(want[i])),
                $"element {i}: host {want[i]}, backend {got[i]}");
    }

    private static float[] Values(Random rng, int count, float amplitude)
    {
        float[] v = new float[count];
        for (int i = 0; i < count; i++) v[i] = (float)((rng.NextDouble() * 2 - 1) * amplitude);
        return v;
    }

    private static Tensor Make(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.AsSpan().CopyTo(t.AsSpan<float>());
        return t;
    }
}
