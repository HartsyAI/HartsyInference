using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The fused MoE decode stage (<see cref="Core.Backends.IBackend.MoeExpertsFused"/>) against the separate expert-indexed ops and the host-routed loop on CUDA, at the
/// Qwen4-35B-A3B layer widths (hidden 2048, top 8, expert and shared width 512) with 32 distinct experts: T = 1 and T = 8, Q4_K experts with a
/// Q8_0 shared expert (the Qwen4 GGUF), Q4_K gate/up with Q6_K down, Q8_0, Q5_K and Q6_K throughout, the Qwen4 GGUF's Q4_K/Q5_K and Q5_K/Q6_K gate-up/down mixes, a wider shared expert without its gate, and no
/// shared expert. Token 0's router logits carry exact ties across the
/// top-8 boundary, which both paths must break the same way (lowest index), and a repeated fused call must be bit-identical.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed class MoeFusedDecodeParityTests(ITestOutputHelper output)
{
    private const int Hidden = 2048, Experts = 32, TopK = 8, Inter = 512, SharedInter = 512;

    // The fused stage runs the same dp4a dots on the same Q8_1 activations; only the shared expert's sums and the F32 shared-gate dot are
    // ordered differently, so the outputs agree to F32 rounding.
    private const double Tolerance = 2e-5;

    // The host-routed loop runs each expert through the dense decode GEMV on the same Q8_1 activations and sums the experts in expert order
    // through scatter-adds, not in slot order.
    private const double HostTolerance = 1e-4;

    // gate/up, down, shared expert type, tokens, shared width (0: no shared expert), shared sigmoid gate.
    public static TheoryData<string, string, string, int, int, bool> Cases => new()
    {
        { "Q4_K", "Q4_K", "Q8_0", 1, SharedInter, true },
        { "Q4_K", "Q4_K", "Q8_0", 8, SharedInter, true },
        { "Q4_K", "Q6_K", "Q8_0", 1, SharedInter, true },
        { "Q4_K", "Q6_K", "Q8_0", 8, SharedInter, true },
        { "Q8_0", "Q8_0", "Q8_0", 8, SharedInter, true },
        { "Q6_K", "Q6_K", "Q6_K", 3, SharedInter, true },
        { "Q4_K", "Q4_K", "Q8_0", 2, 1024, false },
        { "Q4_K", "Q4_K", "Q8_0", 4, 0, false },
        // The user's Qwen4 GGUF: Q4_K gate/up with Q5_K down (30 layers), Q5_K gate/up with Q6_K down (10 layers), Q8_0 shared.
        { "Q4_K", "Q5_K", "Q8_0", 1, SharedInter, true },
        { "Q4_K", "Q5_K", "Q8_0", 8, SharedInter, true },
        { "Q5_K", "Q6_K", "Q8_0", 1, SharedInter, true },
        { "Q5_K", "Q6_K", "Q8_0", 8, SharedInter, true },
        { "Q5_K", "Q5_K", "Q5_K", 2, SharedInter, true },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void FusedStage_MatchesIndexedOps(string gateUp, string down, string shared, int tokens, int sharedInter, bool sharedGate)
    {
        if (DeviceProbe.CudaSkipReason(1) is { } skip) { output.WriteLine(skip); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, TopK, Inter, sharedInter, Type(gateUp), Type(down), Type(shared),
            patterns: Experts, seed: 3, sharedGateScore: sharedGate);
        using Tensor x = Qwen4MoeLayerFixture.Input(tokens, Hidden, 5);
        TieRouter(layer.Weights[Qwen4MoeLayerFixture.Prefix + ".mlp.gate.weight"], x);
        MoeFeedForward block = layer.Load(cuda);
        Assert.True(block.CanRunIndexed(cuda), "The layer must take the device-routed path (experts resident as stacks).");
        Assert.True(block.CanRunFused(cuda, tokens), "The fused stage must cover this layer.");

        float[] host, indexed, fused, again;
        try
        {
            KnobStore.Set(EngineKnobs.MoeIndexed, false);
            host = Run(block, cuda, x, tokens);
            KnobStore.Set(EngineKnobs.MoeIndexed, true);
            KnobStore.Set(EngineKnobs.MoeFused, false);
            indexed = Run(block, cuda, x, tokens);
            KnobStore.Set(EngineKnobs.MoeFused, true);
            fused = Run(block, cuda, x, tokens);
            again = Run(block, cuda, x, tokens);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.MoeFused);
            KnobStore.Clear(EngineKnobs.MoeIndexed);
        }

        double scale = 0, worst = 0, worstHost = 0;
        foreach (float v in indexed) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < indexed.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(indexed[i] - fused[i]));
            worstHost = Math.Max(worstHost, Math.Abs(host[i] - fused[i]));
        }
        AssertTieBreak(cuda, layer, x, tokens);
        output.WriteLine($"{gateUp}/{down}/{shared} (shared width {sharedInter}, gate {sharedGate}), T={tokens}: max |fused - indexed| = {worst:E3}, max |indexed| = {scale:E3}, relative {worst / scale:E3}; against the host-routed loop {worstHost / scale:E3}");
        Assert.True(scale > 0, "The indexed output is all zeros.");
        Assert.True(worst <= Tolerance * scale, $"Fused differs from indexed by {worst / scale:E3} of the output scale (bound {Tolerance:E1}).");
        Assert.True(worstHost <= HostTolerance * scale, $"Fused differs from the host-routed loop by {worstHost / scale:E3} of the output scale (bound {HostTolerance:E1}).");
        Assert.Equal(fused, again);
    }

    /// <summary>Token 0's route: the six experts tied at the top, then the lowest two of the four tied below them.</summary>
    private static void AssertTieBreak(CudaBackend cuda, Qwen4MoeLayerFixture layer, Tensor x, int tokens)
    {
        using Tensor logits = new(new TensorShape(1, tokens, Experts), DType.F32);
        using Tensor idx = new(new TensorShape(tokens, TopK), DType.I32);
        using Tensor weights = new(new TensorShape(tokens, TopK), DType.F32);
        GenericTransformer.Project(cuda, logits, x, layer.Weights[Qwen4MoeLayerFixture.Prefix + ".mlp.gate.weight"], null, lowVram: false);
        cuda.MoeRoute(idx, weights, logits, new MoeRouteArgs(Experts, TopK, MoeRouteScoring.Softmax, Renormalize: true, RenormEpsilon: 0f, Scale: 1f));
        int[] picked = [.. idx.AsReadOnlySpan<int>()[..TopK]];
        Array.Sort(picked);
        Assert.Equal([0, 1, 2, 3, 4, 5, 6, 7], picked);
    }

    private static DType Type(string name) => name switch
    {
        "Q4_K" => DType.Q4_K,
        "Q5_K" => DType.Q5_K,
        "Q6_K" => DType.Q6_K,
        "Q8_0" => DType.Q8_0,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such case type."),
    };

    private static float[] Run(MoeFeedForward block, CudaBackend cuda, Tensor x, int tokens)
    {
        using Tensor y = block.Forward(cuda, x, tokens);
        return y.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Rewrites the router so token 0's logits tie exactly: experts 0-5 at 3, experts 6-9 at 1 (two of the four make the top 8), the
    /// rest a fifth of their random value, well below. Each tied row is the same multiple of x[0], so the tied dot products are bit-equal.</summary>
    private static void TieRouter(Tensor router, Tensor x)
    {
        Span<float> w = router.AsSpan<float>();
        ReadOnlySpan<float> x0 = x.AsReadOnlySpan<float>()[..Hidden];
        double norm2 = 0;
        foreach (float v in x0) norm2 += (double)v * v;
        for (int e = 0; e < Experts; e++)
        {
            Span<float> row = w.Slice(e * Hidden, Hidden);
            if (e < 10)
            {
                float target = e < 6 ? 3f : 1f;
                for (int i = 0; i < Hidden; i++) row[i] = (float)(target * x0[i] / norm2);
            }
            else
            {
                for (int i = 0; i < Hidden; i++) row[i] *= 0.2f;
            }
        }
    }
}
