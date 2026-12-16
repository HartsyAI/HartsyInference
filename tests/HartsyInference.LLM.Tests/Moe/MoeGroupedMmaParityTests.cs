using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The MoE prefill expert GEMMs read straight from the quantized stacks (<c>numerics.moeGroupedMma</c>, moe_grouped_mma.ptx) against
/// an F64 reference over the codec's dequantized weights and against the cuBLAS route over a dequantized BF16 stack, at the Qwen4-35B-A3B
/// expert widths (hidden 2048, expert width 512) with ragged expert-major row runs: empty experts, one row, a tile minus one, a whole tile, a
/// tile plus one and several tiles. Gate/up and down types cover the ggml-org file (Q4_K, Q6_K down), the owner's mixes (Q4_K/Q5_K, Q5_K/Q6_K)
/// and Q8_0.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed unsafe class MoeGroupedMmaParityTests(ITestOutputHelper output)
{
    private const int Hidden = 2048, Inter = 512, Experts = 12, Tokens = 160;

    // Fixed before the run. Both CUDA routes round the weights and the gathered rows to BF16 and accumulate in F32, so each sits a BF16
    // rounding away from the F64 reference: within 1e-2 of the output scale. The direct route keeps the gate and up products in F32 where the
    // cuBLAS route rounds them to BF16, so it must be no further from the reference than 1.25 times the cuBLAS route's distance.
    private const double ReferenceTolerance = 1e-2;
    private const double RouteRatio = 1.25;

    // Rows per expert: none, one, 63, 64, 65, 130 and a few between.
    private static readonly int[] Counts = [0, 1, 63, 64, 65, 130, 0, 17, 128, 200, 3, 40];

    public static TheoryData<string, string> Cases => new()
    {
        { "Q4_K", "Q4_K" },
        { "Q4_K", "Q6_K" },
        { "Q4_K", "Q5_K" },
        { "Q5_K", "Q6_K" },
        { "Q8_0", "Q8_0" },
    };

    /// <summary>The direct route's module; on an SM 8.0 card with it built the route must run, so a decline fails rather than passes.</summary>
    internal const string PtxFile = "moe_grouped_mma.ptx";

    [CudaKernelTheory(PtxFile)]
    [MemberData(nameof(Cases))]
    public void DirectRoute_MatchesTheReference_AndTheDequantizedStackRoute(string gateUp, string down)
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        DType gateType = Type(gateUp), downType = Type(down);
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, 8, Inter, 0, gateType, downType, DType.Q8_0, patterns: Experts, seed: 21);
        string b = Qwen4MoeLayerFixture.Prefix + ".mlp.experts.";
        Tensor[] gate = [.. Enumerable.Range(0, Experts).Select(e => layer.Weights[b + $"{e}.gate_proj.weight"])];
        Tensor[] up = [.. Enumerable.Range(0, Experts).Select(e => layer.Weights[b + $"{e}.up_proj.weight"])];
        Tensor[] downW = [.. Enumerable.Range(0, Experts).Select(e => layer.Weights[b + $"{e}.down_proj.weight"])];
        cuda.PreloadWeightGroups([gate, up, downW]);

        int[] offsets = new int[Experts + 1];
        for (int e = 0; e < Experts; e++) offsets[e + 1] = offsets[e] + Counts[e];
        int rows = offsets[Experts];
        Random rng = new(5);
        int[] perm = new int[rows];
        for (int r = 0; r < rows; r++) perm[r] = rng.Next(Tokens);
        using Tensor x = Qwen4MoeLayerFixture.Input(Tokens, Hidden, 9);

        double[] reference = Reference(x.AsReadOnlySpan<float>(), perm, offsets, gate, up, downW);
        float[] direct, again, stack;
        try
        {
            KnobStore.Set(EngineKnobs.MoeGroupedMma, true);
            direct = Run(cuda, x, perm, offsets, gate, up, downW);
            again = Run(cuda, x, perm, offsets, gate, up, downW);
            Assert.Equal((2L, 0L), (cuda.GroupedMmaCalls, cuda.GroupedMmaDeclines));
            KnobStore.Set(EngineKnobs.MoeGroupedMma, false);
            stack = Run(cuda, x, perm, offsets, gate, up, downW);
            Assert.Equal((2L, 0L), (cuda.GroupedMmaCalls, cuda.GroupedMmaDeclines));
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.MoeGroupedMma);
        }

        double scale = 0, worstDirect = 0, worstStack = 0;
        foreach (double v in reference) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < reference.Length; i++)
        {
            worstDirect = Math.Max(worstDirect, Math.Abs(direct[i] - reference[i]));
            worstStack = Math.Max(worstStack, Math.Abs(stack[i] - reference[i]));
        }
        output.WriteLine($"{gateUp}/{down}, {rows} rows: max |direct - ref| = {worstDirect / scale:E3} of the scale {scale:E3}, "
            + $"max |stack - ref| = {worstStack / scale:E3}");
        Assert.True(scale > 0, "The reference output is all zeros.");
        Assert.True(worstDirect <= ReferenceTolerance * scale,
            $"The direct route is {worstDirect / scale:E3} of the scale from the reference (bound {ReferenceTolerance:E1}).");
        Assert.True(worstDirect <= RouteRatio * worstStack,
            $"The direct route ({worstDirect / scale:E3}) is further from the reference than {RouteRatio} x the stack route "
            + $"({worstStack / scale:E3}).");
        Assert.Equal(direct, again);
    }

    // Fixed before the run: the whole block (router, dispatch, experts, shared expert, combine) on the device-routed grouped path against the
    // host-routed loop, whose per-expert GEMMs also round weights and rows to BF16; within 1e-2 of the output scale on either expert route.
    private const double BlockTolerance = 1e-2;

    /// <summary>A prefill batch through <see cref="MoeFeedForward.Forward"/>: the grouped path with the direct route and with the cuBLAS route
    /// over a dequantized stack, against the host-routed loop (<c>numerics.moeIndexed=0</c>), on the owner's Q4_K/Q5_K mix with a Q8_0 shared
    /// expert, 32 experts and 300 tokens.</summary>
    [CudaKernelFact(PtxFile)]
    public void GroupedBlock_MatchesTheHostRoutedLoop_OnBothExpertRoutes()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        const int experts = 32, tokens = 300;
        using Qwen4MoeLayerFixture layer = new(Hidden, experts, 8, Inter, Inter, DType.Q4_K, DType.Q5_K, DType.Q8_0, patterns: experts, seed: 13);
        using Tensor x = Qwen4MoeLayerFixture.Input(tokens, Hidden, 17);
        MoeFeedForward block = layer.Load(cuda);
        Assert.True(block.CanRunGrouped(cuda), "The layer must take the device-routed grouped path.");
        float[] direct, stack, host;
        try
        {
            KnobStore.Set(EngineKnobs.MoeGroupedMma, true);
            direct = Forward(block, cuda, x, tokens);
            Assert.Equal((1L, 0L), (cuda.GroupedMmaCalls, cuda.GroupedMmaDeclines));
            KnobStore.Set(EngineKnobs.MoeGroupedMma, false);
            stack = Forward(block, cuda, x, tokens);
            Assert.Equal(1L, cuda.GroupedMmaCalls);
            KnobStore.Set(EngineKnobs.MoeIndexed, false);
            host = Forward(block, cuda, x, tokens);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.MoeGroupedMma);
            KnobStore.Clear(EngineKnobs.MoeIndexed);
        }
        double scale = 0, worstDirect = 0, worstStack = 0;
        foreach (float v in host) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < host.Length; i++)
        {
            worstDirect = Math.Max(worstDirect, Math.Abs(direct[i] - host[i]));
            worstStack = Math.Max(worstStack, Math.Abs(stack[i] - host[i]));
        }
        output.WriteLine($"block, {tokens} tokens: max |direct - host loop| = {worstDirect / scale:E3}, "
            + $"max |stack - host loop| = {worstStack / scale:E3} of the scale {scale:E3}");
        Assert.True(scale > 0, "The host-routed output is all zeros.");
        Assert.True(worstDirect <= BlockTolerance * scale,
            $"The direct route is {worstDirect / scale:E3} of the scale from the host loop (bound {BlockTolerance:E1}).");
        Assert.True(worstStack <= BlockTolerance * scale,
            $"The stack route is {worstStack / scale:E3} of the scale from the host loop (bound {BlockTolerance:E1}).");
    }

    private static float[] Forward(MoeFeedForward block, CudaBackend cuda, Tensor x, int tokens)
    {
        using Tensor y = block.Forward(cuda, x, tokens);
        return y.AsReadOnlySpan<float>().ToArray();
    }

    private static float[] Run(CudaBackend cuda, Tensor x, int[] perm, int[] offsets, Tensor[] gate, Tensor[] up, Tensor[] down)
    {
        using Tensor permT = new(new TensorShape(perm.Length), DType.I32);
        perm.CopyTo(permT.AsSpan<int>());
        using Tensor outT = new(new TensorShape(1, perm.Length, Hidden), DType.F32);
        cuda.MoeExpertsGrouped(outT, x, permT, offsets, gate, up, down, gelu: false);
        return outT.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>F64 <c>down · (silu(gate · x) * (up · x))</c> per expert-major row, over the codec's F32 dequantization of each weight.</summary>
    private static double[] Reference(ReadOnlySpan<float> x, int[] perm, int[] offsets, Tensor[] gate, Tensor[] up, Tensor[] down)
    {
        double[] result = new double[perm.Length * Hidden];
        double[] act = new double[Inter];
        for (int e = 0; e < Experts; e++)
        {
            if (offsets[e + 1] == offsets[e]) continue;
            float[] g = Dequantize(gate[e]), u = Dequantize(up[e]), d = Dequantize(down[e]);
            for (int r = offsets[e]; r < offsets[e + 1]; r++)
            {
                ReadOnlySpan<float> row = x.Slice(perm[r] * Hidden, Hidden);
                for (int n = 0; n < Inter; n++)
                {
                    double gs = 0, us = 0;
                    for (int k = 0; k < Hidden; k++)
                    {
                        gs += (double)g[n * Hidden + k] * row[k];
                        us += (double)u[n * Hidden + k] * row[k];
                    }
                    act[n] = gs / (1 + Math.Exp(-gs)) * us;
                }
                for (int n = 0; n < Hidden; n++)
                {
                    double s = 0;
                    for (int k = 0; k < Inter; k++) s += (double)d[n * Inter + k] * act[k];
                    result[r * Hidden + n] = s;
                }
            }
        }
        return result;
    }

    private static float[] Dequantize(Tensor t)
    {
        float[] values = new float[t.ElementCount];
        fixed (float* dst = values) GgufCodecRegistry.Get(t.DType).DequantizeToF32((byte*)t.DataPointer, dst, values.Length);
        return values;
    }

    private static DType Type(string name) => name switch
    {
        "Q4_K" => DType.Q4_K,
        "Q5_K" => DType.Q5_K,
        "Q6_K" => DType.Q6_K,
        "Q8_0" => DType.Q8_0,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such case type."),
    };
}
