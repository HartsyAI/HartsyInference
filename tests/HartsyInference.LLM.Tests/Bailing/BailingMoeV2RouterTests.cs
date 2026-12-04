using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>Group-limited routing of <see cref="MoeFeedForward"/> with BailingMoeV2's choices: the per-row named routers
/// (<see cref="MoeConfig.RouterNames"/>) and group-limited routing with minus infinity masking.
/// Each forward is compared with a double-precision reference that follows <c>modeling_bailing_moe_v2.py</c> <c>group_limited_topk</c>.</summary>
[Trait("Category", "Routing")]
public sealed class BailingMoeV2RouterTests
{
    private const int Experts = 8, TopK = 3, Groups = 4, GroupsKept = 2, Hidden = 4, Inter = 3;
    private const double Scale = 2.5;
    private const float Tolerance = 1e-4f;

    /// <summary>Random weights for one block: two routers and their biases, and the routed experts.</summary>
    private sealed class Weights(Random rng, double biasOffset)
    {
        public double[] GateW = Rand(rng, Experts * Hidden, 1.0), ImageW = Rand(rng, Experts * Hidden, 1.0);
        public double[] GateBias = Rand(rng, Experts, 0.3).Select(v => v + biasOffset).ToArray();
        public double[] ImageBias = Rand(rng, Experts, 0.3).Select(v => v + biasOffset).ToArray();
        public double[][] Gate = [.. Enumerable.Range(0, Experts).Select(_ => Rand(rng, Inter * Hidden, 0.5))];
        public double[][] Up = [.. Enumerable.Range(0, Experts).Select(_ => Rand(rng, Inter * Hidden, 0.5))];
        public double[][] Down = [.. Enumerable.Range(0, Experts).Select(_ => Rand(rng, Hidden * Inter, 0.5))];
    }

    private static double[] Rand(Random rng, int n, double range) => [.. Enumerable.Range(0, n).Select(_ => (rng.NextDouble() * 2 - 1) * range)];

    private static MoeConfig Config(IReadOnlyList<string>? names) => new()
    {
        NumExperts = Experts,
        NumExpertsPerTok = TopK,
        MoeIntermediateSize = Inter,
        NormTopKProb = true,
        Scoring = MoeScoring.Sigmoid,
        ExpertGroupCount = Groups,
        ExpertGroupUsedCount = GroupsKept,
        RoutedScalingFactor = (float)Scale,
        RenormConvention = RenormConvention.AddEpsilon,
        RouterNames = names,
    };

    /// <summary>The block's tensors under <c>model.layers.0.mlp</c>. A named block also carries <c>image_gate</c>.</summary>
    private static Dictionary<string, Tensor> Tensors(Weights w, bool named)
    {
        const string p = "model.layers.0.mlp";
        Dictionary<string, Tensor> t = new()
        {
            [$"{p}.gate.weight"] = F2(w.GateW, Experts, Hidden),
            [$"{p}.gate.e_score_correction_bias"] = F1(w.GateBias),
        };
        if (named)
        {
            t[$"{p}.image_gate.weight"] = F2(w.ImageW, Experts, Hidden);
            t[$"{p}.image_gate.e_score_correction_bias"] = F1(w.ImageBias);
        }
        for (int i = 0; i < Experts; i++)
        {
            t[$"{p}.experts.{i}.gate_proj.weight"] = F2(w.Gate[i], Inter, Hidden);
            t[$"{p}.experts.{i}.up_proj.weight"] = F2(w.Up[i], Inter, Hidden);
            t[$"{p}.experts.{i}.down_proj.weight"] = F2(w.Down[i], Hidden, Inter);
        }
        return t;
    }

    /// <summary>A block holding the given tensors, with the router configured as <paramref name="names"/> says.</summary>
    private static MoeFeedForward Block(MoeConfig moe, Dictionary<string, Tensor> t)
    {
        MoeFeedForward block = new(moe, Hidden, lowVram: false);
        block.LoadWeights(t, "model.layers.0");
        return block;
    }

    /// <summary>The routed output of <paramref name="x"/> (<c>[n, Hidden]</c>), row by row, with <paramref name="rowRouter"/> choosing each row's router.</summary>
    private static float[] Run(MoeFeedForward block, double[] x, int n, int[]? rowRouter)
    {
        using CpuBackend backend = new();
        using Tensor input = F3(x, n);
        using Tensor output = block.Forward(backend, input, n, null, rowRouter);
        float[] result = new float[n * Hidden];
        unsafe
        {
            float* p = (float*)output.DataPointer;
            for (int i = 0; i < result.Length; i++) result[i] = p[i];
        }
        return result;
    }

    /// <summary>Double-precision reference: for each row, its router's scores plus that router's bias, the top <see cref="GroupsKept"/> groups by their
    /// top-2 sum, the experts outside them scored <paramref name="mask"/>, the top <see cref="TopK"/> renormalised, scaled and combined.</summary>
    private static float[] Reference(Weights w, double[] x, int n, int[]? rowRouter, double mask)
    {
        float[] result = new float[n * Hidden];
        int perGroup = Experts / Groups;
        for (int t = 0; t < n; t++)
        {
            bool image = rowRouter is not null && rowRouter[t] == 1;
            double[] routerW = image ? w.ImageW : w.GateW, bias = image ? w.ImageBias : w.GateBias;
            double[] sig = new double[Experts], choice = new double[Experts];
            for (int i = 0; i < Experts; i++)
            {
                double logit = 0;
                for (int c = 0; c < Hidden; c++) logit += routerW[i * Hidden + c] * x[t * Hidden + c];
                sig[i] = 1 / (1 + Math.Exp(-logit));
                choice[i] = sig[i] + bias[i];
            }
            double[] groupScore = new double[Groups];
            for (int g = 0; g < Groups; g++)
            {
                double[] members = [.. Enumerable.Range(g * perGroup, perGroup).Select(i => choice[i]).OrderByDescending(v => v)];
                groupScore[g] = members[0] + members[1];
            }
            bool[] kept = new bool[Groups];
            for (int k = 0; k < GroupsKept; k++)
            {
                int best = -1;
                for (int g = 0; g < Groups; g++) if (!kept[g] && (best < 0 || groupScore[g] > groupScore[best])) best = g;
                kept[best] = true;
            }
            double[] masked = Enumerable.Range(0, Experts).Select(i => kept[i / perGroup] ? choice[i] : mask).ToArray();
            List<int> picks = [];
            for (int k = 0; k < TopK; k++)
            {
                int best = -1;
                for (int i = 0; i < Experts; i++) if (!picks.Contains(i) && (best < 0 || masked[i] > masked[best])) best = i;
                picks.Add(best);
            }
            double sum = picks.Sum(i => sig[i]);
            double[] y = new double[Hidden];
            foreach (int e in picks)
            {
                double weight = sig[e] / (sum + 1e-20) * Scale;
                double[] h = new double[Inter];
                for (int r = 0; r < Inter; r++)
                {
                    double gate = 0, up = 0;
                    for (int c = 0; c < Hidden; c++)
                    {
                        gate += w.Gate[e][r * Hidden + c] * x[t * Hidden + c];
                        up += w.Up[e][r * Hidden + c] * x[t * Hidden + c];
                    }
                    h[r] = gate / (1 + Math.Exp(-gate)) * up;
                }
                for (int o = 0; o < Hidden; o++)
                {
                    double acc = 0;
                    for (int r = 0; r < Inter; r++) acc += w.Down[e][o * Inter + r] * h[r];
                    y[o] += weight * acc;
                }
            }
            for (int o = 0; o < Hidden; o++) result[t * Hidden + o] = (float)y[o];
        }
        return result;
    }

    private static void AssertClose(float[] expected, float[] actual, string because)
    {
        float max = 0f;
        for (int i = 0; i < expected.Length; i++) max = MathF.Max(max, MathF.Abs(expected[i] - actual[i]));
        Assert.True(max <= Tolerance, $"{because}: max abs error {max:E3}");
    }

    private static double[] Inputs(Random rng, int n) => Rand(rng, n * Hidden, 1.0);

    [Fact]
    public void NamedRouters_EachRowUsesItsOwnRouterInOneForward()
    {
        Random rng = new(11);
        Weights w = new(rng, biasOffset: 0.0);
        const int n = 10;
        double[] x = Inputs(rng, n);
        int[] rowRouter = [0, 1, 1, 0, 1, 0, 0, 1, 0, 1];   // a mixed forward: gate and image rows interleaved

        float[] actual = Run(Block(Config(["gate", "image_gate"]), Tensors(w, named: true)), x, n, rowRouter);

        AssertClose(Reference(w, x, n, rowRouter, double.NegativeInfinity), actual, "mixed named-router forward");
    }

    [Fact]
    public void NamedRouters_ImageRowsDifferFromGateRowsOnTheSameInput()
    {
        Random rng = new(12);
        Weights w = new(rng, biasOffset: 0.0);
        const int n = 6;
        double[] x = Inputs(rng, n);
        MoeFeedForward block = Block(Config(["gate", "image_gate"]), Tensors(w, named: true));

        float[] gateOnly = Run(block, x, n, null);
        float[] imageOnly = Run(block, x, n, [.. Enumerable.Repeat(1, n)]);

        // Same input, different router: the selected experts (and so the output) must differ, else the image router is ignored.
        Assert.True(MathF.Abs(gateOnly.Zip(imageOnly).Max(p => MathF.Abs(p.First - p.Second))) > 1e-3f, "image_gate rows routed exactly as gate rows");
        AssertClose(Reference(w, x, n, null, double.NegativeInfinity), gateOnly, "all-gate rows");
        AssertClose(Reference(w, x, n, [.. Enumerable.Repeat(1, n)], double.NegativeInfinity), imageOnly, "all-image rows");
    }

    [Fact]
    public void NamedRouters_WithoutRowRouterSendEveryRowToTheGate()
    {
        Random rng = new(13);
        Weights w = new(rng, biasOffset: 0.0);
        const int n = 4;
        double[] x = Inputs(rng, n);
        MoeFeedForward block = Block(Config(["gate", "image_gate"]), Tensors(w, named: true));

        AssertClose(Reference(w, x, n, null, double.NegativeInfinity), Run(block, x, n, null), "null rowRouter");
    }

    [Fact]
    public void MaskedGroupsAreExcluded_EvenWhenAnEligibleScoreIsNegative()
    {
        // Every selection score is sigmoid(logit) - 2, so every eligible expert scores below -1. A dropped group masked with 0 would score 0 and win,
        // which is the regression this pins; minus infinity keeps every pick inside the kept groups.
        Random rng = new(21);
        Weights w = new(rng, biasOffset: -2.0);
        const int n = 5;
        double[] x = Inputs(rng, n);

        float[] actual = Run(Block(Config(null), Tensors(w, named: false)), x, n, null);

        AssertClose(Reference(w, x, n, null, mask: double.NegativeInfinity), actual, "masked groups at minus infinity");
        float[] withZero = Reference(w, x, n, null, mask: 0.0);
        Assert.True(withZero.Zip(actual).Any(p => MathF.Abs(p.First - p.Second) > 1e-4f),
            "the scenario does not separate mask 0 from minus infinity, so the regression would not catch the bug");
    }

    [Fact]
    public void RowRouterOutsideTheRouterListIsRefused()
    {
        Random rng = new(31);
        Weights w = new(rng, biasOffset: 0.0);
        MoeFeedForward block = Block(Config(["gate", "image_gate"]), Tensors(w, named: true));
        using CpuBackend backend = new();
        using Tensor input = F3(Inputs(rng, 2), 2);
        Assert.Throws<ArgumentOutOfRangeException>(() => block.Forward(backend, input, 2, null, [0, 2]));
    }

    [Fact]
    public void RowRouterOnABlockWithoutNamedRoutersIsRefused()
    {
        Random rng = new(32);
        Weights w = new(rng, biasOffset: 0.0);
        MoeFeedForward block = Block(Config(null), Tensors(w, named: false));
        using CpuBackend backend = new();
        using Tensor input = F3(Inputs(rng, 2), 2);
        Assert.Throws<ArgumentException>(() => block.Forward(backend, input, 2, null, [0, 0]));
    }

    [Fact]
    public void ComputeRouterLogitsRefusesNamedRouters()
    {
        Random rng = new(33);
        Weights w = new(rng, biasOffset: 0.0);
        MoeFeedForward block = Block(Config(["gate", "image_gate"]), Tensors(w, named: true));
        using CpuBackend backend = new();
        using Tensor input = F3(Inputs(rng, 1), 1);
        Assert.Throws<NotSupportedException>(() => block.ComputeRouterLogits(backend, input, 1));
    }

    [Fact]
    public void NamedRoutersNeedSigmoidAndGroups()
    {
        Random rng = new(34);
        Weights w = new(rng, biasOffset: 0.0);
        MoeConfig ungrouped = Config(["gate", "image_gate"]) with { ExpertGroupCount = 0, ExpertGroupUsedCount = 0 };
        Assert.Throws<NotSupportedException>(() => Block(ungrouped, Tensors(w, named: true)));
    }

    private static Tensor F1(double[] v)
    {
        Tensor t = new(new TensorShape(v.Length), DType.F32);
        for (int i = 0; i < v.Length; i++) t.AsSpan<float>()[i] = (float)v[i];
        return t;
    }

    private static Tensor F2(double[] v, int rows, int cols)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        for (int i = 0; i < v.Length; i++) t.AsSpan<float>()[i] = (float)v[i];
        return t;
    }

    private static Tensor F3(double[] v, int n)
    {
        Tensor t = new(new TensorShape(1, n, Hidden), DType.F32);
        for (int i = 0; i < v.Length; i++) t.AsSpan<float>()[i] = (float)v[i];
        return t;
    }
}
