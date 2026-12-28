using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Backends;
using HartsyInference.LLM.Tests.Kimi;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Tests.Quant;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Quant;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The MoE mathematics Ergo needs in <see cref="MoeFeedForward"/>, each checked against a double-precision transcription of <c>modeling_ergo.py</c>
/// (<c>ErgoTopkRouter</c>, <c>ErgoExperts</c>, <c>ErgoExpertNorm</c>, <c>ErgoSharedExpert</c>): sigmoid scores, selection-only bias, <c>sum + 1e-20</c> renormalization,
/// ungated ReLU² experts, RMS-then-expert-scale per route, and a shared expert with its own output norm.</summary>
public sealed class ErgoMoeMathTests
{
    private const int Hidden = 32, Inter = 32, SharedInter = 24, Experts = 8, TopK = 3, Tokens = 6;
    private const double Scale = 2.8284271247461903;
    private const double Eps = 1e-12;
    private const string P = "L0";
    private const float Tolerance = 3e-5f;

    private sealed class Weights(Random rng)
    {
        public float[] Router = Rand(rng, Experts * Hidden, 1.0), Bias = Rand(rng, Experts, 0.3), ExpertScale = RandPositive(rng, Experts * Hidden),
            MuseScale = RandPositive(rng, Hidden), SharedUp = Rand(rng, SharedInter * Hidden, 0.3), SharedDown = Rand(rng, Hidden * SharedInter, 0.3),
            SharedNorm = RandPositive(rng, Hidden);
        public float[][] Up = [.. Enumerable.Range(0, Experts).Select(_ => Rand(rng, Inter * Hidden, 0.3))];
        public float[][] Down = [.. Enumerable.Range(0, Experts).Select(_ => Rand(rng, Hidden * Inter, 0.3))];
    }

    private static float[] Rand(Random rng, int n, double range) => [.. Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * range))];

    private static float[] RandPositive(Random rng, int n) => [.. Enumerable.Range(0, n).Select(_ => (float)(0.5 + rng.NextDouble()))];

    private static Tensor T(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    private static MoeConfig Config(ExpertOutputNorm norm = ExpertOutputNorm.RmsThenExpertScale, bool sharedNorm = true, double routedScale = Scale) => new()
    {
        NumExperts = Experts,
        NumExpertsPerTok = TopK,
        MoeIntermediateSize = Inter,
        NormTopKProb = true,
        Scoring = MoeScoring.Sigmoid,
        SharedExpertIntermediateSize = SharedInter,
        Activation = ActivationKind.ReluSquared,
        GatedRoutedExperts = false,
        GatedSharedExpert = false,
        SharedExpertOutputNorm = sharedNorm,
        SharedExpertOutputNormEps = (float)Eps,
        ExpertOutputNorm = norm,
        PostExpertNormEps = (float)Eps,
        RenormConvention = RenormConvention.AddEpsilon,
        RoutedScalingFactor = (float)routedScale,
    };

    private static Dictionary<string, Tensor> Tensors(Weights w, ExpertOutputNorm norm, bool sharedNorm, int firstExpert = 0, int count = Experts, bool withExperts = true)
    {
        Dictionary<string, Tensor> t = new(StringComparer.Ordinal)
        {
            [$"{P}.mlp.gate.weight"] = T(w.Router, Experts, Hidden),
            [$"{P}.mlp.gate.e_score_correction_bias"] = T(w.Bias, Experts),
            [$"{P}.mlp.shared_expert.up_proj.weight"] = T(w.SharedUp, SharedInter, Hidden),
            [$"{P}.mlp.shared_expert.down_proj.weight"] = T(w.SharedDown, Hidden, SharedInter),
        };
        if (sharedNorm) t[$"{P}.mlp.shared_expert.norm.weight"] = T(w.SharedNorm, Hidden);
        if (norm == ExpertOutputNorm.RmsThenExpertScale) t[$"{P}.mlp.post_expert_norm.weight"] = T(w.ExpertScale, Experts, Hidden);
        if (norm == ExpertOutputNorm.ScaleThenRms) t[$"{P}.mlp.post_expert_norm.weight"] = T(w.MuseScale, Hidden);
        if (!withExperts) return t;
        for (int e = firstExpert; e < firstExpert + count; e++)
        {
            t[$"{P}.mlp.experts.{e}.up_proj.weight"] = T(w.Up[e], Inter, Hidden);
            t[$"{P}.mlp.experts.{e}.down_proj.weight"] = T(w.Down[e], Hidden, Inter);
        }
        return t;
    }

    [Theory]
    [InlineData(ExpertOutputNorm.RmsThenExpertScale)]
    [InlineData(ExpertOutputNorm.ScaleThenRms)]
    public void LayerOwnsTwoConvertedNormsAndOneGeneratedVector(ExpertOutputNorm norm)
    {
        Dictionary<string, Tensor> weights = Tensors(new Weights(new Random(77)), norm, sharedNorm: true);
        List<Tensor> owned = [];
        try
        {
            foreach (string key in new[] { $"{P}.mlp.post_expert_norm.weight", $"{P}.mlp.shared_expert.norm.weight" })
            {
                using Tensor source = weights[key];
                weights[key] = source.CastTo(DType.BF16);
            }
            MoeFeedForward block = new(Config(norm), Hidden, lowVram: false);
            block.LoadWeights(weights, P, owned);
            Assert.Equal(3, owned.Count);
            Assert.All(owned, tensor =>
            {
                Assert.Equal(DType.F32, tensor.DType);
                Assert.DoesNotContain(tensor, weights.Values);
            });
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static double Relu2(double v) => v > 0 ? v * v : 0;

    private static double[] Rms(double[] v, double[]? weight = null)
    {
        double mean = v.Sum(static a => a * a) / v.Length;
        double inv = 1.0 / Math.Sqrt(mean + Eps);
        return [.. v.Select((a, i) => a * inv * (weight?[i] ?? 1.0))];
    }

    private static double[] Mat(float[] w, int rows, int cols, double[] x) =>
        [.. Enumerable.Range(0, rows).Select(r => Enumerable.Range(0, cols).Sum(c => (double)w[r * cols + c] * x[c]))];

    /// <summary>One expert's output before the norm: <c>down(relu²(up(x)))</c>.</summary>
    private static double[] ExpertRaw(Weights w, int e, double[] x) =>
        Mat(w.Down[e], Hidden, Inter, [.. Mat(w.Up[e], Inter, Hidden, x).Select(Relu2)]);

    private static double[] ExpertNormed(Weights w, int e, double[] x, ExpertOutputNorm norm, float[]? up = null, float[]? down = null)
    {
        double[] raw = up is null ? ExpertRaw(w, e, x) : Mat(down!, Hidden, Inter, [.. Mat(up, Inter, Hidden, x).Select(Relu2)]);
        return norm switch
        {
            ExpertOutputNorm.RmsThenExpertScale => [.. Rms(raw).Select((v, h) => v * w.ExpertScale[e * Hidden + h])],
            ExpertOutputNorm.ScaleThenRms => Rms([.. raw.Select((v, h) => v * w.MuseScale[h])]),
            _ => raw,
        };
    }

    private static double[] Reference(Weights w, float[] x, ExpertOutputNorm norm, bool sharedNorm, double routedScale = Scale, Func<int, double[], double[]>? expert = null)
    {
        double[] result = new double[Tokens * Hidden];
        for (int t = 0; t < Tokens; t++)
        {
            double[] xt = [.. x.Skip(t * Hidden).Take(Hidden).Select(static v => (double)v)];
            double[] score = [.. Mat(w.Router, Experts, Hidden, xt).Select(static l => 1.0 / (1.0 + Math.Exp(-l)))];
            int[] pick = [.. Enumerable.Range(0, Experts).OrderByDescending(e => score[e] + w.Bias[e]).ThenBy(static e => e).Take(TopK)];
            double sum = pick.Sum(e => score[e]);
            double[] y = new double[Hidden];
            foreach (int e in pick)
            {
                double weight = score[e] / (sum + 1e-20) * routedScale;
                double[] row = expert is null ? ExpertNormed(w, e, xt, norm) : expert(e, xt);
                for (int h = 0; h < Hidden; h++) y[h] += weight * row[h];
            }
            double[] shared = Mat(w.SharedDown, Hidden, SharedInter, [.. Mat(w.SharedUp, SharedInter, Hidden, xt).Select(Relu2)]);
            if (sharedNorm) shared = Rms(shared, [.. w.SharedNorm.Select(static v => (double)v)]);
            for (int h = 0; h < Hidden; h++) result[t * Hidden + h] = y[h] + shared[h];
        }
        return result;
    }

    private static void AssertClose(double[] want, Tensor got, string label)
    {
        ReadOnlySpan<float> actual = got.AsReadOnlySpan<float>();
        Assert.Equal(want.Length, actual.Length);
        double worst = 0;
        for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(want[i] - actual[i]));
        Assert.True(worst <= Tolerance, $"{label}: largest difference {worst:E3}, bound {Tolerance:E1}.");
    }

    private static (float[] X, Tensor Input) Input(Random rng)
    {
        float[] x = Rand(rng, Tokens * Hidden, 1.0);
        return (x, T(x, 1, Tokens, Hidden));
    }

    [Fact]
    public void UngatedF32Experts_WithBothNorms_MatchTheErgoReference()
    {
        Random rng = new(11);
        Weights w = new(rng);
        (float[] x, Tensor input) = Input(rng);
        using Tensor _ = input;
        MoeFeedForward block = new(Config(), Hidden, lowVram: false);
        block.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), P);
        using CpuBackend cpu = new();

        using Tensor actual = block.Forward(cpu, input, Tokens);

        AssertClose(Reference(w, x, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), actual, "ungated F32 experts");
    }

    [Fact]
    public void UngatedPackedExperts_MatchTheErgoReferenceOnTheirDequantizedValues()
    {
        Random rng = new(12);
        Weights w = new(rng);
        List<PackedMxfp4Expert> packed = [];
        for (int e = 0; e < Experts; e++)
        {
            PackedMxfp4Projection up = PackedMoeTests.Pack(rng, Inter, Hidden, out float[] upValues);
            PackedMxfp4Projection down = PackedMoeTests.Pack(rng, Hidden, Inter, out float[] downValues);
            packed.Add(new PackedMxfp4Expert(null, up, down));
            w.Up[e] = upValues;
            w.Down[e] = downValues;
        }
        (float[] x, Tensor input) = Input(rng);
        using Tensor _ = input;
        MoeFeedForward block = new(Config(), Hidden, lowVram: false);
        block.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true, withExperts: false), P);
        block.LoadPackedExperts(packed);
        using CpuBackend cpu = new();

        using Tensor actual = block.Forward(cpu, input, Tokens);

        AssertClose(Reference(w, x, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), actual, "ungated packed experts");
    }

    [Fact]
    public void SharedExpertAlone_IsNotDroppedWhenTheRoutedWeightsAreZero()
    {
        Random rng = new(13);
        Weights w = new(rng);
        (float[] x, Tensor input) = Input(rng);
        using Tensor _ = input;
        MoeFeedForward block = new(Config(routedScale: 0), Hidden, lowVram: false);
        block.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), P);
        using CpuBackend cpu = new();

        using Tensor actual = block.Forward(cpu, input, Tokens);

        double[] want = Reference(w, x, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true, routedScale: 0);
        Assert.True(want.Any(static v => Math.Abs(v) > 1e-3), "The reference shared expert should be nonzero.");
        AssertClose(want, actual, "shared expert alone");
    }

    [Fact]
    public void SharedExpertNorm_ChangesTheOutputAndMatchesItsReference()
    {
        Random rng = new(14);
        Weights w = new(rng);
        (float[] x, Tensor input) = Input(rng);
        using Tensor _ = input;
        using CpuBackend cpu = new();
        MoeFeedForward plain = new(Config(sharedNorm: false), Hidden, lowVram: false);
        plain.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: false), P);
        MoeFeedForward normed = new(Config(sharedNorm: true), Hidden, lowVram: false);
        normed.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), P);

        using Tensor withoutNorm = plain.Forward(cpu, input, Tokens);
        using Tensor withNorm = normed.Forward(cpu, input, Tokens);

        AssertClose(Reference(w, x, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: false), withoutNorm, "no shared norm");
        AssertClose(Reference(w, x, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), withNorm, "shared norm");
        Assert.True(MaxDifference(withoutNorm, withNorm) > 1e-2, "The shared-expert norm must change the result.");
    }

    [Fact]
    public void ExpertNormOrders_AreDifferentFunctionsAndEachMatchesItsReference()
    {
        Random rng = new(15);
        Weights w = new(rng);
        (float[] x, Tensor input) = Input(rng);
        using Tensor _ = input;
        using CpuBackend cpu = new();
        MoeFeedForward ergo = new(Config(ExpertOutputNorm.RmsThenExpertScale), Hidden, lowVram: false);
        ergo.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), P);
        MoeFeedForward muse = new(Config(ExpertOutputNorm.ScaleThenRms), Hidden, lowVram: false);
        muse.LoadWeights(Tensors(w, ExpertOutputNorm.ScaleThenRms, sharedNorm: true), P);

        using Tensor ergoOut = ergo.Forward(cpu, input, Tokens);
        using Tensor museOut = muse.Forward(cpu, input, Tokens);

        AssertClose(Reference(w, x, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), ergoOut, "RMS then expert scale");
        AssertClose(Reference(w, x, ExpertOutputNorm.ScaleThenRms, sharedNorm: true), museOut, "scale then RMS");
        Assert.True(MaxDifference(ergoOut, museOut) > 1e-2, "The two orders must not agree on these weights.");
    }

    [Fact]
    public void NoExpertNorm_RunsTheBareExperts()
    {
        Random rng = new(16);
        Weights w = new(rng);
        (float[] x, Tensor input) = Input(rng);
        using Tensor _ = input;
        MoeFeedForward block = new(Config(ExpertOutputNorm.None), Hidden, lowVram: false);
        block.LoadWeights(Tensors(w, ExpertOutputNorm.None, sharedNorm: true), P);
        using CpuBackend cpu = new();

        using Tensor actual = block.Forward(cpu, input, Tokens);

        AssertClose(Reference(w, x, ExpertOutputNorm.None, sharedNorm: true), actual, "no expert norm");
    }

    [Fact]
    public void ApplyLocalExperts_AppliesEachExpertsOwnScaleOnAShard()
    {
        Random rng = new(17);
        Weights w = new(rng);
        MoeFeedForward shard = new(Config(), Hidden, lowVram: false);
        shard.ShardExperts(2, 3);
        shard.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true, firstExpert: 2, count: 3), P);
        int[] ids = [2, 4, 4, 3];
        float[] rows = Rand(rng, ids.Length * Hidden, 1.0);
        using Tensor input = T(rows, 1, ids.Length, Hidden);
        using Tensor output = T(new float[ids.Length * Hidden], 1, ids.Length, Hidden);
        using CpuBackend cpu = new();

        shard.ApplyLocalExperts(cpu, input, ids.Length, ids, output);

        double[] want = [.. ids.SelectMany((e, i) => ExpertNormed(w, e, [.. rows.Skip(i * Hidden).Take(Hidden).Select(static v => (double)v)], ExpertOutputNorm.RmsThenExpertScale))];
        AssertClose(want, output, "expert-parallel rows");
    }

    private static double MaxDifference(Tensor a, Tensor b)
    {
        ReadOnlySpan<float> x = a.AsReadOnlySpan<float>(), y = b.AsReadOnlySpan<float>();
        double worst = 0;
        for (int i = 0; i < x.Length; i++) worst = Math.Max(worst, Math.Abs(x[i] - y[i]));
        return worst;
    }

    [Fact]
    public void AddEpsilonRenormalization_DiffersFromTheMaxClampWhenTheSelectedScoresUnderflow()
    {
        // sigmoid(-46.0517) is 1e-20: two picked scores sum to 2e-20, so max(sum, 1e-20) divides by 2e-20 and sum + 1e-20 by 3e-20.
        const float logit = -46.0517f;
        float[] logits = [logit, logit, -60f, -60f];

        float clamp = FirstWeight(RenormConvention.MaxClamp, logits);
        float add = FirstWeight(RenormConvention.AddEpsilon, logits);

        Assert.Equal(0.5f, clamp, 3);
        Assert.Equal(1f / 3f, add, 3);
    }

    private static float FirstWeight(RenormConvention convention, float[] logits)
    {
        MoeConfig config = new()
        {
            NumExperts = 4,
            NumExpertsPerTok = 2,
            MoeIntermediateSize = 4,
            Scoring = MoeScoring.Sigmoid,
            NormTopKProb = true,
            RenormConvention = convention,
        };
        MoeFeedForward block = new(config, 4, lowVram: false);
        List<int>[] tokens = [[], [], [], []];
        List<float>[] weights = [[], [], [], []];

        block.Route(logits, 1, 4, 2, tokens, weights);

        return weights[0][0];
    }

    [Fact]
    public void NewOptions_DefaultToTheBehaviourEveryEarlierModelHas()
    {
        MoeConfig config = new() { NumExperts = 4, NumExpertsPerTok = 2, MoeIntermediateSize = 8 };

        Assert.True(config.GatedRoutedExperts);
        Assert.True(config.GatedSharedExpert);
        Assert.False(config.SharedExpertOutputNorm);
        Assert.Equal(ExpertOutputNorm.None, config.ExpertOutputNorm);
        Assert.Equal(RenormConvention.MaxClamp, config.RenormConvention);
    }

    [Fact]
    public void UngatedOrPerExpertNormBlocks_AreRefusedByNameOnThePathsThatCannotRunThem()
    {
        MoeFeedForward ungated = new(Config(ExpertOutputNorm.None), Hidden, lowVram: false);
        NotSupportedException offload = Assert.Throws<NotSupportedException>(() => ungated.AttachOffload(null!, 0));
        Assert.Contains("ungated", offload.Message, StringComparison.Ordinal);
        NotSupportedException runtime = Assert.Throws<NotSupportedException>(() => ungated.UseHostExpertRuntime = true);
        Assert.Contains("ungated", runtime.Message, StringComparison.Ordinal);

        MoeConfig gatedPerExpert = Config(ExpertOutputNorm.RmsThenExpertScale) with { GatedRoutedExperts = false };
        MoeFeedForward perExpert = new(gatedPerExpert, Hidden, lowVram: false);
        Assert.Throws<NotSupportedException>(() => perExpert.AttachOffload(null!, 0));
    }

    [Fact]
    public void DeviceRoutedPaths_ReportIneligibleInsteadOfThrowing()
    {
        Random rng = new(18);
        Weights w = new(rng);
        MoeFeedForward block = new(Config(), Hidden, lowVram: false);
        block.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), P);
        using CpuBackend cpu = new();

        Assert.False(block.CanRunIndexed(cpu));
        Assert.False(block.CanRunGrouped(cpu));
    }

    [Fact]
    public void PackedGate_MustAgreeWithTheBlocksGating()
    {
        Random rng = new(19);
        PackedMxfp4Projection up = PackedMoeTests.Pack(rng, Inter, Hidden, out _);
        PackedMxfp4Projection down = PackedMoeTests.Pack(rng, Hidden, Inter, out _);
        PackedMxfp4Projection gate = PackedMoeTests.Pack(rng, Inter, Hidden, out _);
        Weights w = new(rng);
        List<PackedMxfp4Expert> withGate = [.. Enumerable.Range(0, Experts).Select(_ => new PackedMxfp4Expert(gate, up, down))];
        List<PackedMxfp4Expert> withoutGate = [.. Enumerable.Range(0, Experts).Select(_ => new PackedMxfp4Expert(null, up, down))];

        MoeFeedForward ungated = new(Config(), Hidden, lowVram: false);
        ungated.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true, withExperts: false), P);
        Assert.Throws<InvalidDataException>(() => ungated.LoadPackedExperts(withGate));

        MoeFeedForward gated = new(Config() with { GatedRoutedExperts = true }, Hidden, lowVram: false);
        gated.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true, withExperts: false), P);
        Assert.Throws<InvalidDataException>(() => gated.LoadPackedExperts(withoutGate));
    }

    [Fact]
    public void UngatedBlock_EnumeratesUpAndDownOnly_AndTheNormTensors()
    {
        Random rng = new(20);
        Weights w = new(rng);
        MoeFeedForward block = new(Config(), Hidden, lowVram: false);
        block.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), P);

        Assert.Equal(2 * Experts, block.EnumerateExpertWeights().Count());
        Assert.Equal(2, block.EnumerateExpertGroups().Count());
        // router, bias, shared up and down, shared norm, the ones vector, one scale row per expert (the [E, hidden] matrix is not listed beside its rows)
        Assert.Equal(1 + 1 + 2 + 1 + 1 + Experts, block.EnumerateDenseWeights().Count());
    }

    // The ungated packed block with its per-expert and shared norms on a device backend, against the same block with F32 experts on the CPU.
    private static double DeviceVersusCpu(IBackend device)
    {
        Random rng = new(31);
        Weights w = new(rng);
        List<PackedMxfp4Expert> packed = [];
        for (int e = 0; e < Experts; e++)
        {
            PackedMxfp4Projection up = PackedMoeTests.Pack(rng, Inter, Hidden, out float[] upValues);
            PackedMxfp4Projection down = PackedMoeTests.Pack(rng, Hidden, Inter, out float[] downValues);
            packed.Add(new PackedMxfp4Expert(null, up, down));
            w.Up[e] = upValues;
            w.Down[e] = downValues;
        }
        (float[] _x, Tensor input) = Input(rng);
        using Tensor _unused = input;
        MoeFeedForward reference = new(Config(), Hidden, lowVram: false);
        reference.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true), P);
        MoeFeedForward onDevice = new(Config(), Hidden, lowVram: false);
        onDevice.LoadWeights(Tensors(w, ExpertOutputNorm.RmsThenExpertScale, sharedNorm: true, withExperts: false), P);
        onDevice.LoadPackedExperts(packed);
        using CpuBackend cpu = new();

        using Tensor want = reference.Forward(cpu, input, Tokens);
        using Tensor got = onDevice.Forward(device, input, Tokens);

        ReadOnlySpan<float> a = want.AsReadOnlySpan<float>(), b = got.AsReadOnlySpan<float>();
        double worst = 0;
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]) / Math.Max(1.0, Math.Abs(a[i])));
        return worst;
    }

    [CudaFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_UngatedPackedBlock_MatchesTheCpuF32Block_ExactGemms()
    {
        using HartsyInference.Cuda.CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        PackedMxfp4CudaTests.RequireDeviceKernel(backend);
        using ExactGemmScope exact = new(backend);

        double worst = DeviceVersusCpu(backend);

        Assert.True(worst <= 1e-4, $"largest relative difference {worst:E3}");
    }

    [VulkanFact]
    [Trait("Category", "GpuIntegration")]
    public void Vulkan_UngatedPackedBlock_MatchesTheCpuF32Block()
    {
        using HartsyInference.Vulkan.VulkanBackend backend = new();

        double worst = DeviceVersusCpu(backend);

        Assert.True(worst <= 1e-4, $"largest relative difference {worst:E3}");
    }
}
