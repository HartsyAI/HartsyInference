using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>Haru-122B's router: the experts are chosen on the router logits plus a trained bias, and weighted by a softmax over the unbiased logits of the chosen ones.
/// The reference is a line-by-line port of upstream <c>haru/models/router.py</c> (<c>biased_topk</c>) with the HF Qwen3.5-MoE expert (SwiGLU).</summary>
public sealed unsafe class SoftmaxLogitAddRoutingTests
{
    private const int Hidden = 8, Inter = 6, Experts = 10, TopK = 3, Tokens = 12;
    private static uint _rng = 0x5EED1234u;

    private static float Rand() { _rng ^= _rng << 13; _rng ^= _rng >> 17; _rng ^= _rng << 5; return ((_rng & 0xFFFF) / 65535f - 0.5f); }

    private static Tensor Random(params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        float* p = (float*)t.DataPointer;
        for (long i = 0; i < t.ElementCount; i++) p[i] = Rand();
        return t;
    }

    private static float[] Host(Tensor t) => t.AsReadOnlySpan<float>().ToArray();

    private static float Silu(float v) => v / (1f + MathF.Exp(-v));

    private static int[] Best(float[] scores)
    {
        int[] order = Enumerable.Range(0, scores.Length).OrderByDescending(i => scores[i]).ThenBy(i => i).Take(TopK).ToArray();
        return order;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ExpertsAreChosenOnBiasedLogitsAndWeightedBySoftmaxOfTheUnbiasedOnes(bool normTopKProb)
    {
        const string p = "blk.0";
        Dictionary<string, Tensor> w = new()
        {
            [$"{p}.mlp.gate.weight"] = Random(Experts, Hidden),
            [$"{p}.mlp.gate.e_score_correction_bias"] = Random(Experts),
        };
        for (int i = 0; i < Experts; i++)
        {
            w[$"{p}.mlp.experts.{i}.gate_proj.weight"] = Random(Inter, Hidden);
            w[$"{p}.mlp.experts.{i}.up_proj.weight"] = Random(Inter, Hidden);
            w[$"{p}.mlp.experts.{i}.down_proj.weight"] = Random(Hidden, Inter);
        }
        MoeConfig config = new()
        {
            NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = Inter, NormTopKProb = normTopKProb, Scoring = MoeScoring.SoftmaxLogitAdd,
        };
        using Tensor x = Random(1, Tokens, Hidden);
        float[] xs = Host(x), router = Host(w[$"{p}.mlp.gate.weight"]), bias = Host(w[$"{p}.mlp.gate.e_score_correction_bias"]);

        float[] expected = new float[Tokens * Hidden];
        int flipped = 0;
        for (int t = 0; t < Tokens; t++)
        {
            float[] logits = new float[Experts];
            for (int e = 0; e < Experts; e++)
                for (int c = 0; c < Hidden; c++) logits[e] += xs[t * Hidden + c] * router[e * Hidden + c];
            int[] picks = Best(logits.Select((l, e) => l + bias[e]).ToArray());
            if (!picks.OrderBy(i => i).SequenceEqual(Best(logits).OrderBy(i => i))) flipped++;
            float max = picks.Max(e => logits[e]);
            float sum = picks.Sum(e => MathF.Exp(logits[e] - max));
            foreach (int e in picks)
            {
                float weight = MathF.Exp(logits[e] - max) / sum;
                float[] g = Host(w[$"{p}.mlp.experts.{e}.gate_proj.weight"]), u = Host(w[$"{p}.mlp.experts.{e}.up_proj.weight"]), d = Host(w[$"{p}.mlp.experts.{e}.down_proj.weight"]);
                float[] act = new float[Inter];
                for (int i = 0; i < Inter; i++)
                {
                    float gv = 0, uv = 0;
                    for (int c = 0; c < Hidden; c++) { gv += xs[t * Hidden + c] * g[i * Hidden + c]; uv += xs[t * Hidden + c] * u[i * Hidden + c]; }
                    act[i] = Silu(gv) * uv;
                }
                for (int c = 0; c < Hidden; c++)
                    for (int i = 0; i < Inter; i++) expected[t * Hidden + c] += weight * d[c * Inter + i] * act[i];
            }
        }
        Assert.True(flipped > 0, "the bias must change at least one token's experts, or the test cannot tell the modes apart");

        using CpuBackend backend = new();
        MoeFeedForward block = new(config, Hidden, lowVram: false);
        block.LoadWeights(w, p);
        using Tensor actual = block.Forward(backend, x, Tokens);

        ReadOnlySpan<float> got = actual.AsReadOnlySpan<float>();
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++) worst = MathF.Max(worst, MathF.Abs(expected[i] - got[i]));
        Assert.True(worst < 1e-5f, $"worst difference {worst:E2}");
        foreach (Tensor tensor in w.Values) tensor.Dispose();
    }

    [Fact]
    public void ABiasIsRequired()
    {
        const string p = "blk.0";
        Dictionary<string, Tensor> w = new() { [$"{p}.mlp.gate.weight"] = Random(Experts, Hidden) };
        for (int i = 0; i < Experts; i++)
        {
            w[$"{p}.mlp.experts.{i}.gate_proj.weight"] = Random(Inter, Hidden);
            w[$"{p}.mlp.experts.{i}.up_proj.weight"] = Random(Inter, Hidden);
            w[$"{p}.mlp.experts.{i}.down_proj.weight"] = Random(Hidden, Inter);
        }
        MoeConfig config = new() { NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = Inter, Scoring = MoeScoring.SoftmaxLogitAdd };
        MoeFeedForward block = new(config, Hidden, lowVram: false);
        Assert.Throws<InvalidDataException>(() => block.LoadWeights(w, p));
        foreach (Tensor tensor in w.Values) tensor.Dispose();
    }

    [Fact]
    public void TopologyUsesAHostRouterWithALogitSpaceBias()
    {
        TransformerConfig config = new()
        {
            HiddenSize = Hidden, NumLayers = 1, NumHeads = 1, NumKvHeads = 1, HeadDim = Hidden, IntermediateSize = Inter, VocabSize = 8,
            Moe = new MoeConfig { NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = Inter, Scoring = MoeScoring.SoftmaxLogitAdd },
        };
        HartsyInference.Core.Moe.RouterDescriptor router = MoeTopologyFactory.FromTransformer(config).Layers[0].Moe!.Router;
        Assert.True(router.HasSelectionBias);
        Assert.Equal(HartsyInference.Core.Moe.SelectionBiasSpace.Logit, router.BiasSpace);
        Assert.False(router.CanLowerToBackend);
    }

    [Fact]
    public void GroupLimitedRoutingCannotBeCombinedWithTheLogitBias()
    {
        MoeConfig config = new()
        {
            NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = Inter, Scoring = MoeScoring.SoftmaxLogitAdd,
            ExpertGroupCount = 2, ExpertGroupUsedCount = 1,
        };
        TransformerConfig model = new()
        {
            HiddenSize = Hidden, NumLayers = 1, NumHeads = 1, NumKvHeads = 1, HeadDim = Hidden, IntermediateSize = Inter, VocabSize = 8, Moe = config,
        };
        Assert.Throws<NotSupportedException>(() => MoeTopologyFactory.FromTransformer(model));
        MoeFeedForward block = new(config, Hidden, lowVram: false);
        Assert.Throws<NotSupportedException>(() => block.LoadWeights(new Dictionary<string, Tensor>(), "blk.0"));
    }
}
