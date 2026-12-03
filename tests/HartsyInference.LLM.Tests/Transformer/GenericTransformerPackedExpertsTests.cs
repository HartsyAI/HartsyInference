using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Tests.Kimi;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Quant;

namespace HartsyInference.LLM.Tests.Transformer;

/// <summary>What <see cref="GenericTransformer"/> adds for a checkpoint like Ergo's: MXFP4-packed ungated experts installed per layer, a fused
/// <c>qkv_proj</c> weight used as it is, and the layer tap through a layer-split forward. Each is checked against the same model loaded the long way.</summary>
public sealed class GenericTransformerPackedExpertsTests
{
    private const int Hidden = 32, Heads = 4, KvHeads = 2, HeadDim = 8, Inter = 32, Vocab = 24, Experts = 8, TopK = 3, ExpertInter = 32;
    private const float Tolerance = 1e-4f;

    private static TransformerConfig Config() => new()
    {
        HiddenSize = Hidden, NumLayers = 3, NumHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim, IntermediateSize = Inter,
        VocabSize = Vocab, MaxPositionEmbeddings = 64, AttentionBias = false, QkNorm = false, TieWordEmbeddings = false,
        Moe = new MoeConfig
        {
            NumExperts = Experts, NumExpertsPerTok = TopK, MoeIntermediateSize = ExpertInter, NormTopKProb = true, Scoring = MoeScoring.Sigmoid,
            GatedRoutedExperts = false, Activation = ActivationKind.ReluSquared, FirstDenseLayers = 1,
            ExpertOutputNorm = ExpertOutputNorm.RmsThenExpertScale, PostExpertNormEps = 1e-6f,
            RenormConvention = RenormConvention.AddEpsilon,
        },
    };

    private static float[] Rand(Random rng, int n, double range = 0.3) => [.. Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * range))];

    private static Tensor T(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    private sealed class Model(bool packed, bool fusedQkv, int seed) : IDisposable
    {
        public readonly TransformerConfig Cfg = Config();
        public readonly List<Tensor> Owned = [];
        public GenericTransformer Transformer = null!;
        public readonly CpuBackend Backend = new();

        private Tensor Own(Tensor t) { Owned.Add(t); return t; }

        public Model Build()
        {
            // The same random stream for every variant, so the two builds hold the same numbers.
            Random rng = new(seed);
            Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
            {
                ["model.embed_tokens.weight"] = Own(T(Rand(rng, Vocab * Hidden, 0.5), Vocab, Hidden)),
                ["model.norm.weight"] = Own(T(Enumerable.Repeat(1f, Hidden).ToArray(), Hidden)),
                ["lm_head.weight"] = Own(T(Rand(rng, Vocab * Hidden, 0.5), Vocab, Hidden)),
            };
            List<(int Layer, List<PackedMxfp4Expert> Experts)> packedLayers = [];
            for (int l = 0; l < Cfg.NumLayers; l++)
            {
                string p = $"model.layers.{l}";
                w[$"{p}.input_layernorm.weight"] = Own(T(Rand(rng, Hidden, 0.2).Select(v => 1f + v).ToArray(), Hidden));
                w[$"{p}.post_attention_layernorm.weight"] = Own(T(Rand(rng, Hidden, 0.2).Select(v => 1f + v).ToArray(), Hidden));
                float[] q = Rand(rng, Heads * HeadDim * Hidden), k = Rand(rng, KvHeads * HeadDim * Hidden), v = Rand(rng, KvHeads * HeadDim * Hidden);
                if (fusedQkv) w[$"{p}.self_attn.qkv_proj.weight"] = Own(T([.. q, .. k, .. v], (Heads + 2 * KvHeads) * HeadDim, Hidden));
                else
                {
                    w[$"{p}.self_attn.q_proj.weight"] = Own(T(q, Heads * HeadDim, Hidden));
                    w[$"{p}.self_attn.k_proj.weight"] = Own(T(k, KvHeads * HeadDim, Hidden));
                    w[$"{p}.self_attn.v_proj.weight"] = Own(T(v, KvHeads * HeadDim, Hidden));
                }
                w[$"{p}.self_attn.o_proj.weight"] = Own(T(Rand(rng, Hidden * Heads * HeadDim), Hidden, Heads * HeadDim));
                if (!Cfg.IsMoeLayer(l))
                {
                    w[$"{p}.mlp.gate_proj.weight"] = Own(T(Rand(rng, Inter * Hidden), Inter, Hidden));
                    w[$"{p}.mlp.up_proj.weight"] = Own(T(Rand(rng, Inter * Hidden), Inter, Hidden));
                    w[$"{p}.mlp.down_proj.weight"] = Own(T(Rand(rng, Hidden * Inter), Hidden, Inter));
                    continue;
                }
                w[$"{p}.mlp.gate.weight"] = Own(T(Rand(rng, Experts * Hidden, 1.0), Experts, Hidden));
                w[$"{p}.mlp.gate.e_score_correction_bias"] = Own(T(Rand(rng, Experts, 0.2), Experts));
                w[$"{p}.mlp.post_expert_norm.weight"] = Own(T(Rand(rng, Experts * Hidden, 0.2).Select(x => 1f + x).ToArray(), Experts, Hidden));
                List<PackedMxfp4Expert> experts = [];
                for (int e = 0; e < Experts; e++)
                {
                    PackedMxfp4Projection up = PackedMoeTests.Pack(rng, ExpertInter, Hidden, out float[] upValues);
                    PackedMxfp4Projection down = PackedMoeTests.Pack(rng, Hidden, ExpertInter, out float[] downValues);
                    Owned.Add(up.Packed);
                    Owned.Add(up.Recipe.Scale!);
                    Owned.Add(down.Packed);
                    Owned.Add(down.Recipe.Scale!);
                    experts.Add(new PackedMxfp4Expert(null, up, down));
                    if (!packed)
                    {
                        w[$"{p}.mlp.experts.{e}.up_proj.weight"] = Own(T(upValues, ExpertInter, Hidden));
                        w[$"{p}.mlp.experts.{e}.down_proj.weight"] = Own(T(downValues, Hidden, ExpertInter));
                    }
                }
                if (packed) packedLayers.Add((l, experts));
            }
            Transformer = new GenericTransformer(Cfg);
            Transformer.LoadWeights(w, "model", "lm_head.weight");
            foreach ((int layer, List<PackedMxfp4Expert> experts) in packedLayers) Transformer.LoadPackedExperts(layer, experts);
            return this;
        }

        public void Dispose()
        {
            Transformer.Dispose();
            Backend.Dispose();
            foreach (Tensor t in Owned) t.Dispose();
        }
    }

    private static float[] Run(Model m, int[] ids, Action<int, Tensor>? tap = null, LlmPlacement? placement = null)
    {
        using KvCache cache = new(m.Cfg.NumLayers, 1, m.Cfg.NumKvHeads, m.Cfg.HeadDim);
        Tensor hidden = placement is null
            ? m.Transformer.ForwardStaged(LlmPlacement.Single(m.Backend, m.Cfg.NumLayers), ids, 0, cache, layerTap: tap)
            : m.Transformer.ForwardStaged(placement, ids, 0, cache, layerTap: tap);
        using (hidden) return [.. hidden.AsReadOnlySpan<float>().ToArray()];
    }

    private static void AssertClose(float[] want, float[] got, string label)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        Assert.True(worst <= Tolerance, $"{label}: largest difference {worst:E3}, bound {Tolerance:E1}.");
    }

    private static readonly int[] Prompt = [3, 17, 5, 11, 2, 9];

    [Fact]
    public void PackedExperts_InstalledPerLayer_MatchTheSameModelWithItsExpertsLoadedAsF32()
    {
        using Model dense = new Model(packed: false, fusedQkv: false, seed: 5).Build();
        using Model packed = new Model(packed: true, fusedQkv: false, seed: 5).Build();

        AssertClose(Run(dense, Prompt), Run(packed, Prompt), "packed vs F32 experts");
    }

    [Fact]
    public void FusedQkvCheckpoint_MatchesTheSplitCheckpoint_AndListsNoBytesTwice()
    {
        using Model split = new Model(packed: false, fusedQkv: false, seed: 6).Build();
        using Model fused = new Model(packed: false, fusedQkv: true, seed: 6).Build();

        AssertClose(Run(split, Prompt), Run(fused, Prompt), "fused vs split qkv");

        // The row views share the fused weight's storage, so a preload must never list them beside it.
        HashSet<Tensor> listed = new(ReferenceEqualityComparer.Instance);
        foreach (Tensor t in fused.Transformer.EnumerateWeights(includeRedundantSplits: true))
            Assert.True(listed.Add(t), "a tensor is listed twice");
        // Only the dense layer's gate and up originals are redundant splits; q, k and v are views of the fused weight and are never listed.
        Assert.Equal(2, listed.Count - fused.Transformer.EnumerateWeights(includeRedundantSplits: false).Count());
    }

    [Fact]
    public void FusedQkvWithTheWrongRowCount_IsRefusedByName()
    {
        TransformerConfig cfg = Config();
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = T(new float[Vocab * Hidden], Vocab, Hidden),
            ["model.norm.weight"] = T(new float[Hidden], Hidden),
            ["model.layers.0.input_layernorm.weight"] = T(new float[Hidden], Hidden),
            ["model.layers.0.post_attention_layernorm.weight"] = T(new float[Hidden], Hidden),
            ["model.layers.0.self_attn.qkv_proj.weight"] = T(new float[10 * Hidden], 10, Hidden),
        };
        using GenericTransformer t = new(cfg with { NumLayers = 1 });
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => t.LoadWeights(w, "model", "lm_head.weight"));
        Assert.Contains("qkv_proj", ex.Message, StringComparison.Ordinal);
        foreach (Tensor x in w.Values) x.Dispose();
    }

    [Fact]
    public void PackedExperts_ListTheirScalesBesideTheirBytes_InGroupsPerProjection()
    {
        using Model packed = new Model(packed: true, fusedQkv: false, seed: 7).Build();

        List<Tensor> all = [.. packed.Transformer.EnumerateWeights()];
        List<IReadOnlyList<Tensor>> groups = [.. packed.Transformer.EnumerateWeightGroups()];
        int moeLayers = packed.Cfg.NumLayers - 1;
        // up and down, bytes and scales, for every expert of every MoE layer
        Assert.Equal(4 * Experts * moeLayers, all.Count(t => t.DType == DType.U8));
        Assert.Equal(4 * moeLayers, groups.Count(g => g.Count == Experts && g[0].DType == DType.U8));
        // every tensor once across the groups
        Assert.Equal(all.Count, groups.Sum(g => g.Count));
    }

    [Fact]
    public void LayerTap_ReachesEveryLayerThroughTheStagedForward_WithTheSameValuesAsTheSingleStageRun()
    {
        using Model m = new Model(packed: true, fusedQkv: true, seed: 8).Build();
        List<(int Layer, float[] Hidden)> single = [], staged = [];
        float[] a = Run(m, Prompt, (i, h) => single.Add((i, [.. h.AsReadOnlySpan<float>().ToArray()])));
        LlmPlacement placement = new([new LlmStage(m.Backend, 0, 1), new LlmStage(m.Backend, 1, 3)]);
        float[] b = Run(m, Prompt, (i, h) => staged.Add((i, [.. h.AsReadOnlySpan<float>().ToArray()])), placement);

        AssertClose(a, b, "staged vs single output");
        Assert.Equal([0, 1, 2], single.Select(x => x.Layer));
        Assert.Equal([0, 1, 2], staged.Select(x => x.Layer));
        for (int i = 0; i < 3; i++) AssertClose(single[i].Hidden, staged[i].Hidden, $"layer {i} tap");
    }

    [Fact]
    public void PackedExperts_OnADenseLayer_AreRefused()
    {
        using Model m = new Model(packed: false, fusedQkv: false, seed: 9).Build();

        Assert.Throws<InvalidOperationException>(() => m.Transformer.LoadPackedExperts(0, []));
        Assert.Throws<ArgumentOutOfRangeException>(() => m.Transformer.LoadPackedExperts(9, []));
    }

    [Fact]
    public void AFusedAndASplitQkvTogether_AreRefusedAsAmbiguous()
    {
        TransformerConfig cfg = Config() with { NumLayers = 1 };
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = T(new float[Vocab * Hidden], Vocab, Hidden),
            ["model.norm.weight"] = T(new float[Hidden], Hidden),
            ["model.layers.0.input_layernorm.weight"] = T(new float[Hidden], Hidden),
            ["model.layers.0.post_attention_layernorm.weight"] = T(new float[Hidden], Hidden),
            ["model.layers.0.self_attn.qkv_proj.weight"] = T(new float[(Heads + 2 * KvHeads) * HeadDim * Hidden], (Heads + 2 * KvHeads) * HeadDim, Hidden),
            ["model.layers.0.self_attn.q_proj.weight"] = T(new float[Heads * HeadDim * Hidden], Heads * HeadDim, Hidden),
        };
        using GenericTransformer t = new(cfg);

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => t.LoadWeights(w, "model", "lm_head.weight"));

        Assert.Contains("ambiguous", ex.Message, StringComparison.Ordinal);
        foreach (Tensor x in w.Values) x.Dispose();
    }

    [Fact]
    public void APackedProjectionWithoutItsScale_IsRefusedAtLoad()
    {
        Random rng = new(3);
        MoeConfig moe = Config().Moe! with { ExpertOutputNorm = ExpertOutputNorm.None };
        MoeFeedForward block = new(moe, Hidden, lowVram: false);
        PackedMxfp4Projection up = PackedMoeTests.Pack(rng, ExpertInter, Hidden, out _);
        PackedMxfp4Projection down = PackedMoeTests.Pack(rng, Hidden, ExpertInter, out _);
        PackedMxfp4Projection bare = up with { Recipe = up.Recipe with { Scale = null } };
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            ["L.mlp.gate.weight"] = T(new float[Experts * Hidden], Experts, Hidden),
        };
        block.LoadWeights(w, "L");

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() =>
            block.LoadPackedExperts(Enumerable.Range(0, Experts).Select(_ => new PackedMxfp4Expert(null, bare, down)).ToList()));

        Assert.Contains("scale", ex.Message, StringComparison.Ordinal);
    }
}
