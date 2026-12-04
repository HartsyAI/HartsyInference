using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>The BailingMoeV2 mapper's expert stacks: each stacked <c>gate_up_proj</c> and <c>down_proj</c> split into its experts, and each split view
/// carrying its own rows of the stack's int8 tensorwise scale. Checked against the stack's values read directly, not through the split.</summary>
[Trait("Category", "Quant")]
public sealed class BailingMoeV2ExpertTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private const int Experts = 3, Inter = 4, Hidden = 8, Layers = 1;

    /// <summary>A tiny layer-0 MoE config: three experts, width 8, expert width 4, no dense layers.</summary>
    private static TransformerConfig Tiny() => new()
    {
        HiddenSize = Hidden, NumLayers = Layers, NumHeads = 2, NumKvHeads = 1, HeadDim = 4, IntermediateSize = Hidden, VocabSize = 5,
        TieWordEmbeddings = false,
        Moe = new MoeConfig
        {
            NumExperts = Experts, NumExpertsPerTok = 2, MoeIntermediateSize = Inter, Scoring = MoeScoring.Sigmoid,
            ExpertGroupCount = 1, ExpertGroupUsedCount = 1,
            RouterNames = ["gate", "image_gate"],
        },
    };

    /// <summary>The int8 value of expert <paramref name="e"/>, row <paramref name="r"/>, column <paramref name="c"/> of a stack with <paramref name="rows"/> rows per expert.</summary>
    private static sbyte Q(int e, int r, int c, int rows, int cols) => (sbyte)(((e * 37 + r * 11 + c * 5) % 100) - 50);

    /// <summary>The row scale of expert <paramref name="e"/>, row <paramref name="r"/> of a stack with <paramref name="rows"/> rows per expert: distinct per row.</summary>
    private static float Scale(int e, int r, int rows) => 0.25f + e * 0.5f + r * 0.03125f + rows * 0.001f;

    private static Tensor I8(int dim0, int dim1, int dim2, Func<int, int, int, sbyte> value)
    {
        Tensor t = new(new TensorShape(dim0, dim1, dim2), DType.I8);
        Span<sbyte> s = t.AsSpan<sbyte>();
        for (int e = 0; e < dim0; e++)
            for (int r = 0; r < dim1; r++)
                for (int c = 0; c < dim2; c++) s[(e * dim1 + r) * dim2 + c] = value(e, r, c);
        return t;
    }

    private static Tensor F32(long[] shape, Func<long, float> value)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (long i = 0; i < s.Length; i++) s[(int)i] = value(i);
        return t;
    }

    private static Tensor Descriptor(string json)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(json);
        Tensor t = new(new TensorShape(bytes.Length), DType.U8);
        bytes.CopyTo(t.AsSpan<byte>());
        return t;
    }

    /// <summary>The checkpoint of a one-layer MoE block under Comfy names: the int8 stacks with their scales and descriptors, and the routers and norms.</summary>
    private static Dictionary<string, Tensor> Checkpoint()
    {
        const string p = "thinker.layers.0";
        Dictionary<string, Tensor> s = new(StringComparer.Ordinal)
        {
            [$"{p}.input_layernorm.weight"] = F32([Hidden], _ => 1f),
            [$"{p}.post_attention_layernorm.weight"] = F32([Hidden], _ => 1f),
            [$"{p}.attention.q_norm.weight"] = F32([Hidden / 2], _ => 1f),
            [$"{p}.attention.k_norm.weight"] = F32([Hidden / 2], _ => 1f),
            [$"{p}.mlp.gate.proj.weight"] = F32([Experts, Hidden], i => 0.1f * i),
            [$"{p}.mlp.gate.expert_bias"] = F32([Experts], i => -0.2f * i),
            [$"{p}.mlp.image_gate.proj.weight"] = F32([Experts, Hidden], i => -0.1f * i),
            [$"{p}.mlp.image_gate.expert_bias"] = F32([Experts], i => 0.2f * i),
        };
        // gate_up_proj: [E, 2·inter, hidden]; down_proj: [E, hidden, inter]. Each stack has per-row scales and an int8 tensorwise descriptor.
        s[$"{p}.mlp.experts.gate_up_proj.weight"] = I8(Experts, 2 * Inter, Hidden, (e, r, c) => Q(e, r, c, 2 * Inter, Hidden));
        s[$"{p}.mlp.experts.gate_up_proj.weight_scale"] = F32([Experts, 2 * Inter, 1], i => Scale((int)(i / (2 * Inter)), (int)(i % (2 * Inter)), 2 * Inter));
        s[$"{p}.mlp.experts.gate_up_proj.comfy_quant"] = Descriptor("{\"format\":\"int8_tensorwise\"}");
        s[$"{p}.mlp.experts.down_proj.weight"] = I8(Experts, Hidden, Inter, (e, r, c) => Q(e, r, c, Hidden, Inter));
        s[$"{p}.mlp.experts.down_proj.weight_scale"] = F32([Experts, Hidden, 1], i => Scale((int)(i / Hidden), (int)(i % Hidden), Hidden));
        s[$"{p}.mlp.experts.down_proj.comfy_quant"] = Descriptor("{\"format\":\"int8_tensorwise\"}");
        return s;
    }

    private static Dictionary<string, Tensor> MapCheckpoint(Dictionary<string, Tensor> source, List<Tensor> allocated) =>
        BailingMoeV2CheckpointMapper.Map(source, Tiny(), allocated);

    [Fact]
    public void GateAndUpViewsCarryTheirOwnRowsOfTheStackValuesAndScales()
    {
        Dictionary<string, Tensor> source = Checkpoint();
        Dictionary<string, Tensor> mapped = MapCheckpoint(source, []);

        for (int e = 0; e < Experts; e++)
        {
            Tensor gate = mapped[$"model.layers.0.mlp.experts.{e}.gate_proj.weight"];
            Tensor up = mapped[$"model.layers.0.mlp.experts.{e}.up_proj.weight"];
            Assert.Equal(new TensorShape(Inter, Hidden), gate.Shape);
            Assert.Equal(new TensorShape(Inter, Hidden), up.Shape);
            Assert.Equal("int8_tensorwise", gate.QuantInfo!.Format);
            Assert.Equal("int8_tensorwise", up.QuantInfo!.Format);

            // Gate takes stack rows [0, inter) of expert e, up takes [inter, 2·inter). Each view's scales are the stack's scales for those rows.
            Span<sbyte> gv = gate.AsSpan<sbyte>(), uv = up.AsSpan<sbyte>();
            ReadOnlySpan<float> gs = gate.QuantInfo.RowScale!.AsSpan<float>(), us = up.QuantInfo.RowScale!.AsSpan<float>();
            Assert.Equal(Inter, gs.Length);
            Assert.Equal(Inter, us.Length);
            for (int r = 0; r < Inter; r++)
            {
                Assert.Equal(Scale(e, r, 2 * Inter), gs[r], precision: 6);
                Assert.Equal(Scale(e, Inter + r, 2 * Inter), us[r], precision: 6);
                for (int c = 0; c < Hidden; c++)
                {
                    Assert.Equal(Q(e, r, c, 2 * Inter, Hidden), gv[r * Hidden + c]);
                    Assert.Equal(Q(e, Inter + r, c, 2 * Inter, Hidden), uv[r * Hidden + c]);
                }
            }
        }
    }

    [Fact]
    public void DownViewsCarryTheirOwnRowScales()
    {
        Dictionary<string, Tensor> mapped = MapCheckpoint(Checkpoint(), []);

        for (int e = 0; e < Experts; e++)
        {
            Tensor down = mapped[$"model.layers.0.mlp.experts.{e}.down_proj.weight"];
            Assert.Equal(new TensorShape(Hidden, Inter), down.Shape);
            ReadOnlySpan<float> ds = down.QuantInfo!.RowScale!.AsSpan<float>();
            ReadOnlySpan<sbyte> dv = down.AsSpan<sbyte>();
            Assert.Equal(Hidden, ds.Length);
            for (int r = 0; r < Hidden; r++)
            {
                Assert.Equal(Scale(e, r, Hidden), ds[r], precision: 6);
                for (int c = 0; c < Inter; c++) Assert.Equal(Q(e, r, c, Hidden, Inter), dv[r * Inter + c]);
            }
        }
    }

    [Fact]
    public void FirstAndLastExpertAreSplitAtTheirStackOffsets()
    {
        Dictionary<string, Tensor> mapped = MapCheckpoint(Checkpoint(), []);

        // Expert 0 starts at stack row 0 and the last expert at row (E-1)·2·inter, so a wrong row offset shows at both ends.
        Tensor first = mapped["model.layers.0.mlp.experts.0.gate_proj.weight"];
        Tensor last = mapped[$"model.layers.0.mlp.experts.{Experts - 1}.up_proj.weight"];
        Assert.Equal(Scale(0, 0, 2 * Inter), first.QuantInfo!.RowScale!.AsSpan<float>()[0], precision: 6);
        Assert.Equal(Scale(Experts - 1, Inter, 2 * Inter), last.QuantInfo!.RowScale!.AsSpan<float>()[0], precision: 6);
        Assert.Equal(Q(Experts - 1, 2 * Inter - 1, Hidden - 1, 2 * Inter, Hidden), last.AsSpan<sbyte>()[Inter * Hidden - 1]);
    }

    [Fact]
    public void ViewsStayValidAfterTheSourceIsReleased()
    {
        Dictionary<string, Tensor> source = Checkpoint();
        Dictionary<string, Tensor> mapped = MapCheckpoint(source, []);
        Tensor view = mapped["model.layers.0.mlp.experts.1.down_proj.weight"];
        Tensor scale = view.QuantInfo!.RowScale!;

        // The views root the flattened stack and its scales, so dropping the checkpoint's own handles must not free what they read.
        source = null!;
        for (int i = 0; i < 3; i++) { GC.Collect(); GC.WaitForPendingFinalizers(); }

        Assert.Equal(Q(1, 0, 0, Hidden, Inter), view.AsSpan<sbyte>()[0]);
        Assert.Equal(Scale(1, Hidden - 1, Hidden), scale.AsSpan<float>()[Hidden - 1], precision: 6);
    }

    [Fact]
    public void MappedExpertNamesCoverEveryExpertOfEveryStack()
    {
        Dictionary<string, Tensor> mapped = MapCheckpoint(Checkpoint(), []);

        for (int e = 0; e < Experts; e++)
        {
            Assert.True(mapped.ContainsKey($"model.layers.0.mlp.experts.{e}.gate_proj.weight"));
            Assert.True(mapped.ContainsKey($"model.layers.0.mlp.experts.{e}.up_proj.weight"));
            Assert.True(mapped.ContainsKey($"model.layers.0.mlp.experts.{e}.down_proj.weight"));
        }
        Assert.Equal(3 * Experts, mapped.Keys.Count(k => k.Contains(".mlp.experts.", StringComparison.Ordinal)));
    }

    [Fact]
    public void MissingNormWeightIsAnError()
    {
        Dictionary<string, Tensor> source = Checkpoint();
        source.Remove("thinker.layers.0.attention.k_norm.weight");
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => MapCheckpoint(source, []));
        Assert.Contains("k_norm", ex.Message);
    }

    [Fact]
    public void AudioRoutersAreUnusedAndUnknownTextKeysAreRefused()
    {
        Assert.Equal(BailingMoeV2CheckpointMapper.KeyKind.Unused,
            BailingMoeV2CheckpointMapper.Classify("thinker.layers.1.mlp.audio_gate.proj.weight"));
        Assert.Equal(BailingMoeV2CheckpointMapper.KeyKind.NonText, BailingMoeV2CheckpointMapper.Classify("connector.layers.0.mlp.down_proj.weight"));

        Dictionary<string, Tensor> source = Checkpoint();
        source["thinker.layers.0.mystery.weight"] = F32([1], _ => 0f);
        Assert.Throws<InvalidDataException>(() => MapCheckpoint(source, []));
    }
    [Fact]
    public void GateAndImageGateKeepDistinctRoutersSoRowsCanRouteDifferently()
    {
        // The mapper keeps each router's own matrix and bias; the per-row choice (PR 2 passes it) only matters if they differ.
        Dictionary<string, Tensor> mapped = MapCheckpoint(Checkpoint(), []);
        float[] gate = mapped["model.layers.0.mlp.gate.weight"].AsReadOnlySpan<float>().ToArray();
        float[] image = mapped["model.layers.0.mlp.image_gate.weight"].AsReadOnlySpan<float>().ToArray();
        float[] gateBias = mapped["model.layers.0.mlp.gate.e_score_correction_bias"].AsReadOnlySpan<float>().ToArray();
        float[] imageBias = mapped["model.layers.0.mlp.image_gate.e_score_correction_bias"].AsReadOnlySpan<float>().ToArray();
        Assert.True(gate.Zip(image).Any(p => p.First != p.Second), "the image router's matrix equals the gate's");
        Assert.True(gateBias.Zip(imageBias).Any(p => p.First != p.Second), "the image router's bias equals the gate's");
    }

    [Theory]
    [InlineData("thinker.layers.0.mlp.gate_proj.weight_scale", "fp8 weight scale")]
    [InlineData("thinker.layers.0.mlp.gate_proj.input_scale", "input scale")]
    [InlineData("thinker.layers.0.mlp.gate_proj.weight_correction", "weight correction without a W4A8 layer")]
    public void UnconsumedQuantCompanionsAreRefusedByName(string companion, string why)
    {
        // Each companion here sits on a plain F32 layer, so nothing folds it (DequantW4A8 needs a W4A8 descriptor; the int8 pass needs an I8 weight).
        Dictionary<string, Tensor> source = Checkpoint();
        source[companion] = F32([1], _ => 1f);
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => MapCheckpoint(source, []));
        string engineName = "model." + companion["thinker.".Length..];   // the name the mapper reports it under
        Assert.Contains(engineName, ex.Message);
        output.WriteLine($"refused {why}: {companion}");
    }
}
