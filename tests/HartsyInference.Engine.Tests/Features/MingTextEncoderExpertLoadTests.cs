using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>The Ling text encoder's expert stacks, through the same open call <see cref="MingTextEncoder.Load"/> makes. A tiny synthetic file is written,
/// opened with <see cref="MingTextEncoder.OpenOptions"/>, mapped by <see cref="BailingMoeV2CheckpointMapper"/>, and each expert's view is checked
/// against values decoded here from the stored bytes, not through the codec or the split.</summary>
[Trait("Category", "Quant")]
public sealed class MingTextEncoderExpertLoadTests
{
    private const int Experts = 3, Hidden = 32, Inter = 16, GroupSize = 16;

    private static TransformerConfig Tiny() => new()
    {
        HiddenSize = Hidden, NumLayers = 1, NumHeads = 2, NumKvHeads = 1, HeadDim = 4, IntermediateSize = Hidden, VocabSize = 5,
        TieWordEmbeddings = false,
        Moe = new MoeConfig
        {
            NumExperts = Experts, NumExpertsPerTok = 2, MoeIntermediateSize = Inter, Scoring = MoeScoring.Sigmoid,
            ExpertGroupCount = 1, ExpertGroupUsedCount = 1,
            RouterNames = ["gate", "image_gate"],
        },
    };

    /// <summary>An int8 value of expert <paramref name="e"/>, stack row <paramref name="row"/>, column <paramref name="col"/>: distinct per element.</summary>
    private static sbyte Int8Value(int e, int row, int col) => (sbyte)(((e * 37 + row * 11 + col * 5) % 100) - 50);

    /// <summary>The int8 row scale of expert <paramref name="e"/>, stack row <paramref name="row"/>: exact binary fractions, distinct per row.</summary>
    private static float RowScale(int e, int row) => 0.25f + e * 0.5f + row * 0.03125f;

    /// <summary>The 4-bit code of expert <paramref name="e"/>, stack row <paramref name="row"/>, column <paramref name="col"/>.</summary>
    private static int Code(int e, int row, int col) => (e * 7 + row * 3 + col * 5) % 16;

    /// <summary>The codebook, a permutation of the integer levels −8…7, so decoded levels are exact.</summary>
    private static float[] Codebook() => Enumerable.Range(0, 16).Select(i => (float)((i * 5) % 16 - 8)).ToArray();

    /// <summary>The F32 relative scale of expert <paramref name="e"/>, stack row <paramref name="row"/>, group <paramref name="group"/>: 1, 2 or 3.</summary>
    private static float RelScale(int e, int row, int group) => 1 + (e + row + group) % 3;

    /// <summary>The row scale of expert <paramref name="e"/>, stack row <paramref name="row"/> in a W4A8 stack: exact binary fractions.</summary>
    private static float W4RowScale(int e, int row) => 0.5f + e + row * 0.25f;

    private static Tensor F32(TensorShape shape, Func<long, float> value)
    {
        Tensor t = new(shape, DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (long i = 0; i < s.Length; i++) s[(int)i] = value(i);
        return t;
    }

    private static Tensor Descriptor(string json)
    {
        byte[] bytes = System.Text.Encoding.UTF8.GetBytes(json);
        Tensor t = new(new TensorShape(bytes.Length), DType.U8);
        bytes.CopyTo(t.AsSpan<byte>());
        return t;
    }

    /// <summary>The router, norm and Q/K tensors every MoE layer needs, under Comfy names.</summary>
    private static Dictionary<string, Tensor> Base()
    {
        const string p = "thinker.layers.0";
        return new Dictionary<string, Tensor>(StringComparer.Ordinal)
        {
            [$"{p}.input_layernorm.weight"] = F32(new TensorShape(Hidden), _ => 1f),
            [$"{p}.post_attention_layernorm.weight"] = F32(new TensorShape(Hidden), _ => 1f),
            [$"{p}.attention.q_norm.weight"] = F32(new TensorShape(4), _ => 1f),
            [$"{p}.attention.k_norm.weight"] = F32(new TensorShape(4), _ => 1f),
            [$"{p}.mlp.gate.proj.weight"] = F32(new TensorShape(Experts, Hidden), i => 0.1f * i),
            [$"{p}.mlp.gate.expert_bias"] = F32(new TensorShape(Experts), i => -0.2f * i),
            [$"{p}.mlp.image_gate.proj.weight"] = F32(new TensorShape(Experts, Hidden), i => -0.1f * i),
            [$"{p}.mlp.image_gate.expert_bias"] = F32(new TensorShape(Experts), i => 0.2f * i),
        };
    }

    /// <summary>An int8 tensorwise expert checkpoint: rank-3 <c>[E, out, in]</c> stacks with one F32 scale per stack row, stored as
    /// <c>[E, out, 1]</c> (the published files) or, with <paramref name="rank2Scale"/>, as <c>[E, out]</c>.</summary>
    private static Dictionary<string, Tensor> Int8Checkpoint(bool rank2Scale = false)
    {
        const string p = "thinker.layers.0.mlp.experts";
        Dictionary<string, Tensor> s = Base();
        Tensor gateUp = new(new TensorShape(Experts, 2 * Inter, Hidden), DType.I8);
        Span<sbyte> gu = gateUp.AsSpan<sbyte>();
        for (int e = 0; e < Experts; e++)
            for (int r = 0; r < 2 * Inter; r++)
                for (int c = 0; c < Hidden; c++) gu[(e * 2 * Inter + r) * Hidden + c] = Int8Value(e, r, c);
        s[$"{p}.gate_up_proj.weight"] = gateUp;
        s[$"{p}.gate_up_proj.weight_scale"] = F32(rank2Scale ? new TensorShape(Experts, 2 * Inter) : new TensorShape(Experts, 2 * Inter, 1),
            i => RowScale((int)(i / (2 * Inter)), (int)(i % (2 * Inter))));
        s[$"{p}.gate_up_proj.comfy_quant"] = Descriptor("{\"format\":\"int8_tensorwise\"}");

        Tensor down = new(new TensorShape(Experts, Hidden, Inter), DType.I8);
        Span<sbyte> dv = down.AsSpan<sbyte>();
        for (int e = 0; e < Experts; e++)
            for (int r = 0; r < Hidden; r++)
                for (int c = 0; c < Inter; c++) dv[(e * Hidden + r) * Inter + c] = Int8Value(e, r, c);
        s[$"{p}.down_proj.weight"] = down;
        s[$"{p}.down_proj.weight_scale"] = F32(rank2Scale ? new TensorShape(Experts, Hidden) : new TensorShape(Experts, Hidden, 1),
            i => RowScale((int)(i / Hidden), (int)(i % Hidden)));
        s[$"{p}.down_proj.comfy_quant"] = Descriptor("{\"format\":\"int8_tensorwise\"}");
        return s;
    }

    /// <summary>An asym_w4a8_int8 expert checkpoint, laid out as the Comfy-Org file stores it: packed 4-bit codes <c>[E, out, in/2]</c>, a
    /// per-group F32 relative scale <c>[E, out, in/16]</c>, a per-row F32 scale <c>[E, out]</c> and a 16-level F32 codebook.</summary>
    internal static Dictionary<string, Tensor> W4A8Checkpoint()
    {
        const string p = "thinker.layers.0.mlp.experts";
        Dictionary<string, Tensor> s = Base();
        float[] codebook = Codebook();
        (string Stem, int OutDim, int InDim)[] stacks = [("gate_up_proj", 2 * Inter, Hidden), ("down_proj", Hidden, Inter)];
        foreach ((string stem, int outDim, int inDim) in stacks)
        {
            Tensor packed = new(new TensorShape(Experts, outDim, inDim / 2), DType.I8);
            Span<sbyte> pk = packed.AsSpan<sbyte>();
            for (int e = 0; e < Experts; e++)
                for (int r = 0; r < outDim; r++)
                    for (int j = 0; j < inDim / 2; j++)
                    {
                        int low = Code(e, r, 2 * j), high = Code(e, r, 2 * j + 1);
                        pk[(e * outDim + r) * (inDim / 2) + j] = (sbyte)(byte)(low | (high << 4));
                    }
            s[$"{p}.{stem}.weight"] = packed;
            int groups = inDim / GroupSize;
            s[$"{p}.{stem}.weight_s_rel"] = F32(new TensorShape(Experts, outDim, groups), i => RelScale((int)(i / (outDim * groups)), (int)(i / groups % outDim), (int)(i % groups)));
            s[$"{p}.{stem}.weight_s_channel"] = F32(new TensorShape(Experts, outDim), i => W4RowScale((int)(i / outDim), (int)(i % outDim)));
            s[$"{p}.{stem}.weight_codebook"] = F32(new TensorShape(16), i => codebook[i]);
            s[$"{p}.{stem}.comfy_quant"] = Descriptor("{\"format\":\"asym_w4a8_int8\",\"group_size\":16}");
        }
        return s;
    }

    /// <summary>Writes <paramref name="tensors"/> to a temporary safetensors file, runs <paramref name="body"/> on its path, and deletes it.</summary>
    internal static void WithFile(Dictionary<string, Tensor> tensors, Action<string> body)
    {
        string path = Path.Combine(Path.GetTempPath(), $"ming-experts-{Guid.NewGuid():N}.safetensors");
        try
        {
            SafeTensorsWriter.Save(path, tensors);
            body(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Int8ExpertStacksLoadThroughTheLingOpenOptionsWithEachExpertsRowScales(bool rank2Scale)
    {
        WithFile(Int8Checkpoint(rank2Scale), path =>
        {
            using CheckpointSource source = CheckpointSource.Open(path, MingTextEncoder.OpenOptions);
            List<Tensor> allocated = [];
            Dictionary<string, Tensor> mapped = BailingMoeV2CheckpointMapper.Map(source.Weights, Tiny(), allocated);

            for (int e = 0; e < Experts; e++)
            {
                Tensor gate = mapped[$"model.layers.0.mlp.experts.{e}.gate_proj.weight"];
                Tensor up = mapped[$"model.layers.0.mlp.experts.{e}.up_proj.weight"];
                Tensor down = mapped[$"model.layers.0.mlp.experts.{e}.down_proj.weight"];
                Assert.Equal(new TensorShape(Inter, Hidden), gate.Shape);
                Assert.Equal(new TensorShape(Hidden, Inter), down.Shape);

                for (int r = 0; r < Inter; r++)
                {
                    Assert.Equal(RowScale(e, r), gate.QuantInfo!.RowScale!.AsSpan<float>()[r]);
                    Assert.Equal(RowScale(e, Inter + r), up.QuantInfo!.RowScale!.AsSpan<float>()[r]);
                    for (int c = 0; c < Hidden; c++)
                    {
                        Assert.Equal(Int8Value(e, r, c), gate.AsSpan<sbyte>()[r * Hidden + c]);
                        Assert.Equal(Int8Value(e, Inter + r, c), up.AsSpan<sbyte>()[r * Hidden + c]);
                    }
                }
                for (int r = 0; r < Hidden; r++)
                {
                    Assert.Equal(RowScale(e, r), down.QuantInfo!.RowScale!.AsSpan<float>()[r]);
                    for (int c = 0; c < Inter; c++) Assert.Equal(Int8Value(e, r, c), down.AsSpan<sbyte>()[r * Inter + c]);
                }
            }
            foreach (Tensor t in allocated) t.Dispose();
        });
    }

    [Fact]
    public void W4A8ExpertStacksDecodeThroughTheLingOpenOptionsWithEachExpertsRowScales()
    {
        WithFile(W4A8Checkpoint(), path =>
        {
            using CheckpointSource source = CheckpointSource.Open(path, MingTextEncoder.OpenOptions);
            List<Tensor> allocated = [];
            Dictionary<string, Tensor> mapped = BailingMoeV2CheckpointMapper.Map(source.Weights, Tiny(), allocated);
            long expected = Experts * (2 * Inter * Hidden + Hidden * Inter);
            Assert.Equal(expected, allocated.Sum(t => t.DType.ComputeByteCount(t.ElementCount)));
            Assert.Equal(expected, MingEncoderMemory.Read(path).Weights.OwnedBytes);
            Assert.Equal(expected, MingEncoderMemory.Read(source).Weights.OwnedBytes);
            float[] codebook = Codebook();

            // The expected int8 grid, decoded here from the stored codes: level = codebook[code], q = level × relative scale of the group.
            sbyte Expected(int e, int row, int col)
            {
                int group = col / GroupSize;
                float level = codebook[Code(e, row, col)];
                return (sbyte)Math.Clamp(level * RelScale(e, row, group), -127f, 127f);
            }

            for (int e = 0; e < Experts; e++)
            {
                Tensor gate = mapped[$"model.layers.0.mlp.experts.{e}.gate_proj.weight"];
                Tensor up = mapped[$"model.layers.0.mlp.experts.{e}.up_proj.weight"];
                Tensor down = mapped[$"model.layers.0.mlp.experts.{e}.down_proj.weight"];
                Assert.Equal(new TensorShape(Inter, Hidden), gate.Shape);
                Assert.Equal(new TensorShape(Hidden, Inter), down.Shape);
                Assert.Equal("int8_tensorwise", gate.QuantInfo!.Format);

                for (int r = 0; r < Inter; r++)
                {
                    Assert.Equal(W4RowScale(e, r), gate.QuantInfo.RowScale!.AsSpan<float>()[r]);
                    Assert.Equal(W4RowScale(e, Inter + r), up.QuantInfo!.RowScale!.AsSpan<float>()[r]);
                    for (int c = 0; c < Hidden; c++)
                    {
                        Assert.Equal(Expected(e, r, c), gate.AsSpan<sbyte>()[r * Hidden + c]);
                        Assert.Equal(Expected(e, Inter + r, c), up.AsSpan<sbyte>()[r * Hidden + c]);
                    }
                }
                for (int r = 0; r < Hidden; r++)
                {
                    Assert.Equal(W4RowScale(e, r), down.QuantInfo!.RowScale!.AsSpan<float>()[r]);
                    for (int c = 0; c < Inter; c++) Assert.Equal(Expected(e, r, c), down.AsSpan<sbyte>()[r * Inter + c]);
                }
            }
            foreach (Tensor t in allocated) t.Dispose();
        });
    }

    [Fact]
    public void ANonExpertRank3Int8TensorStillRefusesThroughTheLingOpenOptions()
    {
        Dictionary<string, Tensor> s = Base();
        s["thinker.layers.0.attention.query_key_value.weight"] = new Tensor(new TensorShape(2, 4, 8), DType.I8);
        s["thinker.layers.0.attention.query_key_value.weight_scale"] = F32(new TensorShape(8), _ => 1f);
        s["thinker.layers.0.attention.query_key_value.comfy_quant"] = Descriptor("{\"format\":\"int8_tensorwise\"}");
        WithFile(s, path =>
        {
            using CheckpointSource source = CheckpointSource.Open(path, MingTextEncoder.OpenOptions);
            NotSupportedException error = Assert.Throws<NotSupportedException>(() => BailingMoeV2CheckpointMapper.Map(source.Weights, Tiny(), []));
            Assert.Contains("only rank-2 int8_tensorwise Linear weights are supported", error.Message);
        });
    }

    [Theory]
    [InlineData("connector.layers.0.mlp.up_proj.scale_weight")]
    [InlineData("connector.layers.0.mlp.up_proj.input_scale")]
    [InlineData("connector.layers.0.mlp.up_proj.weight_s_rel")]
    [InlineData("proj_in.weight_scale")]
    [InlineData("proj_out.scale_weight")]
    [InlineData("proj_directvlm.1.comfy_quant")]
    public void ACompanionNothingAppliesOnTheConnectorOrAProjectorIsRefusedByName(string companion)
    {
        Dictionary<string, Tensor> s = ConnectorAndProjectors();
        s[companion] = F32(new TensorShape(1), _ => 1f);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MingTextEncoder.ConnectorWeights(s));

        Assert.Contains($"'{companion}'", error.Message);
    }

    [Fact]
    public void AnInt8ConnectorLayerTakesItsScaleAndTensorsThatAreNotLoadedAreIgnored()
    {
        Dictionary<string, Tensor> s = ConnectorAndProjectors();
        s["vision.blocks.0.weight_scale"] = F32(new TensorShape(1), _ => 1f);
        s["linear_proj.0.weight_scale"] = F32(new TensorShape(1), _ => 1f);

        Dictionary<string, Tensor> connector = MingTextEncoder.ConnectorWeights(s);

        Assert.Equal(["connector.layers.0.mlp.down_proj.weight", "connector.layers.0.mlp.up_proj.weight"], connector.Keys.Order(StringComparer.Ordinal));
        Assert.Equal([0.5f, 0.25f], connector["connector.layers.0.mlp.down_proj.weight"].QuantInfo!.RowScale!.AsSpan<float>().ToArray());
    }

    /// <summary>One int8 and one plain connector layer, and plain projectors, under the names the Comfy-Org files use.</summary>
    private static Dictionary<string, Tensor> ConnectorAndProjectors() => new(StringComparer.Ordinal)
    {
        ["connector.layers.0.mlp.down_proj.weight"] = new Tensor(new TensorShape(2, 4), DType.I8),
        ["connector.layers.0.mlp.down_proj.weight_scale"] = F32(new TensorShape(2, 1), i => i == 0 ? 0.5f : 0.25f),
        ["connector.layers.0.mlp.down_proj.comfy_quant"] = Descriptor("{\"format\":\"int8_tensorwise\"}"),
        ["connector.layers.0.mlp.up_proj.weight"] = F32(new TensorShape(2, 4), _ => 1f),
        ["proj_in.weight"] = F32(new TensorShape(2, 4), _ => 1f),
        ["proj_out.weight"] = F32(new TensorShape(2, 4), _ => 1f),
        ["proj_directvlm.1.weight"] = F32(new TensorShape(2, 4), _ => 1f),
        ["query_tokens"] = F32(new TensorShape(2, 4), _ => 1f),
    };

    [Fact]
    public void GenericOpenStillRefusesTheExpertStacksItWouldFold()
    {
        WithFile(Int8Checkpoint(), path =>
        {
            NotSupportedException error = Assert.Throws<NotSupportedException>(() => CheckpointSource.Open(path));
            Assert.Contains("only rank-2 int8_tensorwise", error.Message);
        });
        WithFile(W4A8Checkpoint(), path =>
        {
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => CheckpointSource.Open(path));
            Assert.Contains($"holds {Experts * 2 * Inter} scales for {Experts} rows", error.Message);
        });
    }
}
