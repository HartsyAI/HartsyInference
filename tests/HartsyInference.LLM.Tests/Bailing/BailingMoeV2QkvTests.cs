using System.Reflection;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>The fused int8 QKV of a BailingMoeV2 layer: <c>self_attn.qkv_proj.weight</c> splits into q, k and v row views, each with its own rows of the
/// fused per-row scale. Every other quantised format keeps the refusal.</summary>
[Trait("Category", "Quant")]
public sealed class BailingMoeV2QkvTests
{
    private const int Hidden = 8, Heads = 2, KvHeads = 1, HeadDim = 4, Inter = 8, Vocab = 5;
    private const int QRows = Heads * HeadDim, KvRows = KvHeads * HeadDim;

    private static TransformerConfig Config() => new()
    {
        HiddenSize = Hidden, NumLayers = 1, NumHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim, IntermediateSize = Inter,
        VocabSize = Vocab, TieWordEmbeddings = true, QkNorm = true, AttentionBias = false,
    };

    private static Tensor F32(long[] shape, Func<long, float> value)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (long i = 0; i < s.Length; i++) s[(int)i] = value(i);
        return t;
    }

    /// <summary>A one-layer checkpoint whose fused QKV is an int8 tensorwise weight with a distinct scale per row.</summary>
    private static Dictionary<string, Tensor> Checkpoint(string format)
    {
        int rows = QRows + 2 * KvRows;
        Tensor qkv = new(new TensorShape(rows, Hidden), DType.I8);
        Span<sbyte> q = qkv.AsSpan<sbyte>();
        for (int i = 0; i < q.Length; i++) q[i] = (sbyte)((i * 7) % 100 - 50);
        qkv.QuantInfo = new QuantWeightInfo
        {
            Format = format,
            RowScale = F32([rows], r => 1f + r * 0.125f),
        };
        const string p = "model.layers.0";
        return new Dictionary<string, Tensor>(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = F32([Vocab, Hidden], _ => 0.01f),
            ["model.norm.weight"] = F32([Hidden], _ => 1f),
            [$"{p}.input_layernorm.weight"] = F32([Hidden], _ => 1f),
            [$"{p}.post_attention_layernorm.weight"] = F32([Hidden], _ => 1f),
            [$"{p}.self_attn.qkv_proj.weight"] = qkv,
            [$"{p}.self_attn.o_proj.weight"] = F32([Hidden, QRows], _ => 0.01f),
            [$"{p}.self_attn.q_norm.weight"] = F32([HeadDim], _ => 1f),
            [$"{p}.self_attn.k_norm.weight"] = F32([HeadDim], _ => 1f),
            [$"{p}.mlp.gate_proj.weight"] = F32([Inter, Hidden], _ => 0.01f),
            [$"{p}.mlp.up_proj.weight"] = F32([Inter, Hidden], _ => 0.01f),
            [$"{p}.mlp.down_proj.weight"] = F32([Hidden, Inter], _ => 0.01f),
        };
    }

    [Fact]
    public void Int8FusedQkvLoadsAndSplitsWithItsRowScales()
    {
        GenericTransformer model = new(Config());
        model.LoadWeights(Checkpoint("int8_tensorwise"), "model");

        // The layer keeps its q, k and v views in private fields; read them to check each view's rows of the fused scale.
        object layer = Layers(model)[0];
        AssertView(Field(layer, "_qW"), 0, QRows);
        AssertView(Field(layer, "_kW"), QRows, KvRows);
        AssertView(Field(layer, "_vW"), QRows + KvRows, KvRows);
    }

    private static void AssertView(Tensor view, int firstRow, int rows)
    {
        Assert.Equal(rows, view.Shape[0]);
        Assert.Equal("int8_tensorwise", view.QuantInfo!.Format);
        ReadOnlySpan<float> scale = view.QuantInfo.RowScale!.AsSpan<float>();
        Assert.Equal(rows, scale.Length);
        for (int r = 0; r < rows; r++) Assert.Equal(1f + (firstRow + r) * 0.125f, scale[r], precision: 6);
    }

    [Theory]
    [InlineData("nvfp4")]
    [InlineData("fp8_scaled")]
    public void OtherQuantisedFusedQkvFormatsAreRefused(string format)
    {
        GenericTransformer model = new(Config());
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => model.LoadWeights(Checkpoint(format), "model"));
        Assert.Contains(format, ex.Message);
    }

    private static object[] Layers(GenericTransformer model) =>
        (object[])(typeof(GenericTransformer).GetField("_layers", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(model)
            ?? throw new InvalidOperationException("GenericTransformer has no _layers field."));

    private static Tensor Field(object layer, string name) =>
        (Tensor)(layer.GetType().GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(layer)
            ?? throw new InvalidOperationException($"Layer has no {name} tensor."));
}
