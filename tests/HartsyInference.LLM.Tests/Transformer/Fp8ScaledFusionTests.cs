using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Transformer;

/// <summary>A per-tensor fp8 weight (<see cref="Tensor.Fp8ScaleFactor"/>) must not be byte-concatenated into a fused QKV or gate/up projection: the fused
/// tensor has factor 1, so each part ran at 1/scale. Nemotron Decision's attention projections hold three different scales, and its fused QKV came out
/// about 5e5 times too large. Equal scales were lost the same way; unscaled weights must keep fusing exactly as before.</summary>
public sealed unsafe class Fp8ScaledFusionTests
{
    private const int Hidden = 16;
    private const int Heads = 4;
    private const int KvHeads = 2;
    private const int HeadDim = 4;
    private const int Inter = 32;
    private const int Layers = 2;
    private const int Tokens = 6;

    private static uint _rng = 0xC0FFEE11u;

    private static float Rand()
    {
        _rng ^= _rng << 13;
        _rng ^= _rng >> 17;
        _rng ^= _rng << 5;
        return ((_rng & 0xFFFF) / 65535f - 0.5f) * 2f;
    }

    private static Tensor Filled(int rows, int cols, float amplitude)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        float* p = (float*)t.DataPointer;
        for (long i = 0; i < t.ElementCount; i++) p[i] = Rand() * amplitude;
        return t;
    }

    private static Tensor Ones(int n)
    {
        Tensor t = new(new TensorShape(n), DType.F32);
        new Span<float>((float*)t.DataPointer, n).Fill(1f);
        return t;
    }

    private static TransformerConfig Config() => new()
    {
        HiddenSize = Hidden, NumLayers = Layers, NumHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim,
        IntermediateSize = Inter, VocabSize = 24, MaxPositionEmbeddings = 256, QkNorm = false, Bidirectional = true,
    };

    /// <summary>An fp8 e4m3 tensor whose real values are <c>byte * scale</c>, the layout of a ModelOpt or ComfyUI fp8_scaled projection.</summary>
    private static Tensor Fp8(int rows, int cols, float scale)
    {
        using Tensor wide = Filled(rows, cols, 1f);
        Tensor fp8 = wide.CastTo(DType.F8E4M3);
        fp8.Fp8ScaleFactor = scale;
        return fp8;
    }

    /// <summary>Projection scales: <paramref name="shared"/> for every projection, or null for one different scale each, as the Nemotron checkpoint stores them (0.0005 .. 0.0015).</summary>
    private static float Scale(float? shared, float own) => shared ?? own;

    private static Dictionary<string, Tensor> Weights(TransformerConfig c, bool fp8, float? sharedScale)
    {
        _rng = 0xC0FFEE11u;
        Dictionary<string, Tensor> w = new()
        {
            ["model.embed_tokens.weight"] = Filled(c.VocabSize, c.HiddenSize, 0.5f),
            ["model.norm.weight"] = Ones(c.HiddenSize),
        };
        for (int i = 0; i < c.NumLayers; i++)
        {
            string p = $"model.layers.{i}";
            w[$"{p}.input_layernorm.weight"] = Ones(c.HiddenSize);
            w[$"{p}.post_attention_layernorm.weight"] = Ones(c.HiddenSize);
            (string Name, int Rows, int Cols, float Scale)[] projections =
            [
                ("self_attn.q_proj", c.QDim, c.HiddenSize, Scale(sharedScale, 0.0014f)), ("self_attn.k_proj", c.KvDim, c.HiddenSize, Scale(sharedScale, 0.0005f)),
                ("self_attn.v_proj", c.KvDim, c.HiddenSize, Scale(sharedScale, 0.0009f)), ("self_attn.o_proj", c.HiddenSize, c.QDim, Scale(sharedScale, 0.0012f)),
                ("mlp.gate_proj", c.IntermediateSize, c.HiddenSize, Scale(sharedScale, 0.0007f)), ("mlp.up_proj", c.IntermediateSize, c.HiddenSize, Scale(sharedScale, 0.0011f)),
                ("mlp.down_proj", c.HiddenSize, c.IntermediateSize, Scale(sharedScale, 0.0013f)),
            ];
            foreach ((string name, int rows, int cols, float scale) in projections)
            {
                Tensor stored = Fp8(rows, cols, scale);
                // The reference holds the same values as F32 (CastTo folds the scale in), so only the fused-versus-separate path can differ.
                w[$"{p}.{name}.weight"] = fp8 ? stored : stored.CastTo(DType.F32);
                if (!fp8) stored.Dispose();
            }
        }
        return w;
    }

    private static float[] Run(bool fp8, float? sharedScale)
    {
        TransformerConfig c = Config();
        CpuBackend backend = new();
        using GenericTransformer model = new(c);
        model.LoadWeightsHeadless(Weights(c, fp8, sharedScale), "model");
        using Tensor rows = Filled(Tokens, Hidden, 1f);
        using Tensor embeds = rows.Reshape(new TensorShape(1, Tokens, Hidden));
        using KvCache cache = new(c.NumLayers, 1, c.NumKvHeads, c.HeadDim);
        using Tensor result = model.ForwardEmbeds(backend, embeds, Tokens, 0, cache, applyFinalNorm: true);
        return result.AsReadOnlySpan<float>().ToArray();
    }

    private static void AssertMatchesF32(float? sharedScale)
    {
        float[] reference = Run(fp8: false, sharedScale);
        float[] actual = Run(fp8: true, sharedScale);
        Assert.Equal(reference.Length, actual.Length);
        float worst = 0;
        for (int i = 0; i < reference.Length; i++) worst = Math.Max(worst, Math.Abs(reference[i] - actual[i]));
        Assert.True(worst < 1e-4f, $"largest difference {worst}");
    }

    [Fact]
    public void ProjectionsWithDifferentFp8Scales_AreNotFusable()
    {
        using Tensor q = Fp8(8, 4, 0.0014f);
        using Tensor k = Fp8(4, 4, 0.0005f);
        Assert.False(ProjectionOps.Fusable(q, k));
    }

    [Fact]
    public void ProjectionsWithEqualFp8Scales_AreNotFusable()
    {
        // The concatenation carries no scale, so even a shared one would be lost.
        using Tensor q = Fp8(8, 4, 0.0009f);
        using Tensor k = Fp8(4, 4, 0.0009f);
        Assert.False(ProjectionOps.Fusable(q, k));
    }

    [Fact]
    public void ProjectionWithAStaticInputScale_IsNotFusable()
    {
        using Tensor q = Fp8(8, 4, 1f);
        using Tensor k = Fp8(4, 4, 1f);
        k.Fp8InputScaleFactor = 0.02f;
        Assert.False(ProjectionOps.Fusable(q, k));
    }

    [Fact]
    public void UnscaledProjections_StayFusable()
    {
        using Tensor a = Filled(8, 4, 1f);
        using Tensor b = Filled(4, 4, 1f);
        using Tensor fa = Fp8(8, 4, 1f);
        using Tensor fb = Fp8(4, 4, 1f);
        Assert.True(ProjectionOps.Fusable(a, b));
        Assert.True(ProjectionOps.Fusable(fa, fb));
    }

    [Fact]
    public void Fp8TransformerWithDifferentScales_MatchesTheSameWeightsHeldAsF32() => AssertMatchesF32(sharedScale: null);

    [Fact]
    public void Fp8TransformerWithEqualScales_MatchesTheSameWeightsHeldAsF32() => AssertMatchesF32(sharedScale: 0.0009f);

    [Fact]
    public void UnscaledFp8Transformer_MatchesTheSameWeightsHeldAsF32() => AssertMatchesF32(sharedScale: 1f);
}
