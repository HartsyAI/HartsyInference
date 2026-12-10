using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Ming;

/// <summary>Shared Ming test helpers: the fixture folder, its reader functions, the tiny connector config, and the comparisons. The fixtures are
/// the tiny references in <c>Fixtures/Ming</c>; their <c>meta.json</c> records how each was produced (the connector and directvlm are
/// re-implementations, not upstream-executed).</summary>
public static class MingTestData
{
    /// <summary>The fixture file under <c>Fixtures/Ming</c>.</summary>
    public static string Dir(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ming", name);

    /// <summary>One <c>.npy</c> fixture as F32.</summary>
    public static float[] Npy(string name) => NpyReader.ReadFloat32(Dir(name + ".npy")).Data;

    /// <summary>One <c>.npy</c> fixture as int64.</summary>
    public static long[] I64(string name) => NpyReader.ReadInt64(Dir(name + ".npy")).Data;

    /// <summary>The tiny connector (<c>connector_config.json</c>): Qwen2 with 2 layers, hidden 32, 4 query and 2 KV heads, QKV bias, bidirectional.</summary>
    public static TransformerConfig TinyConnector() => new()
    {
        HiddenSize = 32, NumLayers = 2, NumHeads = 4, NumKvHeads = 2, HeadDim = 8, IntermediateSize = 64, VocabSize = 16,
        MaxPositionEmbeddings = 512, RopeTheta = 1_000_000f, RmsNormEps = 1e-6f, AttentionBias = true, TieWordEmbeddings = true,
        Bidirectional = true,
    };

    /// <summary>A host F32 tensor of <paramref name="shape"/>.</summary>
    public static Tensor Make(float[] data, int[] shape)
    {
        Tensor t = new(new TensorShape(shape.Select(static d => (long)d).ToArray()), DType.F32);
        data.AsSpan().CopyTo(t.AsSpan<float>());
        return t;
    }

    /// <summary>Every tensor of a safetensors fixture as F32, by its key.</summary>
    public static Dictionary<string, Tensor> Load(string file)
    {
        using SafeTensorFile st = SafeTensorFile.Open(Dir(file));
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
        foreach (string key in st.Keys)
        {
            float[] data = st.ReadF32(key, out int[] shape);
            tensors[key] = Make(data, shape);
        }
        return tensors;
    }

    /// <summary>The largest absolute difference of two equal-length spans.</summary>
    public static float MaxDifference(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }
}
