using HartsyInference.Audio.Models.LanguageModels.Qwen3;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A native-spelling adapter for the tiny YuE2 stacks, with matrices big enough to move a song.</summary>
internal static class Yue2TinyLora
{
    internal const int Rank = 2;

    /// <summary>The seven projections of one layer with their output rows and input columns.</summary>
    internal static (string Module, int Out, int In)[] Modules(Qwen3Config c) =>
    [
        ("self_attn.q_proj", (int)c.QDim, c.HiddenSize), ("self_attn.k_proj", (int)c.KvDim, c.HiddenSize),
        ("self_attn.v_proj", (int)c.KvDim, c.HiddenSize), ("self_attn.o_proj", c.HiddenSize, (int)c.QDim),
        ("mlp.gate_proj", c.IntermediateSize, c.HiddenSize), ("mlp.up_proj", c.IntermediateSize, c.HiddenSize),
        ("mlp.down_proj", c.HiddenSize, c.IntermediateSize),
    ];

    /// <summary>The down matrix of <paramref name="module"/> in layer <paramref name="layer"/>, <c>[rank, in]</c> row-major.</summary>
    internal static float[] Down(string module, int inCols, int layer) => Values(Rank * inCols, module.Length + layer * 5 + 1);

    /// <summary>The up matrix, <c>[out, rank]</c> row-major.</summary>
    internal static float[] Up(string module, int outRows, int layer) => Values(outRows * Rank, module.Length * 3 + layer * 7 + 2);

    /// <summary>Writes the adapter for <paramref name="layer"/> of the language stack (<c>layers.N.self_attn…</c>) and/or the acoustic stack (<c>layers.N.nar_self_attn…</c>) and returns its path.</summary>
    internal static string Write(string folder, string name, bool language, bool acoustic, int layer = 0) =>
        Write(folder, name, language, acoustic, layer, layer + 1);

    /// <summary>The same adapter over the layers <paramref name="firstLayer"/> up to (not including) <paramref name="endLayer"/>.</summary>
    internal static string Write(string folder, string name, bool language, bool acoustic, int firstLayer, int endLayer)
    {
        Qwen3Config c = TinyYue2.Body;
        Dictionary<string, Tensor> tensors = [];
        foreach (bool nar in new[] { false, true })
        {
            if (nar ? !acoustic : !language)
            {
                continue;
            }
            for (int layer = firstLayer; layer < endLayer; layer++)
            {
                foreach ((string module, int outRows, int inCols) in Modules(c))
                {
                    string root = $"layers.{layer}.{module.Replace("self_attn", nar ? "nar_self_attn" : "self_attn").Replace("mlp.", nar ? "nar_mlp." : "mlp.")}";
                    tensors[root + ".lora_A"] = From(Down(module, inCols, layer), Rank, inCols);
                    tensors[root + ".lora_B"] = From(Up(module, outRows, layer), outRows, Rank);
                }
            }
        }
        string path = Path.Combine(folder, name + ".safetensors");
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor tensor in tensors.Values)
        {
            tensor.Dispose();
        }
        return path;
    }

        /// <summary>An int8_tensorwise <c>[16, 16]</c> weight with per-row scales and no rotation, quantized here from a dense one the way a published build was.</summary>
    internal static Tensor Int8Weight()
    {
        using Tensor dense = From(Enumerable.Range(0, 256).Select(i => 0.4f * MathF.Cos(i * 0.37f)).ToArray(), 16, 16);
        return Int8From(dense);
    }

    /// <summary>An int8_tensorwise copy of <paramref name="dense"/> (per-row scales, no rotation); the caller keeps <paramref name="dense"/>.</summary>
    internal static Tensor Int8From(Tensor dense)
    {
        (Tensor weight, Tensor rowScale) = Int8ConvRotCodec.QuantizeFromF32(dense, 0);
        weight.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = rowScale, ConvRotGroupSize = 0 };
        return weight;
    }

    /// <summary>Casts every F32 tensor left in <paramref name="weights"/> to BF16 in place: the norms, the vae-to-LM projection and the positions, the way the published int8 file ships them.</summary>
    internal static void RestToBf16(Dictionary<string, Tensor> weights)
    {
        foreach (string key in weights.Keys.ToArray())
        {
            Tensor tensor = weights[key];
            if (tensor.DType != DType.F32) continue;
            weights[key] = tensor.CastTo(DType.BF16);
            tensor.Dispose();
        }
    }

    /// <summary>Turns every attention and feed-forward projection of <paramref name="weights"/> into an int8_tensorwise one in place, the way the published int8 file ships them, and returns the new tensors so the caller can dispose them.</summary>
    internal static List<Tensor> Int8Projections(Dictionary<string, Tensor> weights)
    {
        List<Tensor> packed = [];
        foreach (string key in weights.Keys.ToArray())
        {
            if (!System.Text.RegularExpressions.Regex.IsMatch(key, @"\.(q|k|v|o|gate|up|down)_proj\.weight$"))
            {
                continue;
            }
            Tensor dense = weights[key];
            Tensor int8 = Int8From(dense);
            dense.Dispose();
            weights[key] = int8;
            packed.Add(int8);
        }
        return packed;
    }

    private static float[] Values(int count, int seed)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = 0.6f * MathF.Sin(seed * 0.7f + i * 1.3f);
        }
        return values;
    }

    internal static Tensor From(float[] values, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        values.AsSpan().CopyTo(tensor.AsSpan<float>());
        return tensor;
    }
}
