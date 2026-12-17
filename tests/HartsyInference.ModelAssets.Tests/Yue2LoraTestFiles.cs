using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>One YuE2 adapter written in both spellings from the same matrices, so a test can show they merge to the same weights.
/// Every projection gets its own matrices, so a cut on the wrong rows or a swapped gate and up changes the result.</summary>
internal sealed class Yue2LoraTestFiles
{
    /// <summary>Two query heads and one key/value head of width four: q is 8 rows, k and v 4 rows each, the MLP 6 wide.</summary>
    internal static readonly Yue2Geometry Tiny = new(NumHiddenLayers: 2, NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 4, IntermediateSize: 6);

    internal const int Hidden = 8;
    internal const int Rank = 2;

    /// <summary>The projections in the order the converter lists them, with their output rows and input columns.</summary>
    internal static readonly (string Module, string Path, int Out, int In)[] Modules =
    [
        ("q", "self_attn.q_proj", 8, Hidden), ("k", "self_attn.k_proj", 4, Hidden), ("v", "self_attn.v_proj", 4, Hidden),
        ("o", "self_attn.o_proj", Hidden, 8), ("gate", "mlp.gate_proj", 6, Hidden), ("up", "mlp.up_proj", 6, Hidden),
        ("down", "mlp.down_proj", Hidden, 6),
    ];

    /// <summary>The down matrices of layer <paramref name="layer"/>, <c>[rank, in]</c> row-major, keyed by module.</summary>
    internal static Dictionary<string, float[]> Down(int layer) => Matrices(layer, 1, (module) => (Rank, module.In));

    /// <summary>The up matrices of layer <paramref name="layer"/>, <c>[out, rank]</c> row-major, keyed by module.</summary>
    internal static Dictionary<string, float[]> Up(int layer) => Matrices(layer, 2, (module) => (module.Out, Rank));

    private static Dictionary<string, float[]> Matrices(int layer, int kind, Func<(string Module, string Path, int Out, int In), (int Rows, int Cols)> shape)
    {
        Dictionary<string, float[]> result = [];
        foreach ((string Module, string Path, int Out, int In) module in Modules)
        {
            (int rows, int cols) = shape(module);
            float[] values = new float[rows * cols];
            int seed = layer * 1000 + kind * 100 + Array.FindIndex(Modules, m => m.Module == module.Module) * 10;
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = ((seed * 31 + i * 17) % 23 - 11) / 20f;
            }
            result[module.Module] = values;
        }
        return result;
    }

    /// <summary>The adapter in the native spelling: <c>layers.N.self_attn.q_proj.lora_A</c> and <c>.lora_B</c>, one pair per projection.</summary>
    /// <param name="attention">The attention infix: <c>self_attn</c> for the language model, <c>nar_self_attn</c> for the acoustic stack.</param>
    /// <param name="alpha">An alpha per projection, or null for none.</param>
    internal static Dictionary<string, Tensor> Native(int layers, bool acoustic, float? alpha)
    {
        Dictionary<string, Tensor> tensors = [];
        for (int layer = 0; layer < layers; layer++)
        {
            Dictionary<string, float[]> down = Down(layer);
            Dictionary<string, float[]> up = Up(layer);
            foreach ((string module, string path, int outRows, int inCols) in Modules)
            {
                string root = $"layers.{layer}.{(acoustic ? "nar_" : "")}{path}";
                tensors[root + ".lora_A"] = From(down[module], Rank, inCols);
                tensors[root + ".lora_B"] = From(up[module], outRows, Rank);
                if (alpha is not null)
                {
                    tensors[root + ".alpha"] = From([alpha.Value]);
                }
            }
        }
        return tensors;
    }

    /// <summary>The same adapter in the ComfyUI spelling, with q, k and v as one block-diagonal <c>qkv_proj</c> pair and gate and up as one <c>gate_up_proj</c> pair.
    /// An alpha is given per projection; the fused pair carries it times the number of projections it joins, so every projection's scale is the same as in the native file.</summary>
    internal static Dictionary<string, Tensor> Comfy(int layers, bool acoustic, float? alpha, string style = "lora_down")
    {
        string root = acoustic ? "diffusion_model.model" : "text_encoders.model";
        (string down, string up) = style == "lora_down" ? ("lora_down", "lora_up") : ("lora_A", "lora_B");
        Dictionary<string, Tensor> tensors = [];
        for (int layer = 0; layer < layers; layer++)
        {
            Dictionary<string, float[]> a = Down(layer);
            Dictionary<string, float[]> b = Up(layer);
            string prefix = $"{root}.layers.{layer}";
            Fuse(tensors, $"{prefix}.self_attn.qkv_proj", down, up, [("q", 8), ("k", 4), ("v", 4)], a, b, alpha);
            Fuse(tensors, $"{prefix}.mlp.gate_up_proj", down, up, [("gate", 6), ("up", 6)], a, b, alpha);
            Fuse(tensors, $"{prefix}.self_attn.o_proj", down, up, [("o", 8)], a, b, alpha);
            Fuse(tensors, $"{prefix}.mlp.down_proj", down, up, [("down", Hidden)], a, b, alpha, inColumns: 6);
        }
        return tensors;
    }

    /// <summary>Stacks the parts' down matrices into one <c>[parts*rank, in]</c> and lays their up matrices on the diagonal of one <c>[sum(out), parts*rank]</c>.</summary>
    private static void Fuse(Dictionary<string, Tensor> tensors, string root, string downSuffix, string upSuffix, (string Module, int Out)[] parts,
        Dictionary<string, float[]> a, Dictionary<string, float[]> b, float? alpha, int inColumns = Hidden)
    {
        int rank = parts.Length * Rank;
        int rows = parts.Sum(p => p.Out);
        float[] down = new float[rank * inColumns];
        float[] up = new float[rows * rank];
        int row = 0;
        for (int part = 0; part < parts.Length; part++)
        {
            Array.Copy(a[parts[part].Module], 0, down, part * Rank * inColumns, Rank * inColumns);
            for (int r = 0; r < parts[part].Out; r++)
            {
                Array.Copy(b[parts[part].Module], r * Rank, up, (row + r) * rank + part * Rank, Rank);
            }
            row += parts[part].Out;
        }
        tensors[$"{root}.{downSuffix}.weight"] = From(down, rank, inColumns);
        tensors[$"{root}.{upSuffix}.weight"] = From(up, rows, rank);
        if (alpha is not null)
        {
            tensors[$"{root}.alpha"] = From([alpha.Value * parts.Length]);
        }
    }

    /// <summary>An F32 tensor of <paramref name="values"/>; a scalar when no shape is given.</summary>
    internal static Tensor From(float[] values, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        values.AsSpan().CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    /// <summary>Writes <paramref name="tensors"/> to <paramref name="path"/> and frees them.</summary>
    internal static string Save(string path, Dictionary<string, Tensor> tensors)
    {
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor tensor in tensors.Values)
        {
            tensor.Dispose();
        }
        return path;
    }
}
