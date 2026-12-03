using System.Globalization;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Ergo;

/// <summary>The tensors an Ergo checkpoint carries for a config, by their native names, and the check of a header inventory against them.</summary>
/// <remarks>Orientation is as stored: attention and dense-FFN weights are <c>[out, in]</c>; the router (<c>gate_kernel</c>) and the shared expert's projections are
/// <c>[in, out]</c>; the BF16 routed stacks are <c>[experts, in, out]</c> and the MXFP4 ones <c>[experts, out, in/2]</c>. The shared projections are square at the
/// released sizes, so only the transformers conversion map (<c>conversion_mapping.py</c>, which transposes them) fixes their orientation.</remarks>
public static class ErgoWeightMap
{
    private const string Bf16 = "BF16";
    private const string F32 = "F32";
    private const string U8 = "U8";
    private const int Mxfp4BlockWidth = 32;

    private readonly record struct Expected(string DType, long[] Shape, bool IsScaleCompanion);

    /// <summary>The native key of every tensor the config's layout carries.</summary>
    public static IReadOnlyList<string> ExpectedKeys(ErgoHfConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        return [.. Build(config).Keys.Order(StringComparer.Ordinal)];
    }

    /// <summary>Checks <paramref name="tensors"/> (a header inventory) against the tensors <paramref name="config"/> implies.</summary>
    public static ErgoWeightCoverage Check(ErgoHfConfig config, IEnumerable<CheckpointTensorInfo> tensors)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);
        Dictionary<string, Expected> expected = Build(config);
        HashSet<string> seen = new(StringComparer.Ordinal);
        List<string> unmapped = [], shapes = [], dtypes = [];
        int mapped = 0, scales = 0;
        foreach (CheckpointTensorInfo tensor in tensors)
        {
            if (!expected.TryGetValue(tensor.Name, out Expected want) || !seen.Add(tensor.Name))
            {
                unmapped.Add(tensor.Name);
                continue;
            }
            if (want.IsScaleCompanion) scales++;
            else mapped++;
            if (!tensor.Shape.AsSpan().SequenceEqual(want.Shape))
                shapes.Add(string.Create(CultureInfo.InvariantCulture, $"{tensor.Name} is [{string.Join(", ", tensor.Shape)}], expected [{string.Join(", ", want.Shape)}]"));
            if (!string.Equals(tensor.DType, want.DType, StringComparison.Ordinal))
                dtypes.Add($"{tensor.Name} is {tensor.DType}, expected {want.DType}");
            else if (DTypeBytes(want.DType) is long width && tensor.Bytes != want.Shape.Aggregate(width, static (a, d) => a * d))
                shapes.Add(string.Create(CultureInfo.InvariantCulture, $"{tensor.Name} holds {tensor.Bytes} bytes, expected {want.Shape.Aggregate(width, static (a, d) => a * d)} for [{string.Join(", ", want.Shape)}] {want.DType}"));
        }
        List<string> missing = [.. expected.Keys.Where(k => !seen.Contains(k)).Order(StringComparer.Ordinal)];
        unmapped.Sort(StringComparer.Ordinal);
        CheckpointKeyCoverage keys = new("Ergo", mapped, scales, 0, unmapped, missing);
        return new ErgoWeightCoverage(keys, shapes, dtypes);
    }

    private static long? DTypeBytes(string dtype) => dtype switch { "F32" => 4, "BF16" => 2, "U8" => 1, _ => null };

    private static Dictionary<string, Expected> Build(ErgoHfConfig c)
    {
        Dictionary<string, Expected> map = new(StringComparer.Ordinal)
        {
            ["tok_embeddings.weight"] = new(F32, [c.VocabSize, c.HiddenSize], false),
            ["norm.weight"] = new(F32, [c.HiddenSize], false),
            ["output.weight"] = new(Bf16, [c.VocabSize, c.HiddenSize], false),
        };
        long h = c.HiddenSize, experts = c.NumExperts, moe = c.MoeIntermediateSize, shared = c.SharedIntermediateSize;
        for (int layer = 0; layer < c.NumHiddenLayers; layer++)
        {
            string p = $"layers.{layer}.";
            map[p + "attention.wqkv.weight"] = new(Bf16, [c.QkvRows, h], false);
            map[p + "attention.wo.weight"] = new(Bf16, [h, c.QDim], false);
            map[p + "attention.q_norm.weight"] = new(F32, [c.HeadDim], false);
            map[p + "attention.k_norm.weight"] = new(F32, [c.HeadDim], false);
            foreach (string norm in (string[])["attention_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffn_norm.weight",
                "post_attention_residual.scale", "post_ffn_residual.scale"])
            {
                map[p + norm] = new(F32, [h], false);
            }
            if (!c.IsMoeLayer(layer))
            {
                map[p + "feed_forward.up.weight"] = new(Bf16, [c.FirstDenseIntermediateSize, h], false);
                map[p + "feed_forward.down.weight"] = new(Bf16, [h, c.FirstDenseIntermediateSize], false);
                continue;
            }
            string f = p + "feed_forward.";
            map[f + "gate_kernel"] = new(Bf16, [h, experts], false);
            map[f + "router_bias"] = new(F32, [experts], false);
            map[f + "expert_output_norm.scale"] = new(F32, [experts, h], false);
            map[f + "shared_up_proj"] = new(Bf16, [h, shared], false);
            map[f + "shared_down_proj"] = new(Bf16, [shared, h], false);
            map[f + "shared_expert_output_norm.scale"] = new(F32, [h], false);
            if (c.Quantization == ErgoQuantization.Mxfp4)
            {
                map[f + "up_proj"] = new(U8, [experts, moe, h / 2], false);
                map[f + "up_proj_scale"] = new(U8, [experts, moe, h / Mxfp4BlockWidth], true);
                map[f + "down_proj"] = new(U8, [experts, h, moe / 2], false);
                map[f + "down_proj_scale"] = new(U8, [experts, h, moe / Mxfp4BlockWidth], true);
            }
            else
            {
                map[f + "up_proj"] = new(Bf16, [experts, h, moe], false);
                map[f + "down_proj"] = new(Bf16, [experts, moe, h], false);
            }
        }
        return map;
    }
}
