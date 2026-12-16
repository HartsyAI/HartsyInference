using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.CheckpointConverters;

/// <summary>PixVid's checkpoint key names (Roblox/PixVid, a Wan DiT on pixels) and their map to the engine's: the diffusers names the
/// Wan transformer loads, and <c>pixel_head.*</c> for the output head. The colour statistics (<c>lift.*</c>) keep their names. A key
/// outside the map is refused, the head's and the statistics' included.</summary>
public static class PixVidKeyNames
{
    private const string BlockPrefix = "block_list.";
    private const string HeadUpPrefix = "head.up_list.";
    private const string HeadConvPrefix = "head.conv_list.";
    private static readonly string[] _signature = ["w_x.weight", "block_list.0.self_attn.wq.weight", "head.bottleneck.weight"];
    private static readonly string[] _unchanged = ["lift.scale", "lift.mean", "lift.std"];

    private static readonly Dictionary<string, string> _topLevel = new()
    {
        ["w_x"] = "patch_embedding",
        ["w_text.w1"] = "condition_embedder.text_embedder.linear_1",
        ["w_text.w2"] = "condition_embedder.text_embedder.linear_2",
        ["w_time.w1"] = "condition_embedder.time_embedder.linear_1",
        ["w_time.w2"] = "condition_embedder.time_embedder.linear_2",
        ["w_modulation.w"] = "condition_embedder.time_proj",
        ["head.bottleneck"] = "pixel_head.bottleneck",
        ["head.out"] = "pixel_head.output",
    };

    private static readonly Dictionary<string, string> _block = new()
    {
        ["self_attn.wq"] = "attn1.to_q",
        ["self_attn.wk"] = "attn1.to_k",
        ["self_attn.wv"] = "attn1.to_v",
        ["self_attn.wo"] = "attn1.to_out.0",
        ["self_attn.norm_q"] = "attn1.norm_q",
        ["self_attn.norm_k"] = "attn1.norm_k",
        ["cross_attn.wq"] = "attn2.to_q",
        ["cross_attn.wk"] = "attn2.to_k",
        ["cross_attn.wv"] = "attn2.to_v",
        ["cross_attn.wo"] = "attn2.to_out.0",
        ["cross_attn.norm_q"] = "attn2.norm_q",
        ["cross_attn.norm_k"] = "attn2.norm_k",
        ["mlp_x.w1"] = "ffn.net.0.proj",
        ["mlp_x.w2"] = "ffn.net.2",
        ["norm_cross_attn_x"] = "norm2",
    };

    /// <summary>Whether <paramref name="keys"/> are a PixVid checkpoint's, under any wrapper prefix the Wan converter strips.</summary>
    public static bool Matches(IEnumerable<string> keys)
    {
        ArgumentNullException.ThrowIfNull(keys);
        int found = 0;
        foreach (string raw in keys)
        {
            if (Array.IndexOf(_signature, WanVideoCheckpointConverter.StripPrefix(raw)) >= 0) found++;
        }
        return found == _signature.Length;
    }

    /// <summary>The engine's name for a PixVid key, or null when the key is none of PixVid's.</summary>
    public static string? MapKey(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        string name = WanVideoCheckpointConverter.StripPrefix(key);
        if (Array.IndexOf(_unchanged, name) >= 0) return name;
        int end = name.LastIndexOf('.');
        if (end < 0) return null;
        (string module, string parameter) = (name[..end], name[(end + 1)..]);
        if (parameter is not ("weight" or "bias")) return null;

        string? mapped;
        if (TryIndexed(module, BlockPrefix, out int block, out string leaf))
        {
            // The modulation table is a bare parameter of the engine's block, and neither it nor the RMS norms have a bias.
            if (leaf == "modulation_x") return parameter == "weight" ? $"blocks.{block}.scale_shift_table" : null;
            if (parameter == "bias" && leaf is "self_attn.norm_q" or "self_attn.norm_k" or "cross_attn.norm_q" or "cross_attn.norm_k") return null;
            mapped = _block.TryGetValue(leaf, out string? layer) ? $"blocks.{block}.{layer}" : null;
        }
        else if (TryIndexed(module, HeadUpPrefix, out int up, out leaf))
        {
            mapped = leaf.Length == 0 ? $"pixel_head.up_blocks.{up}.transpose" : null;
        }
        else if (TryIndexed(module, HeadConvPrefix, out int conv, out leaf))
        {
            mapped = leaf.Length == 0 ? $"pixel_head.up_blocks.{conv}.conv" : null;
        }
        else
        {
            mapped = _topLevel.GetValueOrDefault(module);
        }
        return mapped is null ? null : $"{mapped}.{parameter}";
    }

    /// <summary>The weights under the engine's names; the tensors are the caller's.</summary>
    /// <exception cref="InvalidDataException">A key is none of PixVid's.</exception>
    public static Dictionary<string, Tensor> Convert(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        Dictionary<string, Tensor> converted = new(weights.Count);
        foreach (KeyValuePair<string, Tensor> entry in weights)
        {
            string name = MapKey(entry.Key) ?? throw new InvalidDataException($"The PixVid checkpoint has a key this engine does not know: '{entry.Key}'.");
            converted[name] = entry.Value;
        }
        return converted;
    }

    // "<prefix>N" or "<prefix>N.leaf" -> N and the leaf, empty for the first.
    private static bool TryIndexed(string module, string prefix, out int index, out string leaf)
    {
        (index, leaf) = (0, "");
        if (!module.StartsWith(prefix, StringComparison.Ordinal)) return false;
        string rest = module[prefix.Length..];
        int dot = rest.IndexOf('.');
        if (dot >= 0) (rest, leaf) = (rest[..dot], rest[(dot + 1)..]);
        return int.TryParse(rest, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out index);
    }
}
