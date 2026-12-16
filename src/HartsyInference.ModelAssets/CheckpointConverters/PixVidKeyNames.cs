using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.CheckpointConverters;

/// <summary>PixVid's checkpoint key names (Roblox/PixVid, a Wan DiT on pixels) and their map to the diffusers names the Wan
/// transformer loads. The output head (<c>head.*</c>) and the colour statistics (<c>lift.*</c>) keep their names.</summary>
public static class PixVidKeyNames
{
    private static readonly string[] _signature = ["w_x.weight", "block_list.0.self_attn.wq.weight", "head.bottleneck.weight"];

    private static readonly (string From, string To)[] _topLevel =
    [
        ("w_x.", "patch_embedding."),
        ("w_text.w1.", "condition_embedder.text_embedder.linear_1."),
        ("w_text.w2.", "condition_embedder.text_embedder.linear_2."),
        ("w_time.w1.", "condition_embedder.time_embedder.linear_1."),
        ("w_time.w2.", "condition_embedder.time_embedder.linear_2."),
        ("w_modulation.w.", "condition_embedder.time_proj."),
        ("head.", "head."),
        ("lift.", "lift."),
    ];

    private static readonly (string From, string To)[] _block =
    [
        ("self_attn.wq.", "attn1.to_q."),
        ("self_attn.wk.", "attn1.to_k."),
        ("self_attn.wv.", "attn1.to_v."),
        ("self_attn.wo.", "attn1.to_out.0."),
        ("self_attn.norm_", "attn1.norm_"),
        ("cross_attn.wq.", "attn2.to_q."),
        ("cross_attn.wk.", "attn2.to_k."),
        ("cross_attn.wv.", "attn2.to_v."),
        ("cross_attn.wo.", "attn2.to_out.0."),
        ("cross_attn.norm_", "attn2.norm_"),
        ("mlp_x.w1.", "ffn.net.0.proj."),
        ("mlp_x.w2.", "ffn.net.2."),
        ("norm_cross_attn_x.", "norm2."),
    ];

    private const string BlockPrefix = "block_list.";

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
        if (!name.StartsWith(BlockPrefix, StringComparison.Ordinal)) return Rename(name, _topLevel);
        int dot = name.IndexOf('.', BlockPrefix.Length);
        if (dot < 0 || !int.TryParse(name.AsSpan(BlockPrefix.Length, dot - BlockPrefix.Length), out int index)) return null;
        string leaf = name[(dot + 1)..];
        string? mapped = leaf == "modulation_x.weight" ? "scale_shift_table" : Rename(leaf, _block);
        return mapped is null ? null : $"blocks.{index}.{mapped}";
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

    private static string? Rename(string name, (string From, string To)[] rules)
    {
        foreach ((string from, string to) in rules)
        {
            if (name.StartsWith(from, StringComparison.Ordinal)) return to + name[from.Length..];
        }
        return null;
    }
}
