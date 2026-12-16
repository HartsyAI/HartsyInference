namespace HartsyInference.Vision.VggtOmega;

/// <summary>The tensor names a VGGT-Omega checkpoint holds for each part, so a loader can refuse a file with keys it would silently ignore (a different release, a
/// renamed layer). The list is the released <c>vggt_omega_1b_512.pt</c>'s: 1411 tensors, all float32.</summary>
internal static class VggtOmegaKeys
{
    /// <summary>VGGT-Omega's own DINOv3 code names the learned storage tokens <c>storage_tokens</c> and the LayerScale vectors <c>ls1.gamma</c>, <c>ls2.gamma</c>.</summary>
    public static Dinov3.Dinov3TimmKeys.Names TimmNames { get; } = new("storage_tokens", "ls1.gamma", "ls2.gamma");

    private static readonly string[] BlockParts =
    [
        "norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.qkv.bias_mask", "attn.proj.weight", "attn.proj.bias", "ls1.gamma",
        "norm2.weight", "norm2.bias", "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias", "ls2.gamma",
    ];

    private static readonly string[] QkNormParts = ["attn.q_norm.weight", "attn.q_norm.bias", "attn.k_norm.weight", "attn.k_norm.bias"];

    /// <summary>The names under <c>aggregator.</c> for <paramref name="config"/>, without the prefix.</summary>
    public static HashSet<string> Aggregator(VggtOmegaConfig config)
    {
        HashSet<string> names = new(StringComparer.Ordinal)
        {
            "camera_token", "register_token", "rope_embed.periods",
            "patch_embed.cls_token", "patch_embed.storage_tokens", "patch_embed.mask_token", "patch_embed.rope_embed.periods",
            "patch_embed.patch_embed.proj.weight", "patch_embed.patch_embed.proj.bias", "patch_embed.norm.weight", "patch_embed.norm.bias",
        };
        for (int i = 0; i < config.VitDepth; i++)
        {
            AddBlock(names, $"patch_embed.blocks.{i}.", qkNorm: false);
        }

        for (int i = 0; i < config.Depth; i++)
        {
            AddBlock(names, $"frame_blocks.{i}.", qkNorm: true);
            AddBlock(names, $"inter_frame_blocks.{i}.", qkNorm: true);
        }

        return names;
    }

    /// <summary>The names under <c>camera_head.</c>, without the prefix.</summary>
    public static HashSet<string> CameraHead(VggtOmegaConfig config)
    {
        HashSet<string> names = new(StringComparer.Ordinal)
        {
            "token_norm.weight", "token_norm.bias", "trunk_norm.weight", "trunk_norm.bias",
            "camera_branch.0.weight", "camera_branch.0.bias", "camera_branch.2.weight", "camera_branch.2.bias",
        };
        for (int i = 0; i < config.CameraDepth; i++)
        {
            AddBlock(names, $"trunk.{i}.", qkNorm: false);
        }

        return names;
    }

    /// <summary>The names under <c>dense_head.</c>, without the prefix.</summary>
    public static HashSet<string> DenseHead()
    {
        HashSet<string> names = new(StringComparer.Ordinal)
        {
            "norm.weight", "norm.bias", "proj.weight", "proj.bias", "proj_conf.weight", "proj_conf.bias",
        };
        for (int i = 0; i < 4; i++)
        {
            names.Add($"projects.{i}.weight");
            names.Add($"projects.{i}.bias");
            names.Add($"scratch.layer{i + 1}_rn.weight");
            names.Add($"scratch.refinenet{i + 1}.out_conv.weight");
            names.Add($"scratch.refinenet{i + 1}.out_conv.bias");
            foreach (string unit in i == 3 ? new[] { "resConfUnit2" } : ["resConfUnit1", "resConfUnit2"])
            {
                foreach (string conv in new[] { "conv1", "conv2" })
                {
                    names.Add($"scratch.refinenet{i + 1}.{unit}.{conv}.weight");
                    names.Add($"scratch.refinenet{i + 1}.{unit}.{conv}.bias");
                }
            }
        }

        foreach (int i in new[] { 0, 1, 3 })   // level 2 is an identity: no parameters
        {
            names.Add($"resize_layers.{i}.weight");
            names.Add($"resize_layers.{i}.bias");
        }

        return names;
    }

    /// <summary>Refuses a checkpoint that holds a tensor under <paramref name="prefix"/> that is not in <paramref name="expected"/>.</summary>
    /// <exception cref="InvalidOperationException">An unexpected key; the message names up to five.</exception>
    public static void RequireNoOthers(IEnumerable<string> keys, string prefix, HashSet<string> expected)
    {
        List<string> unexpected = [];
        foreach (string key in keys)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal) && !expected.Contains(key[prefix.Length..]))
            {
                unexpected.Add(key);
            }
        }

        if (unexpected.Count > 0)
        {
            unexpected.Sort(StringComparer.Ordinal);
            throw new InvalidOperationException(
                $"The VGGT-Omega checkpoint holds {unexpected.Count} tensor(s) under '{prefix}' this loader does not know, such as {string.Join(", ", unexpected.Take(5))}: it is another release or layout.");
        }
    }

    private static void AddBlock(HashSet<string> names, string prefix, bool qkNorm)
    {
        foreach (string part in BlockParts)
        {
            names.Add(prefix + part);
        }

        if (qkNorm)
        {
            foreach (string part in QkNormParts)
            {
                names.Add(prefix + part);
            }
        }
    }
}
