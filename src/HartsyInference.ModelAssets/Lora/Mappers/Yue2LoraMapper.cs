using System.Text.RegularExpressions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Lora.Mappers;

/// <summary>Parses YuE2 LoRA files onto the split weights <see cref="Yue2CheckpointConverter"/> produces: the autoregressive stack
/// (<see cref="LoraTarget.TextEncoder2"/>) and the acoustic stack (<see cref="LoraTarget.Transformer"/>), both under <c>model.layers.N.*</c>.
/// <para>Two spellings. The native one names the modules of the original checkpoint, <c>layers.N.self_attn.q_proj.lora_A</c>, with the acoustic
/// stack's own <c>nar_self_attn</c> / <c>nar_mlp</c> and <c>vae2llm</c> / <c>llm2vae</c>, an optional <c>model.</c> root, and the bare
/// <c>.lora_A</c> / <c>.lora_B</c> suffix no other format uses. The ComfyUI one fuses the projections like the repack does:
/// <c>text_encoders.model.layers.N.self_attn.qkv_proj</c> for the autoregressive stack and <c>diffusion_model.model.layers.N.*</c> for the
/// acoustic one, plus <c>diffusion_model.vae2llm</c> / <c>llm2vae</c> with full-weight <c>.diff</c> / <c>.diff_b</c>.</para>
/// <para>An adapter on a fused weight is cut by the rows the converter cuts it by (q, k, v; gate, up), through the same row windows FLUX.2 uses
/// (<see cref="LoraGroupBuffer.AssignFusedRows"/>). A file is claimed only by a module no other family has: a fused <c>qkv_proj</c> or
/// <c>gate_up_proj</c> under those two roots, a <c>nar_*</c> or <c>vae2llm</c> / <c>llm2vae</c> name, or the bare suffix on a module path.
/// A bare <c>layers.N.self_attn.q_proj.lora_A.weight</c> stays the generic bare-checkpoint format.</para></summary>
public static class Yue2LoraMapper
{
    private const string BareDown = ".lora_A";
    private const string BareUp = ".lora_B";

    private static readonly Regex ComfyBlock = new(
        @"^(?<root>text_encoders\.model|diffusion_model\.model)\.layers\.(?<layer>\d+)\.(?<module>self_attn\.(?:qkv_proj|o_proj)|mlp\.(?:gate_up_proj|down_proj))$",
        RegexOptions.Compiled);
    private static readonly Regex ComfyTop = new(@"^diffusion_model\.(?<module>vae2llm|llm2vae)$", RegexOptions.Compiled);
    private static readonly Regex NativeBlock = new(
        @"^(?:model\.)?layers\.(?<layer>\d+)\.(?<nar>nar_)?(?<module>self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)$", RegexOptions.Compiled);
    private static readonly Regex NativeTop = new(@"^(?:model\.)?(?<module>vae2llm|llm2vae)$", RegexOptions.Compiled);

    /// <summary>Whether <paramref name="key"/> names a module that marks its file as a YuE2 adapter (see the class summary).</summary>
    public static bool IsDistinctive(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        if (!TrySplit(key, out string root, out LoraRole _, out bool bare))
        {
            return false;
        }
        if (ComfyTop.IsMatch(root) || NativeTop.IsMatch(root))
        {
            return true;
        }
        if (ComfyBlock.Match(root) is { Success: true } comfy)
        {
            return comfy.Groups["module"].Value is "self_attn.qkv_proj" or "mlp.gate_up_proj";
        }
        return NativeBlock.Match(root) is { Success: true } native && (bare || native.Groups["nar"].Success);
    }

    /// <summary>Whether <paramref name="key"/> is a native bare-suffix adapter tensor (<c>….lora_A</c>), which the shared suffix vocabulary does not list.</summary>
    private static bool IsBareAdapterKey(string key) =>
        key.EndsWith(BareDown, StringComparison.Ordinal) || key.EndsWith(BareUp, StringComparison.Ordinal);

    /// <summary>Parses every YuE2 layer in the file, and its full-weight diffs into <paramref name="fullWeightDiffs"/>.</summary>
    /// <param name="geometry">The checkpoint's projection sizes, which cut a fused weight's rows.</param>
    public static IReadOnlyList<LoraLayer> ParseLayers(SafeTensorsLoader loader, Yue2Geometry geometry,
        out IReadOnlyList<LoraFullWeightDiff> fullWeightDiffs)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(geometry);
        Dictionary<(LoraTarget, string), LoraGroupBuffer> groups = [];
        List<LoraFullWeightDiff> diffs = [];
        int foreign = 0;
        foreach (string key in loader.Descriptors.Keys)
        {
            if (!TrySplit(key, out string root, out LoraRole role, out bool _))
            {
                continue;
            }
            if (!TryResolve(root, geometry, out Resolved resolved))
            {
                foreign++;
                continue;
            }
            Tensor tensor = loader.GetTensor(key);
            if (role is LoraRole.Diff or LoraRole.BiasDiff)
            {
                diffs.Add(Diff(key, resolved, role == LoraRole.BiasDiff, tensor));
            }
            else if (resolved.Rows is null)
            {
                LoraGroupBuffer.GetOrCreate(groups, resolved.Target, resolved.Keys[0], key).Assign(role, tensor);
            }
            else if (!LoraGroupBuffer.AssignFusedRows(groups, resolved.Target, Slices(resolved), key, role, tensor))
            {
                throw new NotSupportedException($"YuE2 LoRA key '{key}' is a {role} tensor on a fused projection, which cannot be cut onto "
                    + "the split weights. Use a low-rank adapter.");
            }
        }

        if (foreign > 0)
        {
            Logs.Warning($"YuE2 LoRA: skipped {foreign} keys outside the language and acoustic stacks' projections.");
        }
        IReadOnlyList<LoraLayer> layers = LoraGroupBuffer.BuildLayers(groups,
            sourceKey => $"YuE2 LoRA group '{sourceKey}' is missing a matrix its decomposition needs; skipping.");
        fullWeightDiffs = diffs;
        // A file the detector claimed that yields nothing would otherwise load as an empty LoRA and generate unchanged.
        if (layers.Count == 0 && diffs.Count == 0)
        {
            throw new NotSupportedException("YuE2 LoRA has no complete layers, so it would change nothing. Check that the file is a "
                + "low-rank adapter with both matrices of each pair.");
        }
        return layers;
    }

    /// <summary>Resolves a LoRA root (role suffix already stripped) to the split weights it adapts; false for a name that is none of YuE2's.</summary>
    internal static bool TryResolve(string root, Yue2Geometry geometry, out Resolved resolved)
    {
        resolved = default;
        if (ComfyBlock.Match(root) is { Success: true } comfy)
        {
            LoraTarget target = comfy.Groups["root"].Value.StartsWith("text_encoders", StringComparison.Ordinal)
                ? LoraTarget.TextEncoder2 : LoraTarget.Transformer;
            resolved = Block(target, int.Parse(comfy.Groups["layer"].Value), comfy.Groups["module"].Value, geometry);
            return true;
        }
        if (NativeBlock.Match(root) is { Success: true } native)
        {
            LoraTarget target = native.Groups["nar"].Success ? LoraTarget.Transformer : LoraTarget.TextEncoder2;
            resolved = Block(target, int.Parse(native.Groups["layer"].Value), native.Groups["module"].Value, geometry);
            return true;
        }
        Match top = ComfyTop.Match(root);
        if (!top.Success)
        {
            top = NativeTop.Match(root);
        }
        if (!top.Success)
        {
            return false;
        }
        resolved = new Resolved(LoraTarget.Transformer, [$"{top.Groups["module"].Value}.weight"], null);
        return true;
    }

    private static Resolved Block(LoraTarget target, int layer, string module, Yue2Geometry geometry)
    {
        string prefix = $"model.layers.{layer}.";
        long q = (long)geometry.NumAttentionHeads * geometry.HeadDim;
        long kv = (long)geometry.NumKeyValueHeads * geometry.HeadDim;
        return module switch
        {
            "self_attn.qkv_proj" => new Resolved(target,
                [$"{prefix}self_attn.q_proj.weight", $"{prefix}self_attn.k_proj.weight", $"{prefix}self_attn.v_proj.weight"], [q, kv, kv]),
            "mlp.gate_up_proj" => new Resolved(target,
                [$"{prefix}mlp.gate_proj.weight", $"{prefix}mlp.up_proj.weight"], [geometry.IntermediateSize, geometry.IntermediateSize]),
            _ => new Resolved(target, [$"{prefix}{module}.weight"], null),
        };
    }

    private static (string CanonicalKey, long Rows)[] Slices(Resolved resolved)
    {
        (string, long)[] slices = new (string, long)[resolved.Keys.Length];
        for (int i = 0; i < slices.Length; i++)
        {
            slices[i] = (resolved.Keys[i], resolved.Rows![i]);
        }
        return slices;
    }

    /// <summary>A full-weight delta on a module that is not cut: the rows of a fused one would need the weight's own bias layout, which no file carries.</summary>
    private static LoraFullWeightDiff Diff(string key, Resolved resolved, bool bias, Tensor diff)
    {
        if (resolved.Rows is not null)
        {
            throw new NotSupportedException($"YuE2 LoRA key '{key}' is a full-weight diff on a fused projection, which this engine does not cut.");
        }
        string weightKey = resolved.Keys[0];
        return new LoraFullWeightDiff
        {
            TargetKey = bias ? weightKey[..^".weight".Length] + ".bias" : weightKey,
            Target = resolved.Target,
            Diff = diff,
            IsBias = bias,
        };
    }

    /// <summary>Splits a key into its module root and role: the shared suffix vocabulary first, then the native bare <c>.lora_A</c> / <c>.lora_B</c>.</summary>
    private static bool TrySplit(string key, out string root, out LoraRole role, out bool bare)
    {
        bare = false;
        if (LoraRoleSuffix.TryStrip(key, out root, out role))
        {
            return true;
        }
        bare = IsBareAdapterKey(key);
        role = key.EndsWith(BareDown, StringComparison.Ordinal) ? LoraRole.Down : LoraRole.Up;
        root = bare ? key[..^BareDown.Length] : string.Empty;
        return bare;
    }

    /// <summary>The split weights a source module adapts, in its up matrix's row order, and the rows each takes; null rows mean one weight, uncut.</summary>
    internal readonly record struct Resolved(LoraTarget Target, string[] Keys, long[]? Rows);
}
