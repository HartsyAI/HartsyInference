using System.Text.RegularExpressions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Lora.Mappers;

/// <summary>Parses FLUX.2 (Klein, Dev, Open Vision Banana) LoRA files onto the split weight keys <see cref="Flux2CheckpointConverter"/>
/// produces, in each spelling a trainer emits: diffusers/PEFT under <c>transformer.</c> or bare, BFL names under <c>diffusion_model.</c>
/// or bare (ComfyUI, ai-toolkit), and kohya <c>lora_unet_</c>.
/// <para>An adapter on a weight the converter splits is cut by the same rows: the SwiGLU input (<c>ff.linear_in</c>, BFL
/// <c>*_mlp.0</c>) into gate and up halves, a single block's <c>attn.to_qkv_mlp_proj</c> (BFL <c>linear1</c>) into q, k, v (H rows each,
/// H being the down matrix's width) then gate and up, and BFL's fused <c>qkv</c> into thirds. The up matrix is cut into row views; down
/// and alpha are shared. BFL's final <c>adaLN_modulation.1</c> rows are <c>[shift | scale]</c> where the converted <c>norm_out.linear</c>'s
/// are <c>[scale | shift]</c>, so its up matrix is reordered into a copy that <paramref name="ownedTensors"/> keeps for the file's lifetime.</para>
/// <para>A group that cannot be cut (a LyCORIS or DoRA adapter on a fused weight, rows that do not tile) and a module with no FLUX.2
/// name keep their source name, so <see cref="LoraStack"/> reports them as skipped rather than the mapper dropping them.</para></summary>
public static class Flux2LoraMapper
{
    private const string KohyaPrefix = "lora_unet_";

    /// <summary>FLUX.2's MLP ratio in every variant; used only to recognize a FLUX.2 file by its shapes, never to cut rows.</summary>
    private const int MlpRatio = 3;

    /// <summary>Dotted wrappers in front of a module path, longest first; a root carrying none is the module path itself.</summary>
    private static readonly string[] DottedWrappers = ["model.diffusion_model.", "diffusion_model.", "transformer."];

    private static readonly Regex DoubleBlock = new(@"^double_blocks_(\d+)_(img|txt)_(attn_qkv|attn_proj|mlp_0|mlp_2)$", RegexOptions.Compiled);
    private static readonly Regex SingleBlock = new(@"^single_blocks_(\d+)_(linear1|linear2)$", RegexOptions.Compiled);
    private static readonly Regex DiffusersSwiGlu = new(@"^(transformer_blocks\.\d+\.ff(?:_context)?)\.linear_in$", RegexOptions.Compiled);
    private static readonly Regex DiffusersSingleFused = new(@"^(single_transformer_blocks\.\d+\.attn)\.to_qkv_mlp_proj$", RegexOptions.Compiled);

    /// <summary>Diffusers modules only FLUX.2 has: its SwiGLU feed-forward, the single block's fused projection, the shared modulations.</summary>
    private static readonly Regex DistinctiveDiffusers = new(
        @"^(transformer_blocks\.\d+\.ff(_context)?\.linear_(in|out)|single_transformer_blocks\.\d+\.attn\.to_qkv_mlp_proj"
        + @"|double_stream_modulation_(img|txt)\.linear|single_stream_modulation\.linear)$", RegexOptions.Compiled);

    /// <summary>BFL modules only FLUX.2 has, in the underscored spelling: the shared modulations.</summary>
    private static readonly Regex DistinctiveBfl = new(@"^(double_stream_modulation_(img|txt)|single_stream_modulation)_lin$", RegexOptions.Compiled);

    /// <summary>BFL top-level modules in the underscored spelling and the converted weight each one becomes.</summary>
    private static readonly Dictionary<string, string> TopLevel = new(StringComparer.Ordinal)
    {
        ["img_in"] = "x_embedder",
        ["txt_in"] = "context_embedder",
        ["time_in_in_layer"] = "time_guidance_embed.timestep_embedder.linear_1",
        ["time_in_out_layer"] = "time_guidance_embed.timestep_embedder.linear_2",
        ["guidance_in_in_layer"] = "time_guidance_embed.guidance_embedder.linear_1",
        ["guidance_in_out_layer"] = "time_guidance_embed.guidance_embedder.linear_2",
        ["double_stream_modulation_img_lin"] = "double_stream_modulation_img.linear",
        ["double_stream_modulation_txt_lin"] = "double_stream_modulation_txt.linear",
        ["single_stream_modulation_lin"] = "single_stream_modulation.linear",
        ["final_layer_linear"] = "proj_out",
    };

    private const string FinalAdaLnBody = "final_layer_adaLN_modulation_1";

    /// <summary>Parses every FLUX.2 layer in the file. Tensors the mapper allocates are added to <paramref name="ownedTensors"/>, which the
    /// caller disposes with the file.</summary>
    public static IReadOnlyList<LoraLayer> ParseLayers(SafeTensorsLoader loader, ICollection<Tensor> ownedTensors)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(ownedTensors);
        Dictionary<(LoraTarget, string), LoraGroupBuffer> groups = [];
        // Groups on a weight the converter splits or reorders, keyed by source root, cut once every matrix of the group is known.
        Dictionary<(LoraTarget, string), LoraGroupBuffer> pending = [];
        Dictionary<string, Resolved> pendingResolved = new(StringComparer.Ordinal);
        HashSet<string> unresolvedKohya = new(StringComparer.Ordinal);
        foreach (string key in loader.Descriptors.Keys)
        {
            if (!LoraRoleSuffix.TryStrip(key, out string root, out LoraRole role))
                continue;
            if (role is LoraRole.Diff or LoraRole.BiasDiff)
            {
                Logs.Warning($"FLUX.2 LoRA key '{key}' is a full-weight diff, which this format does not carry; skipping.");
                continue;
            }
            Tensor tensor = loader.GetTensor(key);
            if (IsTextEncoderRoot(root))
            {
                // Not a transformer module; the stack reports it against the component the recipe does not pass.
                LoraGroupBuffer.GetOrCreate(groups, LoraTarget.TextEncoder2, root + ".weight", key).Assign(role, tensor);
                continue;
            }
            Resolved resolved = Resolve(root, out bool unresolvedKohyaName);
            if (unresolvedKohyaName)
            {
                unresolvedKohya.Add(root);
                LoraGroupBuffer.GetOrCreate(groups, LoraTarget.Transformer, root, key).Assign(role, tensor);
                continue;
            }
            if (resolved.Cut == Cut.None)
            {
                LoraGroupBuffer.GetOrCreate(groups, LoraTarget.Transformer, resolved.Targets[0], key).Assign(role, tensor);
                continue;
            }
            pendingResolved[root] = resolved;
            LoraGroupBuffer.GetOrCreate(pending, LoraTarget.Transformer, root, key).Assign(role, tensor);
        }

        foreach (((LoraTarget _, string root), LoraGroupBuffer group) in pending)
            Finish(groups, group, pendingResolved[root], ownedTensors);

        IReadOnlyList<LoraLayer> built = LoraGroupBuffer.BuildLayers(groups,
            sourceKey => $"FLUX.2 LoRA group '{sourceKey}' is missing a matrix its decomposition needs; skipping.");
        if (unresolvedKohya.Count == 0)
            return built;
        List<LoraLayer> layers = new(built.Count);
        foreach (LoraLayer layer in built)
        {
            layers.Add(!unresolvedKohya.Contains(layer.TargetKey) ? layer : new LoraLayer
            {
                TargetKey = layer.TargetKey,
                Target = layer.Target,
                Delta = layer.Delta,
                KohyaModuleName = layer.TargetKey[KohyaPrefix.Length..],
            });
        }
        return layers;
    }

    /// <summary>Whether the file is a FLUX.2 LoRA: it names a module only FLUX.2 has, or a BFL block module whose matrices have
    /// FLUX.2's MLP-ratio-3 shapes (FLUX.1, Chroma and HunyuanImage use ratio 4 under the same names). A file adapting only the
    /// attention and the embedders carries neither, and maps the same either way.</summary>
    public static bool IsFlux2(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        ArgumentNullException.ThrowIfNull(descriptors);
        Dictionary<string, (long Rows, long Columns)> down = new(StringComparer.Ordinal), up = new(StringComparer.Ordinal);
        foreach ((string key, SafeTensorDescriptor descriptor) in descriptors)
        {
            if (!LoraRoleSuffix.TryStrip(key, out string root, out LoraRole role))
                continue;
            if (IsDistinctiveRoot(root))
                return true;
            if (descriptor.Shape.Rank != 2 || role is not (LoraRole.Down or LoraRole.Up))
                continue;
            string body = BflBody(root);
            if (DoubleBlock.IsMatch(body) || SingleBlock.IsMatch(body))
                (role == LoraRole.Down ? down : up)[body] = (descriptor.Shape[0], descriptor.Shape[1]);
        }
        foreach ((string body, (long _, long inFeatures)) in down)
        {
            if (up.TryGetValue(body, out (long Rows, long Columns) upShape) && HasFlux2Shape(body, upShape.Rows, inFeatures))
                return true;
        }
        return false;
    }

    /// <summary>Resolves a LoRA root (role suffix already stripped) to the converted weights it adapts and how its rows are cut
    /// (pure, testable). An unknown root keeps its own name so the merge reports it; an unknown kohya name is flagged for
    /// resolution against the target's weight names.</summary>
    internal static Resolved Resolve(string root, out bool unresolvedKohyaName)
    {
        ArgumentNullException.ThrowIfNull(root);
        unresolvedKohyaName = false;
        string bflBody = BflBody(root);
        Resolved? bfl = FromBfl(bflBody);
        if (bfl is not null)
            return bfl.Value;
        if (root.StartsWith(KohyaPrefix, StringComparison.Ordinal))
        {
            unresolvedKohyaName = true;
            return new Resolved([root], Cut.None);
        }
        string body = StripDottedWrapper(root);
        Match match;
        if ((match = DiffusersSwiGlu.Match(body)).Success)
            return SwiGlu(match.Groups[1].Value);
        if ((match = DiffusersSingleFused.Match(body)).Success)
            return SingleFused(match.Groups[1].Value);
        return new Resolved([body + ".weight"], Cut.None);
    }

    /// <summary>Cuts a pending group onto its split weights, or keeps it whole under its source name when it cannot be cut.</summary>
    private static void Finish(Dictionary<(LoraTarget, string), LoraGroupBuffer> groups, LoraGroupBuffer group, Resolved resolved,
        ICollection<Tensor> ownedTensors)
    {
        string sourceKey = group.FirstSourceKey;
        if (group.BuildDelta() is not StandardLoraDelta { DoraScale: null } delta)
        {
            KeepWhole(groups, group, "is not a plain low-rank pair, which cannot be cut onto the split weights");
            return;
        }
        long rows = delta.Up.Shape[0];
        long[]? cut = RowCut(resolved.Cut, rows, delta.Down.Shape[1]);
        if (cut is null)
        {
            KeepWhole(groups, group, $"has {rows} up rows, which do not tile the split weights");
            return;
        }
        if (resolved.Cut == Cut.SwapHalves)
        {
            Tensor swapped = CheckpointConvertUtils.SwapScaleShiftHalves(delta.Up);
            ownedTensors.Add(swapped);
            LoraGroupBuffer target = LoraGroupBuffer.GetOrCreate(groups, LoraTarget.Transformer, resolved.Targets[0], sourceKey);
            target.Down = delta.Down;
            target.Up = swapped;
            target.Alpha = delta.Alpha;
            return;
        }
        (string CanonicalKey, long Rows)[] slices = new (string CanonicalKey, long Rows)[cut.Length];
        for (int i = 0; i < cut.Length; i++)
            slices[i] = (resolved.Targets[i], cut[i]);
        LoraGroupBuffer.AssignFusedRows(groups, LoraTarget.Transformer, slices, sourceKey, LoraRole.Down, delta.Down);
        LoraGroupBuffer.AssignFusedRows(groups, LoraTarget.Transformer, slices, sourceKey, LoraRole.Up, delta.Up);
        foreach ((string canonicalKey, long _) in slices)
            LoraGroupBuffer.GetOrCreate(groups, LoraTarget.Transformer, canonicalKey, sourceKey).Alpha = delta.Alpha;
    }

    /// <summary>Keeps a group that cannot be cut under its source name, where the merge finds no weight and reports it skipped.</summary>
    private static void KeepWhole(Dictionary<(LoraTarget, string), LoraGroupBuffer> groups, LoraGroupBuffer group, string reason)
    {
        Logs.Warning($"FLUX.2 LoRA group '{group.FirstSourceKey}' {reason}; it is not applied.");
        LoraRoleSuffix.TryStrip(group.FirstSourceKey, out string root, out LoraRole _);
        groups[(LoraTarget.Transformer, root + ".weight")] = group;
    }

    /// <summary>Row counts of each split in the up matrix, or null when they do not tile. H is the down matrix's width.</summary>
    private static long[]? RowCut(Cut cut, long rows, long hidden) => cut switch
    {
        Cut.SwapHalves => rows % 2 == 0 ? [rows] : null,
        Cut.Qkv => rows % 3 == 0 ? [rows / 3, rows / 3, rows / 3] : null,
        Cut.SwiGlu => rows % 2 == 0 ? [rows / 2, rows / 2] : null,
        Cut.SingleFused => rows > 3 * hidden && (rows - 3 * hidden) % 2 == 0
            ? [hidden, hidden, hidden, (rows - 3 * hidden) / 2, (rows - 3 * hidden) / 2]
            : null,
        _ => null,
    };

    /// <summary>Maps an underscored BFL module body to its converted weights, or null when it is not a FLUX.2 BFL module.</summary>
    private static Resolved? FromBfl(string body)
    {
        if (TopLevel.TryGetValue(body, out string? module))
            return new Resolved([module + ".weight"], Cut.None);
        if (body == FinalAdaLnBody)
            return new Resolved(["norm_out.linear.weight"], Cut.SwapHalves);
        Match match;
        if ((match = DoubleBlock.Match(body)).Success)
        {
            string block = $"transformer_blocks.{match.Groups[1].Value}";
            bool image = match.Groups[2].Value == "img";
            return match.Groups[3].Value switch
            {
                "attn_qkv" => image
                    ? new Resolved([$"{block}.attn.to_q.weight", $"{block}.attn.to_k.weight", $"{block}.attn.to_v.weight"], Cut.Qkv)
                    : new Resolved(
                        [$"{block}.attn.add_q_proj.weight", $"{block}.attn.add_k_proj.weight", $"{block}.attn.add_v_proj.weight"], Cut.Qkv),
                "attn_proj" => new Resolved([image ? $"{block}.attn.to_out.0.weight" : $"{block}.attn.to_add_out.weight"], Cut.None),
                "mlp_0" => SwiGlu(image ? $"{block}.ff" : $"{block}.ff_context"),
                _ => new Resolved([image ? $"{block}.ff.linear_out.weight" : $"{block}.ff_context.linear_out.weight"], Cut.None),
            };
        }
        if ((match = SingleBlock.Match(body)).Success)
        {
            string attention = $"single_transformer_blocks.{match.Groups[1].Value}.attn";
            return match.Groups[2].Value == "linear1" ? SingleFused(attention) : new Resolved([$"{attention}.to_out.weight"], Cut.None);
        }
        return null;
    }

    private static Resolved SwiGlu(string feedForward) =>
        new([$"{feedForward}.linear_in_gate.weight", $"{feedForward}.linear_in_up.weight"], Cut.SwiGlu);

    private static Resolved SingleFused(string attention) => new(
    [
        $"{attention}.to_q.weight", $"{attention}.to_k.weight", $"{attention}.to_v.weight",
        $"{attention}.linear_in_gate.weight", $"{attention}.linear_in_up.weight",
    ], Cut.SingleFused);

    /// <summary>Whether a BFL block module's [out, in] has FLUX.2's ratio-3 shape: <c>mlp.0</c> 6·H wide out, <c>mlp.2</c> 3·H in,
    /// <c>linear1</c> 9·H out and <c>linear2</c> 4·H in.</summary>
    private static bool HasFlux2Shape(string body, long outFeatures, long inFeatures)
    {
        if (body.EndsWith("_mlp_0", StringComparison.Ordinal))
            return outFeatures == 2 * MlpRatio * inFeatures;
        if (body.EndsWith("_mlp_2", StringComparison.Ordinal))
            return inFeatures == MlpRatio * outFeatures;
        if (body.EndsWith("_linear1", StringComparison.Ordinal))
            return outFeatures == (3 + 2 * MlpRatio) * inFeatures;
        if (body.EndsWith("_linear2", StringComparison.Ordinal))
            return inFeatures == (1 + MlpRatio) * outFeatures;
        return false;
    }

    private static bool IsDistinctiveRoot(string root) =>
        DistinctiveBfl.IsMatch(BflBody(root)) || DistinctiveDiffusers.IsMatch(StripDottedWrapper(root));

    private static bool IsTextEncoderRoot(string root) =>
        root.StartsWith("text_encoder.", StringComparison.Ordinal) || root.StartsWith("lora_te", StringComparison.Ordinal);

    /// <summary>The root as an underscored BFL body: the kohya name after its prefix, or the dotted name without its wrapper.</summary>
    private static string BflBody(string root) => root.StartsWith(KohyaPrefix, StringComparison.Ordinal)
        ? root[KohyaPrefix.Length..]
        : StripDottedWrapper(root).Replace('.', '_');

    private static string StripDottedWrapper(string root)
    {
        foreach (string wrapper in DottedWrappers)
        {
            if (root.StartsWith(wrapper, StringComparison.Ordinal))
                return root[wrapper.Length..];
        }
        return root;
    }

    /// <summary>How a source module's up rows map onto the converted weights.</summary>
    internal enum Cut
    {
        /// <summary>One converted weight, rows unchanged.</summary>
        None,

        /// <summary>BFL's fused attention: q, k, v in thirds.</summary>
        Qkv,

        /// <summary>The SwiGLU input: gate then up halves.</summary>
        SwiGlu,

        /// <summary>A single block's fused input: q, k, v (H rows each) then gate and up halves of the rest.</summary>
        SingleFused,

        /// <summary>BFL's final modulation: its <c>[shift | scale]</c> halves swapped into the converted <c>[scale | shift]</c>.</summary>
        SwapHalves,
    }

    /// <summary>The converted weight keys a source module adapts, in its up matrix's row order, and how the rows are cut.</summary>
    internal readonly record struct Resolved(string[] Targets, Cut Cut);
}
