using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.LLM.Transformer;

/// <summary>Maps the BailingMoeV2 text encoder of a Ming-Image checkpoint (Comfy-Org single file, keys under <c>thinker.</c>) onto the names
/// <see cref="GenericTransformer.LoadWeights"/> reads under the <c>model</c> prefix, unpacking the quantised layers on the way.</summary>
/// <remarks><para>The stacked expert tensors (<c>mlp.experts.gate_up_proj</c>, <c>mlp.experts.down_proj</c>) are flattened to 2-D before the W4A8 decode,
/// which rejects 3-D input. Each split expert view then carries the row slice of its stack's per-row scale, so gate and up have their own aligned scales.
/// Int8 tensorwise linears (including the stacks) take their scale through <see cref="CheckpointConvertUtils.AttachInt8QuantInfo"/>.</para>
/// <para>Ownership: the W4A8 layers decoded here are added to <paramref name="allocated"/>, and the caller disposes them after the model is done. Every
/// other tensor in the result is a borrowed view of <paramref name="source"/>, which must outlive the model.</para></remarks>
public static class BailingMoeV2CheckpointMapper
{
    /// <summary>The prefix of the text decoder's keys in the Ming-Image checkpoint; everything else belongs to another component.</summary>
    public const string TextPrefix = "thinker.";

    /// <summary>How a checkpoint key is handled. <see cref="Unused"/> keys are read by no path in the engine on purpose.</summary>
    public enum KeyKind
    {
        /// <summary>A text-decoder tensor (or companion) this mapper reads.</summary>
        Text,

        /// <summary>A key the engine does not read on purpose: <c>audio_gate.*</c>, which exists only in the upstream checkpoint. Audio input is refused.</summary>
        Unused,

        /// <summary>A key of another component (connector, projectors, query tokens, vision tower, tokenizer).</summary>
        NonText,
    }

    /// <summary>Classifies one key of the checkpoint. Unknown text keys are <see cref="KeyKind.Text"/> here and fail in <see cref="Map"/> with their name.</summary>
    public static KeyKind Classify(string key)
    {
        // audio_gate exists only in the inclusionAI layout (model.model.layers.N.mlp.audio_gate.*); it is unused under any prefix.
        if (key.Contains(".mlp.audio_gate.", StringComparison.Ordinal)) return KeyKind.Unused;
        return key.StartsWith(TextPrefix, StringComparison.Ordinal) ? KeyKind.Text : KeyKind.NonText;
    }

    /// <summary>Maps the checkpoint's text decoder to the engine's names, with the experts split and the quantised layers decoded.</summary>
    /// <exception cref="InvalidDataException">A key is unknown, or a layer lacks the tensors the engine reads (a missing norm weight is an error).</exception>
    public static Dictionary<string, Tensor> Map(IReadOnlyDictionary<string, Tensor> source, TransformerConfig config, List<Tensor> allocated)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(allocated);
        if (config.Moe is not { } moe) throw new ArgumentException("BailingMoeV2 maps MoE layers; the config has no Moe block.", nameof(config));

        // 1. The text decoder's tensors under their checkpoint names. Audio routers are dropped here, by name.
        Dictionary<string, Tensor> work = new(StringComparer.Ordinal);
        foreach ((string key, Tensor tensor) in source)
        {
            KeyKind kind = Classify(key);
            if (kind == KeyKind.Text) work[key] = tensor;
        }

        // 2. Flatten each 3-D expert stack (and its companions) to 2-D rows, so the W4A8 decode and the int8 scale attach see ordinary layers.
        foreach (string key in work.Keys.ToArray())
        {
            if (!IsExpertStack(key) || !work.TryGetValue(key, out Tensor? stack) || stack.Shape.Rank != 3) continue;
            string stem = key[..^".weight".Length];
            FlattenRows(work, key, stack);                                   // [E, out, in]    → [E·out, in]
            if (work.TryGetValue(stem + ".weight_s_rel", out Tensor? sRel) && sRel.Shape.Rank == 3)
                FlattenRows(work, stem + ".weight_s_rel", sRel);             // [E, out, g]     → [E·out, g]
            if (work.TryGetValue(stem + ".weight_s_channel", out Tensor? sChannel) && sChannel.Shape.Rank == 2)
                work[stem + ".weight_s_channel"] = sChannel.Reshape(new TensorShape(sChannel.Shape[0] * sChannel.Shape[1]));   // [E, out] → [E·out]
            if (work.TryGetValue(stem + ".weight_scale", out Tensor? scale) && scale.Shape.Rank == 3)
                FlattenRows(work, stem + ".weight_scale", scale);            // [E, out, 1]     → [E·out, 1]
        }

        // 3. Decode the W4A8 layers to their int8 grid, then move the int8 tensorwise companions onto their weights.
        Dictionary<string, Tensor> decoded = CheckpointConvertUtils.DequantW4A8(work, allocated);
        decoded = CheckpointConvertUtils.AttachInt8QuantInfo(decoded);

        // 4. Rename, split the expert stacks, and attach each split view's row scales.
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        int experts = moe.NumExperts;
        foreach ((string key, Tensor tensor) in decoded)
        {
            if (Classify(key) != KeyKind.Text) continue;
            string name = key[TextPrefix.Length..];
            if (name.Contains(".mlp.experts.", StringComparison.Ordinal))
            {
                if (name.EndsWith(".mlp.experts.gate_up_proj.weight", StringComparison.Ordinal))
                {
                    string layer = MapLayer(name[..^".mlp.experts.gate_up_proj.weight".Length]);
                    int inter = moe.MoeIntermediateSize, inDim = config.HiddenSize;
                    string gate = $"{layer}.mlp.experts.{{0}}.gate_proj.weight", up = $"{layer}.mlp.experts.{{0}}.up_proj.weight";
                    StackedExperts.SplitGateUp(weights, tensor, gate, up, experts, inter, inDim);
                    AttachExpertScales(weights, tensor, gate, experts, 2 * inter, inter, 0);
                    AttachExpertScales(weights, tensor, up, experts, 2 * inter, inter, inter);
                    continue;
                }
                if (name.EndsWith(".mlp.experts.down_proj.weight", StringComparison.Ordinal))
                {
                    string layer = MapLayer(name[..^".mlp.experts.down_proj.weight".Length]);
                    string down = $"{layer}.mlp.experts.{{0}}.down_proj.weight";
                    StackedExperts.Split(weights, tensor, down, experts, config.HiddenSize, moe.MoeIntermediateSize);
                    AttachExpertScales(weights, tensor, down, experts, config.HiddenSize, config.HiddenSize, 0);
                    continue;
                }
                throw new InvalidDataException($"BailingMoeV2 checkpoint: unknown expert tensor '{key}'.");
            }
            weights[MapName(name)] = tensor;
        }

        RequireNormsAndRouters(weights, config);
        return weights;
    }

    /// <summary>The engine name of a checkpoint tensor (without <c>thinker.</c>), under the <c>model</c> prefix.</summary>
    internal static string MapName(string name)
    {
        if (name is "embed_tokens.weight" or "norm.weight") return "model." + name;
        if (name == "lm_head.weight") return name;
        if (!name.StartsWith("layers.", StringComparison.Ordinal))
            throw new InvalidDataException($"BailingMoeV2 checkpoint: unknown text tensor 'thinker.{name}'.");
        int dot = name.IndexOf('.', "layers.".Length);
        string layer = $"model.layers.{name["layers.".Length..dot]}";
        string rest = name[(dot + 1)..];
        string mapped = rest switch
        {
            "input_layernorm.weight" or "post_attention_layernorm.weight" => rest,
            _ when rest.StartsWith("attention.query_key_value.", StringComparison.Ordinal) => "self_attn.qkv_proj." + rest["attention.query_key_value.".Length..],
            _ when rest.StartsWith("attention.dense.", StringComparison.Ordinal) => "self_attn.o_proj." + rest["attention.dense.".Length..],
            "attention.q_norm.weight" => "self_attn.q_norm.weight",
            "attention.k_norm.weight" => "self_attn.k_norm.weight",
            "mlp.gate.proj.weight" => "mlp.gate.weight",
            "mlp.gate.expert_bias" => "mlp.gate.e_score_correction_bias",
            "mlp.image_gate.proj.weight" => "mlp.image_gate.weight",
            "mlp.image_gate.expert_bias" => "mlp.image_gate.e_score_correction_bias",
            _ when rest.StartsWith("mlp.shared_experts.", StringComparison.Ordinal) => "mlp.shared_expert." + rest["mlp.shared_experts.".Length..],
            _ when rest.StartsWith("mlp.gate_proj.", StringComparison.Ordinal) || rest.StartsWith("mlp.up_proj.", StringComparison.Ordinal)
                || rest.StartsWith("mlp.down_proj.", StringComparison.Ordinal) => rest,   // dense layer 0
            _ => throw new InvalidDataException($"BailingMoeV2 checkpoint: unknown text tensor 'thinker.{name}'."),
        };
        return $"{layer}.{mapped}";
    }

    /// <summary>The engine prefix of a checkpoint layer name (<c>layers.N</c> → <c>model.layers.N</c>).</summary>
    private static string MapLayer(string checkpointLayer) => "model." + checkpointLayer;

    private static bool IsExpertStack(string key) =>
        key.Contains(".mlp.experts.gate_up_proj.weight", StringComparison.Ordinal) || key.Contains(".mlp.experts.down_proj.weight", StringComparison.Ordinal);

    /// <summary>Replaces the 3-D tensor at <paramref name="key"/> with its 2-D row view (<c>[E·rows, …]</c>), and the same for its 1-D or 2-D companion.</summary>
    private static void FlattenRows(Dictionary<string, Tensor> work, string key, Tensor tensor)
    {
        long rows = tensor.Shape[0] * tensor.Shape[1];
        long cols = tensor.Shape.Rank == 3 ? tensor.Shape[2] : 1;
        work[key] = tensor.Reshape(new TensorShape(rows, cols));
    }

    /// <summary>Gives each split view the row slice of its stack's int8 tensorwise scale: the view covers rows <paramref name="firstRow"/>..+<paramref name="rows"/>
    /// of the stack's <paramref name="stackRows"/>-row flat tensor.</summary>
    private static void AttachExpertScales(Dictionary<string, Tensor> weights, Tensor flat, string template, int experts, long stackRowsPerExpert,
        long rows, long firstRow)
    {
        if (flat.QuantInfo is not { } info) return;
        for (int x = 0; x < experts; x++)
        {
            string name = template.Replace("{0}", x.ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
            weights[name].QuantInfo = info.SliceRows((long)x * stackRowsPerExpert + firstRow, rows, name);
        }
    }

    private static void RequireNormsAndRouters(Dictionary<string, Tensor> weights, TransformerConfig config)
    {
        for (int i = 0; i < config.NumLayers; i++)
        {
            string layer = $"model.layers.{i}";
            foreach (string required in (string[])[$"{layer}.self_attn.q_norm.weight", $"{layer}.self_attn.k_norm.weight", $"{layer}.input_layernorm.weight", $"{layer}.post_attention_layernorm.weight"])
            {
                if (!weights.ContainsKey(required)) throw new InvalidDataException($"BailingMoeV2 checkpoint: '{required}' is missing; Q/K and layer norms are always read.");
            }
            if (config.IsMoeLayer(i) && !weights.ContainsKey($"{layer}.mlp.gate.weight"))
                throw new InvalidDataException($"BailingMoeV2 checkpoint: '{layer}.mlp.gate.proj.weight' is missing.");
        }
    }
}
