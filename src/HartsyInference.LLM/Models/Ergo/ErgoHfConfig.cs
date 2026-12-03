using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Ergo;

/// <summary>The Amazon Ergo config (<c>model_type: "ergo"</c>) read from a real <c>config.json</c>, with every layout the engine does not run refused by name.
/// Reference: transformers v5.25.0, <c>configuration_ergo.py</c> and <c>modeling_ergo.py</c>.</summary>
/// <remarks><c>model_flavor</c>, <c>source_tp_size</c> and the token ids are training and tokenizer metadata and are not read. The modeling code ignores
/// <c>moe_expert_output_rms_norm</c> and always applies the per-expert norm, so a checkpoint that says false is refused rather than run differently.</remarks>
public sealed record ErgoHfConfig
{
    /// <summary>The <c>model_type</c> value this reader accepts.</summary>
    public const string ModelType = "ergo";

    /// <summary>Vocabulary size (<c>vocab_size</c>).</summary>
    public required int VocabSize { get; init; }

    /// <summary>Residual stream width (<c>hidden_size</c>).</summary>
    public required int HiddenSize { get; init; }

    /// <summary>Decoder layers (<c>num_hidden_layers</c>).</summary>
    public required int NumHiddenLayers { get; init; }

    /// <summary>Query heads (<c>num_attention_heads</c>).</summary>
    public required int NumAttentionHeads { get; init; }

    /// <summary>Key/value heads (<c>num_key_value_heads</c>).</summary>
    public required int NumKeyValueHeads { get; init; }

    /// <summary>Width of one head (<c>head_dim</c>); equals <see cref="HiddenSize"/> divided by <see cref="NumAttentionHeads"/>.</summary>
    public required int HeadDim { get; init; }

    /// <summary>Longest context the weights were trained for (<c>max_position_embeddings</c>).</summary>
    public required int MaxPositionEmbeddings { get; init; }

    /// <summary>Epsilon of every RMSNorm, the per-head QK norms included (<c>rms_norm_eps</c>).</summary>
    public required double RmsNormEps { get; init; }

    /// <summary>RoPE base of the sliding layers (<c>rope_theta</c>); global layers carry no position embedding.</summary>
    public required double RopeTheta { get; init; }

    /// <summary>Keys a sliding layer attends, its own position included (<c>local_attention_window</c>, alias <c>sliding_window</c>).</summary>
    public required int SlidingWindow { get; init; }

    /// <summary>Every n-th layer is global (<c>global_attention_every_n_layers</c>): layer <c>i</c> is global when <c>(i + 1) % n == 0</c>.</summary>
    public required int GlobalAttentionEveryNLayers { get; init; }

    /// <summary>Leading layers with a dense FFN (<c>num_dense_blocks</c>); the rest are MoE.</summary>
    public required int NumDenseBlocks { get; init; }

    /// <summary>Width of the dense FFN of the leading layers (<c>first_dense_intermediate_size</c>).</summary>
    public required int FirstDenseIntermediateSize { get; init; }

    /// <summary>Routed experts per MoE layer (<c>num_experts</c>).</summary>
    public required int NumExperts { get; init; }

    /// <summary>Experts each token selects (<c>num_experts_per_tok</c>).</summary>
    public required int NumExpertsPerTok { get; init; }

    /// <summary>Width of one routed expert (<c>moe_intermediate_size</c>).</summary>
    public required int MoeIntermediateSize { get; init; }

    /// <summary>Width of the shared expert (<c>shared_intermediate_size</c>).</summary>
    public required int SharedIntermediateSize { get; init; }

    /// <summary>Factor on the renormalized routing weights (<c>moe_routed_scaling_factor</c>).</summary>
    public required double RoutedScalingFactor { get; init; }

    /// <summary>How the routed-expert stacks are stored (<c>quantization_config</c>).</summary>
    public required ErgoQuantization Quantization { get; init; }

    /// <summary>Rows of the fused <c>wqkv</c> projection: q, then k, then v.</summary>
    public int QkvRows => (NumAttentionHeads + 2 * NumKeyValueHeads) * HeadDim;

    /// <summary>Width of the query projection output.</summary>
    public int QDim => NumAttentionHeads * HeadDim;

    /// <summary>Global (full-context, no position embedding) layers in the stack.</summary>
    public int GlobalLayerCount => NumHiddenLayers / GlobalAttentionEveryNLayers;

    /// <summary>Whether layer <paramref name="layer"/> attends the whole context without RoPE.</summary>
    public bool IsGlobalLayer(int layer) => (layer + 1) % GlobalAttentionEveryNLayers == 0;

    /// <summary>Whether layer <paramref name="layer"/> has the routed-expert FFN.</summary>
    public bool IsMoeLayer(int layer) => layer >= NumDenseBlocks;

    /// <summary>Reads <paramref name="path"/>.</summary>
    /// <exception cref="HartsyInferenceException">The file is not an Ergo config the engine runs.</exception>
    public static ErgoHfConfig Load(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        return Parse(File.ReadAllText(path));
    }

    /// <summary>Reads a <c>config.json</c> text.</summary>
    /// <exception cref="HartsyInferenceException">The text is not valid JSON, is not an Ergo config, or uses a layout the engine does not run.</exception>
    public static ErgoHfConfig Parse(string json)
    {
        ArgumentNullException.ThrowIfNull(json);
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json);
        }
        catch (JsonException ex)
        {
            throw new HartsyInferenceException($"Ergo config: not valid JSON: {ex.Message}", ex);
        }
        using (document)
        {
            if (document.RootElement.ValueKind != JsonValueKind.Object)
                throw new HartsyInferenceException("Ergo config: the JSON root is not an object.");
            return Read(document.RootElement);
        }
    }

    private static ErgoHfConfig Read(JsonElement root)
    {
        HfConfigFields f = new(root, "config", "Ergo");
        if (!string.Equals(f.OptionalString("model_type"), ModelType, StringComparison.Ordinal))
            throw new HartsyInferenceException($"Ergo config: model_type is '{f.OptionalString("model_type")}', not '{ModelType}'.");
        RefuseUnsupported(root, f);

        int hidden = f.Int("hidden_size");
        int heads = f.Int("num_attention_heads");
        int kvHeads = f.Int("num_key_value_heads");
        int headDim = f.Int("head_dim");
        int layers = f.Int("num_hidden_layers");
        int every = f.Int("global_attention_every_n_layers", 4);
        int dense = f.Int("num_dense_blocks", 1);
        int experts = f.Int("num_experts");
        int topK = f.Int("num_experts_per_tok");
        int moeWidth = f.Int("moe_intermediate_size");
        ErgoQuantization quantization = ReadQuantization(root);

        Require(heads > 0 && kvHeads > 0 && heads % kvHeads == 0, $"num_attention_heads {heads} must be a positive multiple of num_key_value_heads {kvHeads}.");
        Require(hidden > 0 && hidden % heads == 0 && headDim == hidden / heads, $"head_dim {headDim} must equal hidden_size {hidden} / num_attention_heads {heads}; the model derives it.");
        Require(layers > 0, $"num_hidden_layers {layers} must be positive.");
        Require(every >= 1 && every <= layers, $"global_attention_every_n_layers {every} must be in [1, num_hidden_layers {layers}].");
        Require(dense >= 0 && dense < layers, $"num_dense_blocks {dense} must be in [0, num_hidden_layers {layers}).");
        Require(experts > 0 && topK > 0 && topK <= experts, $"num_experts_per_tok {topK} must be in [1, num_experts {experts}].");
        if (quantization == ErgoQuantization.Mxfp4)
            Require(hidden % 32 == 0 && moeWidth % 32 == 0, $"MXFP4 stacks need hidden_size {hidden} and moe_intermediate_size {moeWidth} to be multiples of 32.");

        int window = f.OptionalInt("local_attention_window") ?? f.Int("sliding_window");
        Require(window >= 1, $"local_attention_window {window} must be at least 1.");
        int vocab = f.Int("vocab_size"), maxPositions = f.Int("max_position_embeddings"), sharedWidth = f.Int("shared_intermediate_size");
        int denseWidth = dense > 0 ? f.Int("first_dense_intermediate_size") : f.Int("first_dense_intermediate_size", 0);
        Require(vocab > 0 && maxPositions > 0, $"vocab_size {vocab} and max_position_embeddings {maxPositions} must be positive.");
        Require(moeWidth > 0 && sharedWidth > 0, $"moe_intermediate_size {moeWidth} and shared_intermediate_size {sharedWidth} must be positive.");
        Require(dense == 0 || denseWidth > 0, $"first_dense_intermediate_size {denseWidth} must be positive when num_dense_blocks is {dense}.");
        ErgoHfConfig config = new()
        {
            VocabSize = vocab,
            HiddenSize = hidden,
            NumHiddenLayers = layers,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = maxPositions,
            RmsNormEps = f.Double("rms_norm_eps", 1e-12),
            RopeTheta = ReadRopeTheta(root, f),
            SlidingWindow = window,
            GlobalAttentionEveryNLayers = every,
            NumDenseBlocks = dense,
            FirstDenseIntermediateSize = denseWidth,
            NumExperts = experts,
            NumExpertsPerTok = topK,
            MoeIntermediateSize = moeWidth,
            SharedIntermediateSize = sharedWidth,
            RoutedScalingFactor = f.Double("moe_routed_scaling_factor"),
            Quantization = quantization,
        };
        RequireScheduleMatches(root, config);
        return config;
    }

    private static void RefuseUnsupported(JsonElement root, HfConfigFields f)
    {
        if (f.Int("moe_latent_size", 0) != 0)
            throw new HartsyInferenceException("Ergo config: moe_latent_size is not 0; latent MoE blocks are not implemented for Ergo.");
        if (Has(root, "global_attention_scale"))
            throw new HartsyInferenceException("Ergo config: global_attention_scale is set; scaled global-layer logits are not implemented.");
        string? routing = f.OptionalString("moe_routing_method");
        if (routing is not null && !string.Equals(routing, "sigmoid_topk", StringComparison.Ordinal))
            throw new HartsyInferenceException($"Ergo config: moe_routing_method '{routing}' is not implemented; only sigmoid_topk is.");
        string? balance = f.OptionalString("moe_load_balance_strategy");
        if (balance is not null && !string.Equals(balance, "deepseek", StringComparison.Ordinal))
            throw new HartsyInferenceException($"Ergo config: moe_load_balance_strategy '{balance}' is not implemented; only the selection-only bias of 'deepseek' is.");
        if (!f.Bool("moe_expert_output_rms_norm", true))
            throw new HartsyInferenceException("Ergo config: moe_expert_output_rms_norm is false; the model always normalizes each expert's output.");
        if (f.Bool("tie_word_embeddings", false))
            throw new HartsyInferenceException("Ergo config: tie_word_embeddings is true; Ergo checkpoints carry a separate output.weight.");
        if (Has(root, "rope_scaling") || (Has(root, "rope_parameters") && !IsDefaultRope(root.GetProperty("rope_parameters"))))
            throw new HartsyInferenceException("Ergo config: rope scaling is set; only the default RoPE is implemented.");
    }

    private static ErgoQuantization ReadQuantization(JsonElement root)
    {
        if (!Has(root, "quantization_config")) return ErgoQuantization.None;
        JsonElement quant = root.GetProperty("quantization_config");
        string? method = quant.ValueKind == JsonValueKind.Object && quant.TryGetProperty("quant_method", out JsonElement m) && m.ValueKind == JsonValueKind.String
            ? m.GetString()
            : null;
        return string.Equals(method, "mxfp4", StringComparison.Ordinal)
            ? ErgoQuantization.Mxfp4
            : throw new HartsyInferenceException($"Ergo config: quantization_config.quant_method '{method}' is not implemented; only mxfp4 (or none) is.");
    }

    private static void RequireScheduleMatches(JsonElement root, ErgoHfConfig config)
    {
        if (TryStrings(root, "layer_types") is { } layerTypes)
        {
            for (int i = 0; i < config.NumHiddenLayers; i++)
            {
                string expected = config.IsGlobalLayer(i) ? "full_attention" : "sliding_attention";
                if (i >= layerTypes.Length || !string.Equals(layerTypes[i], expected, StringComparison.Ordinal))
                    throw new HartsyInferenceException($"Ergo config: layer_types[{i}] is not '{expected}', which global_attention_every_n_layers {config.GlobalAttentionEveryNLayers} implies.");
            }
        }
        if (TryStrings(root, "mlp_layer_types") is { } mlpTypes)
        {
            for (int i = 0; i < config.NumHiddenLayers; i++)
            {
                string expected = config.IsMoeLayer(i) ? "sparse" : "dense";
                if (i >= mlpTypes.Length || !string.Equals(mlpTypes[i], expected, StringComparison.Ordinal))
                    throw new HartsyInferenceException($"Ergo config: mlp_layer_types[{i}] is not '{expected}'; only {config.NumDenseBlocks} leading dense layer(s) then MoE layers are implemented.");
            }
        }
    }

    private static string[]? TryStrings(JsonElement root, string name)
    {
        if (!Has(root, name)) return null;
        JsonElement value = root.GetProperty(name);
        if (value.ValueKind != JsonValueKind.Array) throw new HartsyInferenceException($"Ergo config: {name} must be an array of strings.");
        List<string> items = [];
        foreach (JsonElement element in value.EnumerateArray())
        {
            if (element.ValueKind != JsonValueKind.String) throw new HartsyInferenceException($"Ergo config: {name} must be an array of strings.");
            items.Add(element.GetString()!);
        }
        return [.. items];
    }

    /// <summary>The reference accepts <c>rope_parameters</c> flat (describing sliding attention) or keyed by layer type, with full attention <c>null</c>
    /// (no position embedding on global layers). Both default-type shapes are accepted; anything else is scaling this engine does not implement.</summary>
    private static bool IsDefaultRope(JsonElement rope)
    {
        if (rope.ValueKind != JsonValueKind.Object) return false;
        if (rope.TryGetProperty("sliding_attention", out JsonElement sliding) || rope.TryGetProperty("full_attention", out _))
        {
            bool fullOk = !rope.TryGetProperty("full_attention", out JsonElement full) || full.ValueKind == JsonValueKind.Null;
            return fullOk && (sliding.ValueKind == JsonValueKind.Undefined || sliding.ValueKind == JsonValueKind.Null || IsDefaultRope(sliding));
        }
        return !rope.TryGetProperty("rope_type", out JsonElement type) || type.ValueKind != JsonValueKind.String
            || string.Equals(type.GetString(), "default", StringComparison.Ordinal);
    }

    /// <summary>The RoPE base: <c>rope_parameters.rope_theta</c> (flat, or under <c>sliding_attention</c>) when present, else the top-level
    /// <c>rope_theta</c>, else the reference default of 1e6.</summary>
    private static double ReadRopeTheta(JsonElement root, HfConfigFields f)
    {
        if (Has(root, "rope_parameters") && root.GetProperty("rope_parameters") is { ValueKind: JsonValueKind.Object } rope)
        {
            JsonElement holder = rope.TryGetProperty("sliding_attention", out JsonElement sliding) && sliding.ValueKind == JsonValueKind.Object ? sliding : rope;
            if (holder.TryGetProperty("rope_theta", out JsonElement theta) && theta.ValueKind == JsonValueKind.Number) return theta.GetDouble();
        }
        return f.Double("rope_theta", 1_000_000d);
    }

    private static bool Has(JsonElement root, string name) => root.TryGetProperty(name, out JsonElement value) && value.ValueKind != JsonValueKind.Null;

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new HartsyInferenceException($"Ergo config: {message}");
    }
}
