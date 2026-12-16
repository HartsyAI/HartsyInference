using System.Text.Json;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.LLM.Transformer;

/// <summary>Reads a Hugging Face Nanbeige <c>config.json</c> into a <see cref="TransformerConfig"/>. Nanbeige's layers are plain Llama layers (no QK norm, no bias, no rope scaling) but the stack runs
/// <see cref="TransformerConfig.LoopCount"/> times per token over the same weights, so the config carries the loop count and a file that asks for anything else the reader does not implement is refused by name.</summary>
public static class NanbeigeHfConfigReader
{
    /// <summary>The <c>model_type</c> of a Nanbeige checkpoint.</summary>
    public const string ModelType = "nanbeige";

    /// <summary>How many times the layer stack runs: <c>len(loop_loss_weights) + 1</c> when that list is non-empty, else <c>num_loops</c> (the rule in the checkpoint's own modeling code).</summary>
    public static int ReadLoopCount(JsonElement config)
    {
        if (config.TryGetProperty("loop_loss_weights", out JsonElement weights) && weights.ValueKind == JsonValueKind.Array && weights.GetArrayLength() > 0)
            return weights.GetArrayLength() + 1;
        return new HfConfigFields(config, "config", "Nanbeige").Int("num_loops", 1);
    }

    /// <summary>Builds the config from a parsed <c>config.json</c>.</summary>
    /// <exception cref="HartsyInferenceException">The file is not a Nanbeige config, or sets a feature the engine does not implement for it.</exception>
    public static TransformerConfig FromHuggingFace(JsonElement config)
    {
        HfConfigFields r = new(config, "config", "Nanbeige");
        string? modelType = r.OptionalString("model_type");
        if (!string.Equals(modelType, ModelType, StringComparison.Ordinal))
            throw new HartsyInferenceException($"NanbeigeHfConfigReader: config.model_type is '{modelType}', not '{ModelType}'.");

        string? activation = r.OptionalString("hidden_act");
        if (activation is not null && !string.Equals(activation, "silu", StringComparison.Ordinal))
            throw new HartsyInferenceException($"Nanbeige config: hidden_act '{activation}' is not implemented (silu only).");
        if (r.Int("pretraining_tp", 1) != 1)
            throw new HartsyInferenceException("Nanbeige config: pretraining_tp above 1 is not implemented.");
        if (config.TryGetProperty("rope_scaling", out JsonElement scaling) && scaling.ValueKind != JsonValueKind.Null)
            throw new HartsyInferenceException("Nanbeige config: rope_scaling is not implemented (the released checkpoints set none).");
        int loops = ReadLoopCount(config);
        if (loops < 1) throw new HartsyInferenceException($"Nanbeige config: the loop count is {loops}; it must be at least 1.");

        int hiddenSize = r.Int("hidden_size");
        int numHeads = r.Int("num_attention_heads");
        return new TransformerConfig
        {
            HiddenSize = hiddenSize,
            NumLayers = r.Int("num_hidden_layers"),
            NumHeads = numHeads,
            NumKvHeads = r.Int("num_key_value_heads", numHeads),
            HeadDim = r.Int("head_dim", hiddenSize / numHeads),
            IntermediateSize = r.Int("intermediate_size"),
            VocabSize = r.Int("vocab_size"),
            MaxPositionEmbeddings = r.Int("max_position_embeddings", 32_768),
            RopeTheta = (float)r.Double("rope_theta", 10_000d),
            RmsNormEps = (float)r.Double("rms_norm_eps", 1e-6d),
            AttentionBias = r.Bool("attention_bias", false),
            TieWordEmbeddings = r.Bool("tie_word_embeddings", false),
            QkNorm = false,
            LoopCount = loops,
            SkipLoopFinalNorm = loops > 1 && r.Bool("skip_loop_final_norm", false),
        };
    }
}
