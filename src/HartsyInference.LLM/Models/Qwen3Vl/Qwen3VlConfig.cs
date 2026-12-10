using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>A HuggingFace Qwen3-VL dense config (<c>qwen3_vl</c>): a Qwen3 text decoder with interleaved M-RoPE that takes the
/// vision tower's merged tokens at its placeholder rows and its deepstack features on the first decoder layers.</summary>
/// <remarks>Only the text side and the token ids are read here; the vision tower reads its own <c>vision_config</c>. The MoE
/// release (<c>qwen3_vl_moe</c>) is refused by name.</remarks>
public sealed record Qwen3VlConfig
{
    public const string ModelType = "qwen3_vl";

    /// <summary>The text decoder.</summary>
    public required TransformerConfig Text { get; init; }

    /// <summary>The per-axis section widths of the M-RoPE over the rotary pairs (<c>[24, 20, 20]</c>: temporal, height, width).</summary>
    public required IReadOnlyList<int> MropeSection { get; init; }

    /// <summary>True for Qwen3-VL's interleaved pair layout (<c>apply_interleaved_mrope</c>); false for sectioned.</summary>
    public required bool MropeInterleaved { get; init; }

    /// <summary>How many leading decoder layers receive a deepstack feature (<c>len(vision_config.deepstack_visual_indexes)</c>).</summary>
    public required int DeepstackLayers { get; init; }

    public required int ImageTokenId { get; init; }

    public required int VideoTokenId { get; init; }

    public required int VisionStartTokenId { get; init; }

    public required int VisionEndTokenId { get; init; }

    /// <summary>Reads a parsed Qwen3-VL <c>config.json</c>.</summary>
    /// <exception cref="HartsyInferenceException">The model type is not <c>qwen3_vl</c>, or a required field is missing.</exception>
    public static Qwen3VlConfig FromJson(JsonElement root)
    {
        HfConfigFields top = new(root, "config", "Qwen3-VL");
        string? modelType = top.OptionalString("model_type");
        if (!string.Equals(modelType, ModelType, StringComparison.Ordinal))
            throw new HartsyInferenceException($"Qwen3VlConfig: config.model_type is '{modelType}', not '{ModelType}'.");

        HfConfigFields text = top.Object("text_config");
        HfConfigFields vision = top.Object("vision_config");
        // transformers 4.x writes the M-RoPE fields under rope_scaling; 5.x moves them (and rope_theta) to rope_parameters.
        JsonElement textElement = root.GetProperty("text_config");
        HfConfigFields rope = text.Object(HasObject(textElement, "rope_scaling") ? "rope_scaling" : "rope_parameters");
        int hiddenSize = text.Int("hidden_size");
        int numHeads = text.Int("num_attention_heads");
        // transformers ties the head by get_text_config().tie_word_embeddings; Qwen3VLTextConfig defaults it to false (4.57.1, checked) and
        // ignores the top-level flag.
        bool tied = text.Bool("tie_word_embeddings", false);
        TransformerConfig textConfig = new()
        {
            HiddenSize = hiddenSize,
            NumLayers = text.Int("num_hidden_layers"),
            NumHeads = numHeads,
            NumKvHeads = text.Int("num_key_value_heads", numHeads),
            HeadDim = text.Int("head_dim", hiddenSize / numHeads),
            IntermediateSize = text.Int("intermediate_size"),
            VocabSize = text.Int("vocab_size"),
            MaxPositionEmbeddings = text.Int("max_position_embeddings", 32_768),
            RopeTheta = (float)text.Double("rope_theta", rope.Double("rope_theta", 5_000_000d)),
            RmsNormEps = (float)text.Double("rms_norm_eps", 1e-6d),
            AttentionBias = text.Bool("attention_bias", false),
            TieWordEmbeddings = tied,
            // Per-head Q/K RMSNorm is part of the architecture (every text attention layer registers q_norm/k_norm).
            QkNorm = true,
        };
        return new Qwen3VlConfig
        {
            Text = textConfig,
            MropeSection = rope.Ints("mrope_section"),
            MropeInterleaved = rope.Bool("mrope_interleaved", false),
            DeepstackLayers = vision.Ints("deepstack_visual_indexes").Length,
            ImageTokenId = top.Int("image_token_id"),
            VideoTokenId = top.Int("video_token_id"),
            VisionStartTokenId = top.Int("vision_start_token_id"),
            VisionEndTokenId = top.Int("vision_end_token_id"),
        };
    }

    /// <summary>Reads <c>config.json</c> from a file.</summary>
    public static Qwen3VlConfig FromFile(string path)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return FromJson(document.RootElement);
    }

    private static bool HasObject(JsonElement element, string name) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Object;
}
