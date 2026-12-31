using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Registry;

/// <summary>Detects the <see cref="ModelArchitecture"/> of a checkpoint by inspecting its tensor-key layout. The per-model <c>*CheckpointConverter</c> classes each key off a distinctive prefix set; this consolidates those signatures into one ordered dispatch table so a factory / loader can route to the right pipeline without each caller re-deriving the heuristic.
///
/// <para>Rules are evaluated <b>most-specific first</b> — e.g. SDXL base (which has <c>conditioner.embedders.1</c>) must be tested before the SDXL refiner rule (which only requires embedder 0), and SD3 (MMDiT) before the generic LDM rules. A checkpoint that matches nothing returns <see cref="ModelArchitecture.Unknown"/>.</para></summary>
public static class ModelArchitectureDetector
{
    private delegate bool Signature(KeySet keys);

    /// <summary>Ordered (architecture, predicate) rules. First match wins.</summary>
    private static readonly (ModelArchitecture Arch, Signature Match)[] Rules =
    [
        (ModelArchitecture.DreamLite2, k => k.HasPair("dl2_patch_embed.", "dl2_down_blocks_L0.")
            && k.HasPair("transformer_blocks.", "dl2_unpatch.")),

        // ── MiniMax-H3 joint audio/video DiT ─────────────────────────────
        // Published component files are bare; bundled community repacks may add either diffusion wrapper.
        (ModelArchitecture.MiniMaxH3, k =>
            k.HasPair("video_patch_proj.", "audio_patch_proj.")
            || k.HasPair("diffusion_model.video_patch_proj.", "diffusion_model.audio_patch_proj.")
            || k.HasPair("model.diffusion_model.video_patch_proj.",
                "model.diffusion_model.audio_patch_proj.")),
        // The image build is the same DiT without the audio projection; the video rule above needs audio, so the
        // two never overlap.
        (ModelArchitecture.MiniMaxH3Image, k =>
            IsMiniMaxH3Image(k, string.Empty)
            || IsMiniMaxH3Image(k, "diffusion_model.")
            || IsMiniMaxH3Image(k, "model.diffusion_model.")),

        // ── SDXL family (LDM single-file) ────────────────────────────────
        // Base has both CLIP embedders; refiner has only embedder 0 + ADM label_emb.
        (ModelArchitecture.Sdxl, k =>
            k.HasPrefix("model.diffusion_model.") &&
            k.HasPrefix("conditioner.embedders.1.")),
        (ModelArchitecture.SdxlRefiner, k =>
            k.HasPrefix("model.diffusion_model.") &&
            k.HasPrefix("conditioner.embedders.0.") &&
            k.HasPrefix("model.diffusion_model.label_emb.") &&
            !k.HasPrefix("conditioner.embedders.1.")),

        // ── SD3 / 3.5 (MMDiT) ────────────────────────────────────────────
        // The Stability wrapper is optional: every published SD3/SD3.5 GGUF ships the MMDiT bare, and requiring
        // the prefix left those files Unknown, so they never reached the SD3 recipe at all.
        (ModelArchitecture.StableDiffusion3, k =>
            k.HasPrefix("text_encoders.clip_g.") ||
            k.HasPrefixAfterOptional("model.diffusion_model.", "joint_blocks.") ||
            k.HasPrefixAfterOptional("model.diffusion_model.", "x_embedder.proj.")),

        // ── SD1.5 (LDM single-file) ──────────────────────────────────────
        (ModelArchitecture.StableDiffusion15, k =>
            k.HasPrefix("model.diffusion_model.") &&
            k.HasPrefix("cond_stage_model.transformer.")),

        // ── FLUX.3 (per-mode blocks; shares single_blocks naming with Flux.1 but has no double_blocks) ─
        (ModelArchitecture.Flux3, k =>
            CheckpointConverters.Flux3CheckpointConverter.MatchesByKeys(k.Keys)),

        // ── MOSS-Image (one shared block modulation; ERNIE-Image's shared adaLN uses other names) ─
        (ModelArchitecture.MossImage, k =>
            CheckpointConverters.MossImageCheckpointConverter.MatchesByKeys(k.Keys)),

        // ── Ovis-Image before Flux.1: the same double/single layout, told apart by gated MLPs and the text norm ─
        (ModelArchitecture.OvisImage, k =>
            k.HasPrefixAfterOptional("model.diffusion_model.", "double_blocks.0.img_mlp.gate_proj.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "txt_norm.")),

        // ── Flux.2 before Flux.1 (Flux.2 modulation keys are distinctive) ─
        (ModelArchitecture.Flux2, k =>
            k.HasPrefixAfterOptional("model.diffusion_model.", "double_stream_modulation_img.")),

        // ── Flux.1 (double + single streams) ─────────────────────────────
        (ModelArchitecture.Flux1, k =>
            k.HasPrefixAfterOptional("model.diffusion_model.", "double_blocks.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "single_blocks.")),

        // ── Chroma (Flux-lineage with radiance/nerf heads) ───────────────
        (ModelArchitecture.Chroma, k =>
            k.HasPrefixAfterOptional("model.diffusion_model.", "nerf_") ||
            k.HasPrefixAfterOptional("model.diffusion_model.", "img_in_patch.")),

        // ── Qwen-Image 2.1 ───────────────────────────────────────────────
        // ComfyUI's own signature (model_detection.py). Qwen-Image v1 has no rule here, but if one is ever added
        // it must come AFTER this: v1 satisfies "has transformer_blocks" too, and only 2.1 has a shared
        // `modulation.1` alongside a zero-centered `txt_in.text_norm`.
        (ModelArchitecture.QwenImage21, k =>
            CheckpointConverters.QwenImage21CheckpointConverter.MatchesByKeys(k.Keys)),

        // ── AuraFlow ─────────────────────────────────────────────────────
        (ModelArchitecture.AuraFlow, k =>
            k.HasPrefixAfterOptional("model.", "double_layers.") &&
            k.HasPrefixAfterOptional("model.", "single_layers.")),

        // ── Z-Image (NextDiT) ────────────────────────────────────────────
        // The refiner stacks alone are shared with Lumina-Image-2.0 (NextDiT) and Zeta-Chroma (which adds a dec_net
        // head). Z-Image's own markers are its learned padding tokens and its t_embedder MLP, which Lumina replaces
        // with time_caption_embed.*.
        (ModelArchitecture.ZImage, k =>
            k.HasPrefixAfterOptional("model.diffusion_model.", "noise_refiner.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "context_refiner.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "cap_pad_token") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "t_embedder.mlp.0.weight") &&
            !k.HasPrefixAfterOptional("model.diffusion_model.", "dec_net.")),
    ];

    /// <summary>Detects the architecture from a set of tensor keys.</summary>
    public static ModelArchitecture Detect(IEnumerable<string> tensorKeys) => DetectRules(new KeySet(tensorKeys));

    private static ModelArchitecture DetectRules(KeySet keys)
    {
        foreach ((ModelArchitecture arch, Signature match) in Rules)
        {
            if (match(keys))
            {
                Logs.Debug($"ModelArchitectureDetector: matched {arch}.");
                return arch;
            }
        }

        Logs.Debug("ModelArchitectureDetector: no rule matched; returning Unknown.");
        return ModelArchitecture.Unknown;
    }

    /// <summary>Detects the architecture from already-loaded weights.</summary>
    public static ModelArchitecture Detect(IReadOnlyDictionary<string, Tensor> weights) =>
        Detect(weights.Keys);

    /// <summary>Detects the architecture from a checkpoint file by reading only its header, in either container. For a diffusers-layout directory or multi-shard checkpoint, pass the representative file resolved by <see cref="ModelLayoutResolver"/>.</summary>
    /// <remarks>This opened every file as safetensors, so a GGUF checkpoint could not be identified at all: the header
    /// parse failed with "Invalid safetensors header length" and the user was told their file was malformed. It was
    /// reachable only by naming the family explicitly, which defeats the point of detection.
    /// <para>A shard its folder's index names is judged by the index's whole key set rather than its own header: one
    /// shard holds whatever the exporter happened to put in it, and a signature whose tensors straddle shards (MOSS-Image's
    /// block modulation and output head) would otherwise depend on which shard was picked.</para></remarks>
    public static ModelArchitecture DetectFromFile(string checkpointPath)
    {
        IReadOnlyCollection<string>? indexed = HfCheckpointDirectory.IndexedTensorNames(checkpointPath);
        CheckpointHeader? header = indexed is null ? CheckpointHeader.Read(checkpointPath) : null;
        KeySet keys = new KeySet(indexed ?? header!.Descriptors.Keys);
        if (header is not null && IsLongCatImage(keys, header.Descriptors))
        {
            Logs.Debug("ModelArchitectureDetector: matched LongCatImage by layout and text width.");
            return ModelArchitecture.LongCatImage;
        }
        if (IsMingImage(keys, checkpointPath))
        {
            Logs.Debug("ModelArchitectureDetector: matched MingImage by identity and layout.");
            return ModelArchitecture.MingImage;
        }
        return DetectRules(keys);
    }

    /// <summary>Width of LongCat-Image's text features: Qwen2.5-VL-7B's hidden size, the input width of its context embedder.</summary>
    private const int LongCatTextWidth = 3584;

    /// <summary>LongCat-Image is Flux blocks with no pooled-text or guidance embedder, which names no key of its own: several other
    /// families share those key sets (HunyuanImage 2.1's BFL layout; Bria 3.2 and FIBO's diffusers <c>time_embed</c>). So it is told only
    /// from a header that gives the text-input width, 3584, together with the layout, and never from key names alone.</summary>
    /// <remarks>BFL: <c>double_blocks</c>, <c>single_blocks</c> and <c>time_in</c> with <c>txt_in.weight</c> 3584 wide and none of
    /// <c>vector_in</c>, <c>guidance_in</c>, <c>distilled_guidance_layer</c>, <c>txt_norm</c> (Ovis-Image), <c>byt5_in</c> or a token
    /// refiner (HunyuanImage). diffusers: <c>transformer_blocks</c>, <c>single_transformer_blocks</c>, <c>time_embed</c> without
    /// <c>time_text_embed</c>, <c>context_embedder.weight</c> 3584 wide.</remarks>
    private static bool IsLongCatImage(KeySet keys, IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        bool bfl = keys.HasPrefixAfterOptional("model.diffusion_model.", "double_blocks.")
            && keys.HasPrefixAfterOptional("model.diffusion_model.", "single_blocks.")
            && keys.HasPrefixAfterOptional("model.diffusion_model.", "time_in.")
            && !keys.HasPrefixAfterOptional("model.diffusion_model.", "vector_in.")
            && !keys.HasPrefixAfterOptional("model.diffusion_model.", "guidance_in.")
            && !keys.HasPrefixAfterOptional("model.diffusion_model.", "distilled_guidance_layer.")
            && !keys.HasPrefixAfterOptional("model.diffusion_model.", "txt_norm.")
            && !keys.HasPrefixAfterOptional("model.diffusion_model.", "byt5_in.")
            && !keys.HasPrefixAfterOptional("model.diffusion_model.", "txt_in.individual_token_refiner.");
        bool diffusers = keys.HasPrefix("transformer_blocks.") && keys.HasPrefix("single_transformer_blocks.")
            && keys.HasPrefix("time_embed.timestep_embedder.") && !keys.HasPrefix("time_text_embed.");
        if (!bfl && !diffusers)
        {
            return false;
        }
        string[] inputs = bfl ? ["txt_in.weight", "model.diffusion_model.txt_in.weight"] : ["context_embedder.weight"];
        foreach (string name in inputs)
        {
            if (descriptors.TryGetValue(name, out SafeTensorDescriptor? descriptor))
            {
                return descriptor.Shape.Rank == 2 && descriptor.Shape[1] == LongCatTextWidth;
            }
        }
        return false;
    }

    /// <summary>Ming-Image identity is positive and metadata-based, never a tensor-name guess: the single file's safetensors
    /// <c>config</c> metadata names <c>transformer.image_model = ming_image</c> (every Comfy-Org Ming DiT carries it, bf16 and int8,
    /// Design and Design-Layer; no Z-Image, Turbo, Lumina-2, NewBie or Zeta-Chroma file does), or the transformer folder's
    /// <c>config.json</c> declares the capability fields (the inclusionAI diffusers layout). Both must sit on the Z-Image DiT layout,
    /// without a <c>dec_net</c> head. The <c>comfy_attention</c> tensors are a quantiser artifact and play no part.</summary>
    private static bool IsMingImage(KeySet keys, string checkpointPath)
    {
        bool layout = keys.HasPrefixAfterOptional("model.diffusion_model.", "noise_refiner.")
            && keys.HasPrefixAfterOptional("model.diffusion_model.", "context_refiner.")
            && keys.HasPrefixAfterOptional("model.diffusion_model.", "t_embedder.mlp.0.weight")
            && !keys.HasPrefixAfterOptional("model.diffusion_model.", "dec_net.");
        if (!layout)
        {
            return false;
        }
        return IsMingImageConfigMetadata(ReadMetadataOrEmpty(checkpointPath)) || IsMingImageTransformerFolder(checkpointPath);
    }

    /// <summary>The safetensors <c>config</c> metadata names the Ming-Image transformer.</summary>
    internal static bool IsMingImageConfigMetadata(IReadOnlyDictionary<string, string> metadata)
    {
        if (!metadata.TryGetValue("config", out string? json) || string.IsNullOrWhiteSpace(json))
        {
            return false;
        }
        try
        {
            using JsonDocument document = JsonDocument.Parse(json);
            return document.RootElement.ValueKind == JsonValueKind.Object
                && document.RootElement.TryGetProperty("transformer", out JsonElement transformer)
                && transformer.ValueKind == JsonValueKind.Object
                && transformer.TryGetProperty("image_model", out JsonElement model)
                && model.ValueKind == JsonValueKind.String
                && model.GetString() == "ming_image";
        }
        catch (JsonException)
        {
            return false;
        }
    }

    /// <summary>The file sits in a <c>transformer/</c> folder whose <c>config.json</c> declares both capability fields.</summary>
    private static bool IsMingImageTransformerFolder(string checkpointPath)
    {
        string? folder = Path.GetDirectoryName(Path.GetFullPath(checkpointPath));
        if (folder is null || !string.Equals(Path.GetFileName(folder), "transformer", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }
        string config = Path.Combine(folder, "config.json");
        if (!File.Exists(config))
        {
            return false;
        }
        try
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(config));
            return document.RootElement.ValueKind == JsonValueKind.Object
                && document.RootElement.TryGetProperty("alignment_padding_mode", out _)
                && document.RootElement.TryGetProperty("multi_frame_output", out _);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            return false;
        }
    }

    private static IReadOnlyDictionary<string, string> ReadMetadataOrEmpty(string checkpointPath)
    {
        try
        {
            return CheckpointHeader.Read(checkpointPath).Metadata;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or JsonException
            or ArgumentException or InvalidOperationException or HartsyInferenceException)
        {
            return new Dictionary<string, string>(StringComparer.Ordinal);
        }
    }

    /// <summary>H3 image signature: video and condition projections present, audio projection absent.</summary>
    private static bool IsMiniMaxH3Image(KeySet k, string wrap) =>
        k.HasPrefix(wrap + "video_patch_proj.") && k.HasPrefix(wrap + "condition_proj.")
        && !k.HasPrefix(wrap + "audio_patch_proj.");

    /// <summary>Lightweight prefix-membership probe over a checkpoint's key set. Sorted once so prefix hits are a single binary search rather than a full scan per query.</summary>
    private sealed class KeySet
    {
        private readonly string[] _sorted;

        public KeySet(IEnumerable<string> keys)
        {
            _sorted = keys.ToArray();
            Array.Sort(_sorted, StringComparer.Ordinal);
        }

        /// <summary>True if any key starts with <paramref name="prefix"/>.</summary>
        public bool HasPrefix(string prefix)
        {
            int idx = Array.BinarySearch(_sorted, prefix, StringComparer.Ordinal);
            if (idx >= 0) return true;
            int insert = ~idx;
            return insert < _sorted.Length && _sorted[insert].StartsWith(prefix, StringComparison.Ordinal);
        }

        /// <summary>True if any key starts with <paramref name="inner"/>, with or without the <paramref name="optionalOuter"/> wrapper (handles BFL <c>model.diffusion_model.</c> prefixing).</summary>
        public bool HasPrefixAfterOptional(string optionalOuter, string inner) =>
            HasPrefix(inner) || HasPrefix(optionalOuter + inner);

        public bool HasPair(string first, string second) => HasPrefix(first) && HasPrefix(second);

        /// <summary>The raw keys, for a rule that needs exact membership rather than a prefix probe.</summary>
        public IReadOnlyCollection<string> Keys => _sorted;
    }
}
