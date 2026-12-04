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
        // ── Ming-Image (before Z-Image: it has Z-Image's layout and, in int8 builds, the Z-Image-less comfy_attention.config
        // tensors; a Design-Layer file also carries the learned pad tokens, so the pads alone would send it to Z-Image) ──
        (ModelArchitecture.MingImage, k =>
            k.HasPrefixAfterOptional("model.diffusion_model.", "noise_refiner.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "context_refiner.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "t_embedder.mlp.0.weight") &&
            k.Keys.Any(key => key.EndsWith("attention.comfy_attention.config", StringComparison.Ordinal))),

        (ModelArchitecture.ZImage, k =>
            k.HasPrefixAfterOptional("model.diffusion_model.", "noise_refiner.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "context_refiner.") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "cap_pad_token") &&
            k.HasPrefixAfterOptional("model.diffusion_model.", "t_embedder.mlp.0.weight") &&
            !k.HasPrefixAfterOptional("model.diffusion_model.", "dec_net.")),
    ];

    /// <summary>Detects the architecture from a set of tensor keys.</summary>
    public static ModelArchitecture Detect(IEnumerable<string> tensorKeys)
    {
        KeySet keys = new KeySet(tensorKeys);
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
    public static ModelArchitecture DetectFromFile(string checkpointPath) =>
        Detect(HfCheckpointDirectory.IndexedTensorNames(checkpointPath) ?? CheckpointHeader.Read(checkpointPath).Descriptors.Keys);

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
