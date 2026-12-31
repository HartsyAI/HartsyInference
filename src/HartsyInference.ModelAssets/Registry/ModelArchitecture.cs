namespace HartsyInference.ModelAssets.Registry;

/// <summary>Diffusion model architecture families that <see cref="ModelArchitectureDetector"/> can recognize from a checkpoint's tensor-key layout. This is intentionally a coarse family identifier (it does not distinguish, say, Flux dev from Flux schnell) — its job is to pick the right pipeline constructor / checkpoint converter, not to capture every variant.</summary>
public enum ModelArchitecture
{
    /// <summary>Could not be matched to a known family.</summary>
    Unknown = 0,

    /// <summary>Stable Diffusion 1.x (LDM single-file: <c>cond_stage_model.</c> + <c>model.diffusion_model.</c>).</summary>
    StableDiffusion15,

    /// <summary>SDXL base (dual CLIP: <c>conditioner.embedders.0/1</c> + ADM <c>label_emb</c>).</summary>
    Sdxl,

    /// <summary>SDXL refiner (single CLIP-G embedder, ADM <c>label_emb</c>, no <c>conditioner.embedders.1</c>).</summary>
    SdxlRefiner,

    /// <summary>Stable Diffusion 3 / 3.5 (MMDiT <c>joint_blocks</c> / <c>text_encoders.*</c>).</summary>
    StableDiffusion3,

    /// <summary>Flux.1 dev/schnell (<c>double_blocks</c> + <c>single_blocks</c>).</summary>
    Flux1,

    /// <summary>LongCat-Image (Flux blocks without a pooled-text or guidance embedder, Qwen2.5-VL context): BFL <c>time_in</c> without <c>vector_in</c>, or diffusers <c>time_embed</c>.</summary>
    LongCatImage,

    /// <summary>Flux.2 (single-stream modulation keys, e.g. <c>double_stream_modulation_img</c>).</summary>
    Flux2,

    /// <summary>FLUX.3 Klein (per-mode <c>content_mode_blocks</c> + joint <c>single_stream_modulations</c>).</summary>
    Flux3,

    /// <summary>AuraFlow (<c>double_layers</c> / <c>single_layers</c>).</summary>
    AuraFlow,

    /// <summary>Chroma (Flux-lineage, distilled, radiance/nerf keys).</summary>
    Chroma,

    /// <summary>MiniMax-H3 joint audio/video DiT (paired video/audio patch projections).</summary>
    MiniMaxH3,

    /// <summary>MiniMax-H3-Image: the same DiT without audio, with stacked output heads and a 2D image VAE. Kept apart
    /// from <see cref="MiniMaxH3"/> so callers never re-inspect the file to tell the two apart.</summary>
    MiniMaxH3Image,

    /// <summary>Qwen-Image 2.1 single-stream DiT (shared modulation + zero-centered text norm). A different
    /// architecture from Qwen-Image v1, which has no rule here and is selected by catalog id.</summary>
    QwenImage21,

    /// <summary>MOSS-Image single-stream DiT (one <c>shared_block_modulation</c> for every joint block, fused
    /// <c>proj.ffn_up_gate</c> SiTU-GLU feed-forwards, <c>video_head_modulation</c> output head).</summary>
    MossImage,

    /// <summary>Ovis-Image (AIDC-AI): the Flux.1 double/single block layout with gated (SwiGLU) MLPs
    /// (<c>img_mlp.gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>) and an RMSNorm over the text features
    /// (<c>txt_norm</c>), and no pooled-vector or guidance embedder.</summary>
    OvisImage,

    /// <summary>Z-Image NextDiT (<c>noise_refiner</c> + <c>context_refiner</c> stacks). Turbo, Base and their
    /// fine-tunes such as NitroFusion2 share this layout; the variant is chosen by the recipe, not here.</summary>
    ZImage,

    /// <summary>Ming-Image S3-DiT (Z-Image layout). Identified by the safetensors <c>config</c> metadata
    /// (<c>transformer.image_model = ming_image</c>) or the transformer folder's capability <c>config.json</c>, never by tensor
    /// names. Both capabilities and both releases share it; the package resolver picks capability and release.</summary>
    MingImage,

    /// <summary>ByteDance DreamLite2 Base and Mobile hybrid image transformers.</summary>
    DreamLite2,
}
