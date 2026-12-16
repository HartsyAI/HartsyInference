using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Recipes.Image;

namespace HartsyInference.Engine;

/// <summary>Central registry of every text-encoder / VAE / shared side-model the per-architecture loaders may fetch on demand: one source of truth for canonical filename, download source, SHA-256, and target folder, so architectures that share a component reuse the same file instead of re-downloading.</summary>
public static class SideModels
{
    // ── Text encoders (folder = "Clip" — same convention as ComfyUI's text_encoders/) ──

    /// <summary>T5-XXL encoder-only fp8 (used by Flux.1 Dev, SD3 with T5, Chroma).</summary>
    public static readonly ModelAsset T5XxlEnconly = new ModelAsset
    {
        Repo = "mcmonkey/google_t5-v1_1-xxl_encoderonly",
        RepoPath = "t5xxl_fp8_e4m3fn.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "t5xxl_enconly.safetensors",
        Role = "text encoder",
        Sha256 = "7d330da4816157540d6bb7838bf63a0f02f573fc48ca4d8de34bb0cbfd514f09"
    };

    /// <summary>Pile-T5-XL — used by AuraFlow. Already bundled inside the AuraFlow checkpoint, so this is a fallback only; AuraFlowLoader doesn't auto-download it.</summary>
    public static readonly ModelAsset PileT5XlAuraFlow = new ModelAsset
    {
        Repo = "fal/AuraFlow-v0.2",
        RepoPath = "text_encoder/model.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "pile_t5xl_auraflow.safetensors",
        Role = "text encoder",
        Sha256 = "0a07449cf1141c0ec86e653c00465f6f0d79c6e58a2c60c8bcf4203d0e4ec4f6"
    };

    /// <summary>Pile-T5-XL SentencePiece tokenizer (32128 vocab, LLaMA-derived — same size as Google T5 v1.1 but
    /// different token-ID assignments). Required for AuraFlow conditioning: the embedded Google-T5 spiece
    /// denoises into a coherent image but not the prompted one (wrong token ids). Canonical EleutherAI source;
    /// byte-identical to the copy fal/AuraFlow-v0.3 ships under tokenizer/tokenizer.model.</summary>
    public static readonly ModelAsset PileT5XlSpiece = new ModelAsset
    {
        Repo = "EleutherAI/pile-t5-xl",
        RepoPath = "spiece.model",
        TargetSubdir = "Tokenizers/T5",
        TargetName = "pile_t5xl_spiece.model",
        Role = "tokenizer",
        Sha256 = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"
    };

    /// <summary>CLIP-L (SD1.5/SDXL/SD3/Flux text encoder).</summary>
    public static readonly ModelAsset ClipL = new ModelAsset
    {
        Repo = "stabilityai/stable-diffusion-xl-base-1.0",
        RepoPath = "text_encoder/model.fp16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "clip_l.safetensors",
        Role = "text encoder",
        Sha256 = "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd"
    };

    /// <summary>CLIP-G (SDXL / SD3 second text encoder).</summary>
    public static readonly ModelAsset ClipG = new ModelAsset
    {
        Repo = "stabilityai/stable-diffusion-xl-base-1.0",
        RepoPath = "text_encoder_2/model.fp16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "clip_g.safetensors",
        Role = "text encoder",
        Sha256 = "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4"
    };

    /// <summary>HiDream long-CLIP-L — standard SDXL CLIP-L architecture with HiDream-specific long-context fine-tuned weights (distinct from plain ClipL); canonical name matches Comfy's local name for file sharing.</summary>
    public static readonly ModelAsset HiDreamClipL = new ModelAsset
    {
        Repo = "Comfy-Org/HiDream-I1_ComfyUI",
        RepoPath = "split_files/text_encoders/clip_l_hidream.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "long_clip_l_hi_dream.safetensors",
        Role = "text encoder",
        Sha256 = "706fdb88e22e18177b207837c02f4b86a652abca0302821f2bfa24ac6aea4f71"
    };

    /// <summary>HiDream long-CLIP-G — standard SDXL CLIP-G architecture with HiDream-tuned weights.</summary>
    public static readonly ModelAsset HiDreamClipG = new ModelAsset
    {
        Repo = "Comfy-Org/HiDream-I1_ComfyUI",
        RepoPath = "split_files/text_encoders/clip_g_hidream.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "long_clip_g_hi_dream.safetensors",
        Role = "text encoder",
        Sha256 = "3771e70e36450e5199f30bad61a53faae85a2e02606974bcda0a6a573c0519d5"
    };

    /// <summary>Llama-3.1-8B-Instruct (fp8 scaled) — HiDream's fourth text encoder, run as a feature extractor harvesting hidden states from every layer; pairs with the embedded Llama-3.1 tokenizer.</summary>
    public static readonly ModelAsset Llama31_8B = new ModelAsset
    {
        Repo = "Comfy-Org/HiDream-I1_ComfyUI",
        RepoPath = "split_files/text_encoders/llama_3.1_8b_instruct_fp8_scaled.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "llama_3.1_8b_instruct_fp8_scaled.safetensors",
        Role = "text encoder",
        Sha256 = "9f86897bbeb933ef4fd06297740edb8dd962c94efcd92b373a11460c33765ea6"
    };

    /// <summary>Qwen2.5-VL-7B (fp8 scaled) — Qwen-Image's text encoder, run as a feature extractor; pairs with the embedded Qwen3 tokenizer (shared base BPE merges).</summary>
    public static readonly ModelAsset Qwen2_5_VL_7B = new ModelAsset
    {
        Repo = "Comfy-Org/Qwen-Image_ComfyUI",
        RepoPath = "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen_2.5_vl_7b.safetensors",
        Role = "text encoder",
        Sha256 = "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4"
    };

    /// <summary>Qwen2.5-VL-3B (fp16) — OmniGen2's text encoder, run as a feature extractor (Comfy-Org repackage naming, this IS the 3B despite the generic filename); shares the Qwen3 tokenizer base BPE.</summary>
    public static readonly ModelAsset Qwen2_5_VL_3B = new ModelAsset
    {
        Repo = "Comfy-Org/Omnigen2_ComfyUI_repackaged",
        RepoPath = "split_files/text_encoders/qwen_2.5_vl_fp16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen_2.5_vl_fp16.safetensors",
        Role = "text encoder",
        Sha256 = "ba05dd266ad6a6aa90f7b2936e4e775d801fb233540585b43933647f8bc4fbc3"
    };

    /// <summary>Gemma-2-2B (fp16) — Lumina-Image-2.0's text encoder (hidden_states[-2] tap); Comfy-Org repackage naming for file sharing.</summary>
    public static readonly ModelAsset Gemma2_2B = new ModelAsset
    {
        Repo = "Comfy-Org/Lumina_Image_2.0_Repackaged",
        RepoPath = "split_files/text_encoders/gemma_2_2b_fp16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "gemma_2_2b_fp16.safetensors",
        Role = "text encoder",
        Sha256 = "29761442862f8d064d3f854bb6fabf4379dcff511a7f6ba9405a00bd0f7e2dbd"
    };

    /// <summary>Qwen3-Embedding-0.6B — ACE-Step 1.5's style + lyric conditioner (1024-d states); hash unpinned (ships hash-less, downloader logs a no-verification warning until pinned).</summary>
    public static readonly ModelAsset Qwen3Embedding06B = new ModelAsset
    {
        Repo = "Qwen/Qwen3-Embedding-0.6B",
        RepoPath = "model.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen3_embedding_0.6b.safetensors",
        Role = "text encoder",
        Sha256 = null
    };

    /// <summary>Qwen3-4B fp8-mixed — shared by Z-Image and Flux.2 Klein 4B (same file, both reuse it once downloaded).</summary>
    public static readonly ModelAsset Qwen3_4B = new ModelAsset
    {
        Repo = "Comfy-Org/z_image_turbo",
        RepoPath = "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen_3_4b.safetensors",
        Role = "text encoder",
        Sha256 = "72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15"
    };

    /// <summary>Qwen3-8B (fp4 mixed): Iris-Z-small's text encoder, and the smallest build of FLUX.2 Klein 9B's and Open Vision Banana 9B's
    /// that <see cref="Qwen3_8B"/> offers.
    /// "fp4 mixed" is 173 nvfp4 groups plus 76 fp8 and 149 BF16 tensors — no FP4-typed tensor, so it needs no FP4 GEMM: the nvfp4 groups dequantize at load like every other ComfyUI nvfp4 checkpoint. The repo's fp8mixed sibling is larger on disk and still 85 nvfp4 groups, so it is not an improvement.</summary>
    public static readonly ModelAsset Qwen3_8B_Fp4Mixed = new ModelAsset
    {
        Repo = "Comfy-Org/flux2-klein-9B",
        RepoPath = "split_files/text_encoders/qwen_3_8b_fp4mixed.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen_3_8b.safetensors",
        Role = "text encoder",
        Sha256 = "bbf16f981d98e16d080c566134814c4e9f6aadd0d0e1383c60bc44ba939d760d"
    };

    /// <summary>Qwen3-8B with every projection in per-tensor FP8 (NVIDIA's ModelOpt build of the official Apache-2.0 <c>Qwen/Qwen3-8B</c>,
    /// ungated): the text encoder of FLUX.2 Klein 9B and Open Vision Banana 9B. Two shards, pinned to one commit. Its
    /// activation and KV-cache scales are for a quantized-activation runtime and are not used (TextEncoderQuantNormalizer).</summary>
    public static readonly SideModelSet Qwen3_8B_Fp8 = SideModelSet.Sharded(
        "nvidia/Qwen3-8B-FP8", "2cebc4c89e25abc17668c81b01dceaf3d8b914d5", "text_encoders", "Qwen3-8B-FP8", "text encoder",
        ("model-00001-of-00002.safetensors", "03c026459da42bd970a6c4de97a14eb11f1d43919385d3e6fed4f184d4fc01af"),
        ("model-00002-of-00002.safetensors", "ced8702ab6910fbef00ace38d8aa756b7511e5863cf48d5aa3e23213c34fe04b"));

    /// <summary>Layer 6's three MLP projections of Qwen3-8B in bf16, cut out of the official <c>Qwen/Qwen3-8B</c> (Apache-2.0, ungated) by
    /// byte range. That MLP writes the massive activation of the first token; in bf16 it keeps that row as the reference has it.</summary>
    public static readonly ModelAsset Qwen3_8B_Layer6MlpBf16 = new ModelAsset
    {
        Repo = "Qwen/Qwen3-8B",
        RepoPath = "model-00001-of-00005.safetensors",
        Revision = "b968826d9c46dd6066d109eabc6255188de91218",
        Tensors =
        [
            "model.layers.6.mlp.gate_proj.weight",
            "model.layers.6.mlp.up_proj.weight",
            "model.layers.6.mlp.down_proj.weight",
        ],
        TargetSubdir = "text_encoders",
        // Its own folder: beside the FP8 shards, a folder-based load of them would take it in by name order.
        TargetName = "Qwen3-8B-Layer6-MLP-BF16/qwen3-8b-layer6-mlp-bf16.safetensors",
        Role = "text encoder",
        Sha256 = "8ab8ae8526710d2f4e1debf956f2b196e6d8ffb785ef6d4f5cedee6b5e191986"
    };

    /// <summary><see cref="Qwen3_8B_Fp8"/> with <see cref="Qwen3_8B_Layer6MlpBf16"/> loaded over it: the same two shards, and layer
    /// 6's MLP in bf16 in place of their FP8 one.</summary>
    public static readonly SideModelSet Qwen3_8B_Fp8Layer6Bf16 = Qwen3_8B_Fp8.WithOverride(Qwen3_8B_Layer6MlpBf16);

    /// <summary>The Qwen3-8B text encoder of FLUX.2 Klein 9B and Open Vision Banana 9B, by the value of
    /// <c>numerics.flux2Qwen8bEncoder</c>: <c>fp8</c> (<see cref="Qwen3_8B_Fp8"/>, the default), <c>fp8-l6bf16</c>
    /// (<see cref="Qwen3_8B_Fp8Layer6Bf16"/>) or <c>fp4mixed</c> (<see cref="Qwen3_8B_Fp4Mixed"/>, which an install that holds
    /// only it keeps).</summary>
    public static readonly SideModelChoice Qwen3_8B = new SideModelChoice
    {
        Name = "Qwen3-8B text encoder",
        Setting = EngineKnobs.Flux2Qwen8bEncoder,
        Builds =
        [
            new SideModelBuild("fp8", Qwen3_8B_Fp8),
            new SideModelBuild("fp8-l6bf16", Qwen3_8B_Fp8Layer6Bf16),
            new SideModelBuild("fp4mixed", SideModelSet.Of(Qwen3_8B_Fp4Mixed)),
        ],
        LegacyValue = "fp4mixed",
        LegacyCost = "Its NVFP4 projections are less precise than FP8 ones, and the prompt features move with them.",
    };

    /// <summary>Every side model that has more than one build.</summary>
    public static readonly IReadOnlyList<SideModelChoice> Choices = [Qwen3_8B];

    /// <summary>Qwen3-VL-8B-Instruct (fp8_scaled) — Ideogram 4's sole text encoder (taps 13 decoder layers, rope θ=5e6); distinct from the base Qwen3-8B Flux.2 Klein uses, saved under Ideogram4/ to sit apart.</summary>
    public static readonly ModelAsset Qwen3VL_8B = new ModelAsset
    {
        Repo = "Comfy-Org/Ideogram-4",
        RepoPath = "text_encoders/qwen3vl_8b_fp8_scaled.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "Ideogram4/qwen3vl_8b_fp8_scaled.safetensors",
        Role = "text encoder",
        Sha256 = "4ba424cf62e51392e4d1a39933e803706f4e823c1065f36aaf149c6453f66bcd"
    };

    /// <summary>Qwen3.5-9B in bf16 (the stock weights MOSS-Image was trained against; Comfy-Org's <c>MOSS-Image</c> repack
    /// ships the same file). Its hidden states match OpenMOSS's reference, where the Q8 GGUF's do not (see MossImageRecipe).</summary>
    public static readonly ModelAsset Qwen35_9BBf16 = new ModelAsset
    {
        Repo = "Comfy-Org/MOSS-Image",
        RepoPath = "text_encoders/qwen3.5_9b_bf16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen35_9b_bf16.safetensors",
        Role = "text encoder",
        Sha256 = "7e6e9f08d598f829cb940e60ac0c698e1f1c27a47daffd7e598cd78c78b4cc53"
    };

    /// <summary>Qwen3.5-9B Q8_0 GGUF (unsloth). Its linear-attention and RMSNorm conventions differ from the HF weights, so
    /// its hidden states diverge from the bf16 model's (rel L2 0.85 against the bf16 reference on MOSS's prompt).</summary>
    public static readonly ModelAsset Qwen35_9B = new ModelAsset
    {
        Repo = "unsloth/Qwen3.5-9B-GGUF",
        RepoPath = "Qwen3.5-9B-Q8_0.gguf",
        TargetSubdir = "text_encoders",
        TargetName = "qwen35_9b_q8_0.gguf",
        Role = "text encoder",
        Sha256 = null
    };

    /// <summary>The Qwen3.5 fast tokenizer (248k byte-level BPE vocabulary, chat special tokens), for a Qwen3.5 text
    /// encoder loaded from safetensors, which carry no tokenizer. Hash is the LFS object id at Qwen/Qwen3.5-9B @c202236235.</summary>
    public static readonly ModelAsset Qwen35Tokenizer = new ModelAsset
    {
        Repo = "Qwen/Qwen3.5-9B",
        RepoPath = "tokenizer.json",
        TargetSubdir = "Tokenizers/Qwen35",
        TargetName = "qwen35_tokenizer.json",
        Role = "tokenizer",
        Sha256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    };

    /// <summary>Qwen3-VL-4B (fp8_scaled) — Krea 2's, Mage-Flow's and FLUX.3 Klein's text encoder (rope θ=5e6); distinct from the base Qwen3-4B Z-Image / Flux.2 Klein 4B use. Flat filename matches SwarmUI's Comfy <c>RequireClipModel("qwen3vl_4b.safetensors")</c> for file reuse.</summary>
    public static readonly ModelAsset Qwen3VL_4B = new ModelAsset
    {
        Repo = "Comfy-Org/Krea-2",
        RepoPath = "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen3vl_4b.safetensors",
        LegacyTargetNames = ["Krea2/qwen3vl_4b_fp8_scaled.safetensors"],
        Role = "text encoder",
        Sha256 = "54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094"
    };

    /// <summary>Mistral 3 Small (fp8) for Flux.2 Dev — MUST be the fp8 variant; the fp4_mixed file dequants with BOS-row activation outliers crushed, producing structured-noise images (was the Flux.2 Dev noise bug).</summary>
    public static readonly ModelAsset MistralSmallFlux2 = new ModelAsset
    {
        Repo = "Comfy-Org/flux2-dev",
        RepoPath = "split_files/text_encoders/mistral_3_small_flux2_fp8.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "mistral_3_small_flux2_fp8.safetensors",
        Role = "text encoder",
        Sha256 = "e3467b7d912a234fb929cdf215dc08efdb011810b44bc21081c4234cc75b370e"
    };

    /// <summary>Qwen2.5-VL-7B text stack for HunyuanImage 2.1 (fp8_scaled).</summary>
    public static readonly ModelAsset Qwen25Vl7BHunyuan = new ModelAsset
    {
        Repo = "Comfy-Org/HunyuanImage_2.1_ComfyUI",
        RepoPath = "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        Role = "text encoder",
        Sha256 = "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4"
    };

    /// <summary>Glyph-ByT5-small (Glyph-SDXL-v2's byte-level T5 encoder, fp16): HunyuanImage 2.1's second text encoder,
    /// run on quoted prompt text only. Hash is the LFS object id at Comfy-Org/Hunyuan-Image-2.1 @78cfe74376.</summary>
    public static readonly ModelAsset ByT5SmallGlyphXl = new ModelAsset
    {
        Repo = "Comfy-Org/Hunyuan-Image-2.1",
        RepoPath = "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors",
        TargetSubdir = "text_encoders",
        Role = "text encoder",
        Sha256 = "516910bb4c9b225370290e40585d1b0e6c8cd3583690f7eec2f7fb593990fb48"
    };

    /// <summary>HunyuanImage 2.1 VAE (32× downscale, 64-channel latent).</summary>
    public static readonly ModelAsset HunyuanImageVae = new ModelAsset
    {
        Repo = "Comfy-Org/HunyuanImage_2.1_ComfyUI",
        RepoPath = "split_files/vae/hunyuan_image_2.1_vae_fp16.safetensors",
        TargetSubdir = "VAE",
        TargetName = "hunyuan_image_2.1_vae_fp16.safetensors",
        Role = "vae",
        Sha256 = "f2ae19863609206196b5e3a86bfd94f67bd3866f5042004e3994f07e3c93b2f9"
    };

    /// <summary>Ministral 3.3B for Ernie Image — HartsyInference has the encoder preset but no Ernie tokenizer yet.</summary>
    public static readonly ModelAsset Ministral_3_3B = new ModelAsset
    {
        Repo = "Comfy-Org/ERNIE-Image",
        RepoPath = "text_encoders/ministral-3-3b.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "ministral-3-3b.safetensors",
        Role = "text encoder",
        Sha256 = "49a750a128863854eac7d85e1a277a7b44bf6ec3646405b84686dfeeca3708ca"
    };

    /// <summary>GPT-OSS-20B (nvfp4) — Microsoft Lens' text encoder (MoE feature extractor, multi-layer tap); name/URL/hash match Comfy-Org/Lens for 13 GB file sharing, engine's NVFP4 codec dequants at load.</summary>
    public static readonly ModelAsset LensGptOss20b = new ModelAsset
    {
        Repo = "Comfy-Org/Lens",
        RepoPath = "text_encoders/gpt_oss_20b_nvfp4.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "gpt_oss_20b_nvfp4.safetensors",
        Role = "text encoder",
        Sha256 = "103d7759c720627e5ffdcb0d885595695085dad4201fa6a522a84d4b86335ca0"
    };

    /// <summary>UMT5-base — ACE-Step v1's style/genre text encoder (768-d hidden states); pairs with the embedded umT5 SentencePiece (256k vocab).</summary>
    public static readonly ModelAsset Umt5Base = new ModelAsset
    {
        Repo = "ACE-Step/ACE-Step-v1-3.5B",
        RepoPath = "umt5-base/model.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "umt5_base.safetensors",
        Role = "text encoder",
        Sha256 = "779cec0d210b2123e21d0a9cd8128f02b4d412627355028965a8be0b241cc3b6"
    };

    /// <summary>umT5-XXL (fp8 e4m3 scaled) — Wan-Video's text encoder; name/URL/hash match Comfy's GetUniMaxT5XXLModel() for file sharing, scale_weight tensors folded at load, pairs with the embedded umT5 SentencePiece (256k vocab, not base-T5 compatible).</summary>
    public static readonly ModelAsset Umt5Xxl = new ModelAsset
    {
        Repo = "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        RepoPath = "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        Role = "text encoder",
        Sha256 = "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"
    };

    /// <summary>LLaVA-Llama-3-8B (fp8 scaled) — HunyuanVideo's primary text encoder (feature extractor, layer −3 through the diffusers prompt template); distinct from HiDream's <see cref="Llama31_8B"/> despite the shared Llama-3.1-8B backbone (different fine-tune). Comfy-Org's standard HunyuanVideo repack.</summary>
    public static readonly ModelAsset LlavaLlama3 = new ModelAsset
    {
        Repo = "Comfy-Org/HunyuanVideo_repackaged",
        RepoPath = "split_files/text_encoders/llava_llama3_fp8_scaled.safetensors",
        TargetSubdir = "text_encoders",
        Role = "text encoder",
        Sha256 = "2f0c3ad255c282cead3f078753af37d19099cafcfc8265bbbd511f133e7af250"
    };

    /// <summary>Gemma-3-12B-it (fp8 scaled) — LTX-2's text encoder when the checkpoint doesn't bundle the text tower; loaded raw (fp8-resident, run with CacheWeightCasts=off for 24 GB cards), Gemma tokenizer is a separate file.</summary>
    public static readonly ModelAsset GemmaLtx2 = new ModelAsset
    {
        Repo = "Comfy-Org/ltx-2",
        RepoPath = "split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "gemma_3_12B_it_fp8_scaled.safetensors",
        Role = "text encoder",
        Sha256 = "60216ce97c01c3a8753c2dfd0a89fc76e16fbe446d1a32ef8f1b528ac8bae466"
    };

    // ── VAEs (folder = "VAE") ──

    /// <summary>Qwen3-0.6B Base — Anima's text encoder; saved as canonical qwen_3_600m.safetensors to match Comfy's GetQwen3_600mModel() filename for file reuse.</summary>
    public static readonly ModelAsset Qwen3_0_6B = new ModelAsset
    {
        Repo = "circlestone-labs/Anima",
        RepoPath = "split_files/text_encoders/qwen_3_06b_base.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen_3_600m.safetensors",
        Role = "text encoder",
        Sha256 = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
    };

    /// <summary>Ovis-Image's text encoder: the Ovis2.5-2B language tower (Qwen3-1.7B, <c>model.*</c> keys; the vision tower and visual tokenizer in the same file are not read). BF16, Apache-2.0, Comfy-Org's split of AIDC-AI/Ovis2.5-2B.</summary>
    public static readonly ModelAsset OvisTextEncoder = new ModelAsset
    {
        Repo = "Comfy-Org/Ovis-Image",
        RepoPath = "split_files/text_encoders/ovis_2.5.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "ovis_2.5.safetensors",
        Role = "text encoder",
        Sha256 = "f453ee5e7a25cb23cf2adf7aae3e5b405f22097cb67f2cfcca029688cb3f740d"
    };

    /// <summary>Flux.1 VAE — shared by Flux.1, Z-Image, and Chroma.</summary>
    public static readonly ModelAsset FluxAe = new ModelAsset
    {
        Repo = "mcmonkey/swarm-vaes",
        RepoPath = "flux_ae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Flux/ae.safetensors",
        Role = "vae",
        Sha256 = "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38"
    };

    /// <summary>Flux.2 VAE (32-channel latent + BatchNorm stats) — distinct from Flux.1's ae, shared by Flux.2 and Ideogram 4; name/URL/hash match SwarmUI core's flux2-vae for cross-backend reuse.</summary>
    public static readonly ModelAsset Flux2Vae = new ModelAsset
    {
        Repo = "Comfy-Org/flux2-dev",
        RepoPath = "split_files/vae/flux2-vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Flux/flux2-vae.safetensors",
        Role = "vae",
        Sha256 = "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5"
    };

    /// <summary>Qwen3-VL-4B text encoder (bf16) for Fibo 2.0, from the Comfy-Org Fibo-2.0 repo. Sha256 is the Hugging Face LFS object id of the repo file. Fibo 2.0 weights are CC-BY-NC-4.0 (non-commercial).</summary>
    public static readonly ModelAsset Fibo2Qwen3VL4B = new ModelAsset
    {
        Repo = "Comfy-Org/Fibo-2.0",
        RepoPath = "text_encoders/qwen3vl_4b_bf16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "fibo2/qwen3vl_4b_bf16.safetensors",
        Role = "text encoder",
        Sha256 = "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34"
    };

    /// <summary>Qwen3-VL-4B text encoder as the Comfy-Org <c>int8_tensorwise</c> + ConvRot 256 build (4.86 GB), the encoder
    /// the int8 Fibo 2.0 transformers pair with. Sha256 is the Hugging Face LFS object id. Fibo 2.0 weights are CC-BY-NC-4.0 (non-commercial).
    /// <para>The target name is its own folder, not <c>fibo2/qwen3vl_4b_int8_convrot.safetensors</c>: a same-named file from another
    /// build (4,450,477,142 B, an int8 vision tower) sat there and satisfied the existence check, so the RMBG 3.0 run loaded it.
    /// The pinned build lands beside it and nothing overwrites the other file.</para></summary>
    public static readonly ModelAsset Fibo2Qwen3VL4BInt8 = new ModelAsset
    {
        Repo = "Comfy-Org/Fibo-2.0",
        RepoPath = "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "fibo2/comfy-org/qwen3vl_4b_int8_convrot.safetensors",
        Role = "text encoder",
        Sha256 = "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c"
    };

    /// <summary>FLUX.2 VAE as shipped in the Comfy-Org Fibo-2.0 repo. Sha256 is the Hugging Face LFS object id; these bytes differ from the
    /// pinned <see cref="Flux2Vae"/> file, so the two do not share a download. Fibo 2.0 weights are CC-BY-NC-4.0 (non-commercial).</summary>
    public static readonly ModelAsset Fibo2Vae = new ModelAsset
    {
        Repo = "Comfy-Org/Fibo-2.0",
        RepoPath = "vae/flux2-vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "fibo2/flux2-vae.safetensors",
        Role = "vae",
        Sha256 = "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"
    };

    /// <summary>Iris-Z-small's empty-prompt conditioning (speridlabs/iris-z, FLUX non-commercial licence): the Qwen3-8B
    /// features of an empty prompt, BF16 <c>[1, 512, 12288]</c>. It sits beside the transformer shards.</summary>
    public static readonly ModelAsset IrisZSmallEmptyPrompt = new ModelAsset
    {
        Repo = "speridlabs/iris-z",
        RepoPath = "Iris-Z-small/empty_prompt.safetensors",
        TargetSubdir = "Stable-Diffusion/IrisZ/Iris-Z-small",
        Role = "conditioning",
        Sha256 = "3e39a39a9444db5b63b376470deeff230f4428945f2cc510a4ef83534ca11925"
    };

    /// <summary>Iris-Z-big's empty-prompt conditioning (speridlabs/iris-z, FLUX non-commercial licence): the
    /// Mistral-Small-3 features of an empty prompt, BF16 <c>[1, 512, 15360]</c>. It sits beside the transformer shards.</summary>
    public static readonly ModelAsset IrisZBigEmptyPrompt = new ModelAsset
    {
        Repo = "speridlabs/iris-z",
        RepoPath = "Iris-Z-big/empty_prompt.safetensors",
        TargetSubdir = "Stable-Diffusion/IrisZ/Iris-Z-big",
        Role = "conditioning",
        Sha256 = "90513ddf7f69e551200f80f7a369ffacf8fde283ca295fd1fd5bb68169e1fb24"
    };

    /// <summary>FLUX.2 VAE with the small decoder (96-192-384-384) that OpenMOSS ships for MOSS-Image: its decoder tensors
    /// are byte-identical to the MOSS-Image folder's <c>vae/</c>. Path and hash match Comfy-Org's <c>MOSS-Image</c> repack.</summary>
    public static readonly ModelAsset Flux2VaeSmall = new ModelAsset
    {
        Repo = "Comfy-Org/MOSS-Image",
        RepoPath = "vae/flux2-vae_small.safetensors",
        TargetSubdir = "VAE",
        TargetName = "flux2-vae_small.safetensors",
        Role = "vae",
        Sha256 = "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b"
    };

    /// <summary>The released Anima reference adapter (v2, rank 64): a LoRA read by the reference path. Its weights are CircleStone
    /// Non-Commercial; Hartsy serves them free of charge.</summary>
    public static readonly ModelAsset AnimaRefAdapterV2 = new ModelAsset
    {
        Repo = "ElectronGirl/anima-ref-adapter",
        RepoPath = "anima_ref_adapter_v2_r64.safetensors",
        TargetSubdir = "Lora",
        Role = "lora",
        Sha256 = "71dda6079e18d354e16e3347bc49a9b710afd9495c378efbb833d30cac9cb81b",
    };

    /// <summary>OneReward's object-removal LoRA for the FLUX.1 Fill transformer, applied by name with <c>--lora</c> (ComfyUI's
    /// OneReward workflow loads it model-only at strength 1 on the OneReward transformer). CC-BY-NC-4.0. Hash is the LFS object
    /// id at Comfy-Org/OneReward @77a4042ca2.</summary>
    public static readonly ModelAsset OneRewardObjectRemovalLora = new ModelAsset
    {
        Repo = "Comfy-Org/OneReward",
        RepoPath = "split_files/loras/flux.1-fill-dev-object-removal-lora.safetensors",
        TargetSubdir = "Lora",
        Role = "lora",
        Sha256 = "63b3f284682ffe65eff22473179b48db107b0d1ff8f2b0a03c6dd2c8f21e8451",
    };

    /// <summary>Qwen-Image VAE — 16-channel autoencoder used by Anima, Krea 2 and Qwen Image; path and hash match SwarmUI's <c>qwen-image-vae</c> registration (<c>VAE/QwenImage/</c>) for file reuse.</summary>
    public static readonly ModelAsset QwenImageVae = new ModelAsset
    {
        Repo = "Comfy-Org/Qwen-Image_ComfyUI",
        RepoPath = "split_files/vae/qwen_image_vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "QwenImage/qwen_image_vae.safetensors",
        Role = "vae",
        Sha256 = "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"
    };

    /// <summary>Qwen-Image-Layered's VAE (Comfy-Org repack of Qwen/Qwen-Image-Layered, Apache-2.0): the Qwen-Image VAE with four-channel
    /// (RGBA) encoder input and decoder output. It is not interchangeable with <see cref="QwenImageVae"/>, whose head is RGB.</summary>
    public static readonly ModelAsset QwenImageLayeredVae = new ModelAsset
    {
        Repo = "Comfy-Org/Qwen-Image-Layered",
        RepoPath = "split_files/vae/qwen_image_layered_vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "QwenImage/qwen_image_layered_vae.safetensors",
        Role = "vae",
        Sha256 = "c5320595fc61859ccdd0282184208f7b781c983b8ce4c6bc3e7723a807d3d28d"
    };

    /// <summary>Qwen3-VL-8B (int8_convrot) as repackaged for Qwen-Image 2.1, and byte for byte the encoder in Ideogram 4.6 dev's ComfyUI release. The exact file SwarmUI core downloads
    /// for its ComfyUI backend (<c>GetQwenImage21TextEncoder</c>), so the two backends share one 8.6 GB copy
    /// instead of holding 8.6 + 16.4 GB of the same encoder. Distinct from <see cref="Qwen3VL_8B"/>, Ideogram 4's
    /// fp8_scaled copy: 2.1 conditions on the last decoder layer with <b>no final norm</b>, a tap where weight
    /// error is not re-normalized away, and int8_convrot's per-row scale plus Hadamard rotation is far tighter
    /// there than per-tensor fp8. Unlike Comfy-Org's LTX-2.5 int8 encoder this one also quantizes
    /// <c>embed_tokens</c> — see <c>LlamaStyleEncoder.MaterializeEmbedding</c>.</summary>
    public static readonly ModelAsset Qwen3VL_8B_QwenImage21 = new ModelAsset
    {
        Repo = "Comfy-Org/Qwen-Image-2.1",
        RepoPath = "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "qwen3vl_8b_int8_convrot.safetensors",
        Role = "text encoder",
        Sha256 = "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f"
    };

    /// <summary>Qwen-Image 2.1 VAE — the Wan 2.2 architecture at 64 channels / 16x spatial / patch 1, and the only
    /// VAE in the catalogue that emits FOUR channels: its alpha is a model output, not a matte. Not interchangeable
    /// with <see cref="QwenImageVae"/> (v1, 16-channel).</summary>
    public static readonly ModelAsset QwenImage21Vae = new ModelAsset
    {
        Repo = "Comfy-Org/Qwen-Image-2.1",
        RepoPath = "vae/qwen_image_2.1_vae_bf16.safetensors",
        TargetSubdir = "VAE",
        // Path matches SwarmUI core's CommonModels "qwen-image-2.1-vae" entry so the two backends share one file.
        TargetName = "QwenImage/qwen_image_2.1_vae_bf16.safetensors",
        // alpha.149 wrote it flat in VAE/. Same bytes, same sha — an install that already has it keeps using it
        // rather than re-fetching 675 MB to a path one directory over.
        LegacyTargetNames = ["qwen_image_2.1_vae_bf16.safetensors"],
        Role = "vae",
        Sha256 = "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"
    };

    /// <summary>Mage-Flow VAE — bespoke 128-channel /16 one-step-diffusion codec (MageVAE). Decoder only is used at
    /// inference; the <c>student.*</c> / <c>y_embedder.encoder|bottleneck</c> encoder side is skipped at load. Official
    /// microsoft/Mage-Flow repo ships bf16; no sha pinned yet.</summary>
    public static readonly ModelAsset MageVae = new ModelAsset
    {
        Repo = "microsoft/Mage-Flow",
        RepoPath = "vae/diffusion_pytorch_model.safetensors",
        TargetSubdir = "VAE",
        TargetName = "MageFlow/mage_vae.safetensors",
        Role = "vae",
    };

    /// <summary>SDXL VAE: the standalone stabilityai/sdxl-vae build (fp32, MIT). A checkpoint that omits its own VAE takes this one, as SD3 takes <see cref="Sd35Vae"/>. The fp16-fix build is a different file and is not pinned here.</summary>
    public static readonly ModelAsset SdxlVae = new ModelAsset
    {
        Repo = "stabilityai/sdxl-vae",
        RepoPath = "sdxl_vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "SDXL/sdxl_vae.safetensors",
        Role = "vae",
        Sha256 = "63aeecb90ff7bc1c115395962d3e803571385b61938377bc7089b36e81e92e2e"
    };

    /// <summary>SD3 / SD3.5 VAE — 16-channel autoencoder shared by every SD3.x variant; already diffusers-keyed, so it stages through <see cref="Features.LoaderVaeUtils.LoadFluxVaeF32"/> unchanged. Same mcmonkey/swarm-vaes repo as <see cref="FluxAe"/>, so a SwarmUI install shares the file.</summary>
    public static readonly ModelAsset Sd35Vae = new ModelAsset
    {
        Repo = "mcmonkey/swarm-vaes",
        RepoPath = "sd35_vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "SD3/sd35_vae.safetensors",
        Role = "vae",
        Sha256 = "6ad8546282f0f74d6a1184585f1c9fe6f1509f38f284e7c4f7ed578554209859"
    };

    // ── Diffusion transformers (folder = "Stable-Diffusion" — companion DiT weights) ──

    /// <summary>Ideogram 4's unconditional transformer — the second 9.3B DiT (identical architecture to the conditional one) for the asymmetric-CFG negative pass; auto-resolves the companion, fp8_scaled, saved under Ideogram4/.</summary>
    public static readonly ModelAsset Ideogram4Unconditional = new ModelAsset
    {
        Repo = "Comfy-Org/Ideogram-4",
        RepoPath = "diffusion_models/ideogram4_unconditional_fp8_scaled.safetensors",
        TargetSubdir = "Stable-Diffusion",
        TargetName = "Ideogram4/ideogram4_unconditional_fp8_scaled.safetensors",
        Role = "transformer",
        Sha256 = "9b359007dae162cca7591d00868feea733eb7c56e56e3a214a4d5a9a2a07cd60"
    };

    /// <summary>ACE-Step v1 Music-DCAE (Sana-style mel autoencoder, decode side at inference); saved under VAE/AceStep/ as the audio analog of a VAE.</summary>
    public static readonly ModelAsset AceStepDcae = new ModelAsset
    {
        Repo = "ACE-Step/ACE-Step-v1-3.5B",
        RepoPath = "music_dcae_f8c8/diffusion_pytorch_model.safetensors",
        TargetSubdir = "VAE",
        TargetName = "AceStep/music_dcae_f8c8.safetensors",
        Role = "vae",
        Sha256 = "2b0cb469307ac50659d1880db2a99bae47d0df335cbb36853964662d4b80e8ee"
    };

    /// <summary>ACE-Step v1 ADaMoS HiFi-GAN vocoder (mel → 44.1 kHz waveform).</summary>
    public static readonly ModelAsset AceStepVocoder = new ModelAsset
    {
        Repo = "ACE-Step/ACE-Step-v1-3.5B",
        RepoPath = "music_vocoder/diffusion_pytorch_model.safetensors",
        TargetSubdir = "VAE",
        TargetName = "AceStep/music_vocoder.safetensors",
        Role = "vae",
        Sha256 = "c92c9b46e28ab7b37b777780cf4308ad7ddac869636bb77aa61599358c4bc1c0"
    };

    /// <summary>Wan2.2 VAE — 48-channel 3D video autoencoder used by Wan2.2 TI2V-5B; path/URL/hash match SwarmUI core's wan22-vae for cross-backend reuse.</summary>
    public static readonly ModelAsset Wan22Vae = new ModelAsset
    {
        Repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        RepoPath = "split_files/vae/wan2.2_vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Wan/wan2.2_vae.safetensors",
        Role = "vae",
        Sha256 = "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"
    };

    /// <summary>Wan2.1 16-channel video VAE (8× spatial / 4× temporal) — shared by Wan2.1 1.3B/14B and Wan2.2 A14B; hash unpinned (TODO pin once verified).</summary>
    public static readonly ModelAsset Wan21Vae = new ModelAsset
    {
        Repo = "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        RepoPath = "split_files/vae/wan_2.1_vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Wan/wan_2.1_vae.safetensors",
        Role = "vae",
        Sha256 = null
    };

    /// <summary>Wav2Vec2 speech feature extractor (chinese-base, hidden 768) for Wan2.2-S2V's audio front-end; URL/hash best-effort and UNVERIFIED (S2V validation-pending), loader refuses cleanly on failure.</summary>
    public static readonly ModelAsset Wav2Vec2Base = new ModelAsset
    {
        Repo = "TencentGameMate/chinese-wav2vec2-base",
        RepoPath = "model.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "Wav2Vec2/chinese-wav2vec2-base.safetensors",
        Role = "text encoder",
        Sha256 = null
    };

    /// <summary>wav2vec2-large (hidden 1024, 24 layers) for S2V checkpoints expecting 1024-dim audio features — the Comfy-Org Wan 2.2 repackage the S2V parity harness validated against; hash unpinned.</summary>
    public static readonly ModelAsset Wav2Vec2Large = new ModelAsset
    {
        Repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        RepoPath = "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "Wav2Vec2/wav2vec2_large_english_fp16.safetensors",
        Role = "text encoder",
        Sha256 = null
    };

    /// <summary>ACE-Step 1.5 Oobleck audio VAE (48 kHz stereo ↔ 64-ch 25 Hz latents); path/URL/hash match SwarmUI core's ace-step-15-vae for cross-backend reuse.</summary>
    public static readonly ModelAsset AceStep15Vae = new ModelAsset
    {
        Repo = "Comfy-Org/ace_step_1.5_ComfyUI_files",
        RepoPath = "split_files/vae/ace_1.5_vae.safetensors",
        TargetSubdir = "VAE",
        TargetName = "AceStep/ace_1.5_vae.safetensors",
        Role = "vae",
        Sha256 = "6de92e3a862acd287e08b024ac90f0783a8635451b728721a33ff03565bcb2bb"
    };

    /// <summary>HunyuanVideo-1.5 VAE (fp32 diffusers file, 5.04 GB) as the MovieRoll reference loads it (<c>vae/</c> of <c>tencent/HunyuanVideo-1.5</c>).
    /// The hash is the LFS object id from the repo's public metadata; the repo is not gated.</summary>
    public static readonly ModelAsset MovieRollVae = new ModelAsset
    {
        Repo = "tencent/HunyuanVideo-1.5",
        RepoPath = "vae/diffusion_pytorch_model.safetensors",
        TargetSubdir = "HunyuanVideo-1.5/vae",
        TargetName = "diffusion_pytorch_model.safetensors",
        Role = "vae",
        Sha256 = "2609ed7033c052fdf164afcac71e8a7c82afccdbb001d673444a72f194fbb918"
    };

    /// <summary>HunyuanVideo 3D causal VAE (bf16) — Comfy-Org's standard HunyuanVideo repack; shared architecture with Kandinsky-5 Video's bundled diffusers VAE.</summary>
    public static readonly ModelAsset HunyuanVideoVae3D = new ModelAsset
    {
        Repo = "Comfy-Org/HunyuanVideo_repackaged",
        RepoPath = "split_files/vae/hunyuan_video_vae_bf16.safetensors",
        TargetSubdir = "Stable-Diffusion/HunyuanVideo",
        Role = "vae",
        Sha256 = "e8f8553275406d84ccf22e7a47601650d8f98bdb8aa9ccfdd6506b57a9701aed"
    };

    /// <summary>LTX-2.3 video VAE (bf16) — split out of the DiT file; path/URL/hash match SwarmUI core's ltx2-3-video-vae, auto-resolved when the DiT carries no bundled VAE.</summary>
    public static readonly ModelAsset Ltx23VideoVae = new ModelAsset
    {
        Repo = "Kijai/LTX2.3_comfy",
        RepoPath = "vae/LTX23_video_vae_bf16.safetensors",
        TargetSubdir = "VAE",
        TargetName = "LTX-2/LTX23_video_vae_bf16.safetensors",
        Role = "vae",
        Sha256 = "01ea62d09bc139f95c5dee7b5c062ad6a3e6cd8be910a1983ac02e7eb5b8ee3b"
    };

    /// <summary>LTX-2.3 audio VAE (bf16) — bundles the audio VAE and the BigVGAN vocoder the LTX-2 audio path needs; matches core's ltx2-3-audio-vae.</summary>
    public static readonly ModelAsset Ltx23AudioVae = new ModelAsset
    {
        Repo = "Kijai/LTX2.3_comfy",
        RepoPath = "vae/LTX23_audio_vae_bf16.safetensors",
        TargetSubdir = "VAE",
        TargetName = "LTX-2/LTX23_audio_vae_bf16.safetensors",
        Role = "vae",
        Sha256 = "5bc10fa4adecf99dda132d916e23048cbd56797702c5fa50eb5d2079048a38c3"
    };

    /// <summary>LTX-2.3 text-embedding-projection (bf16) — the connector weights split out of the DiT file; matches Comfy's GetLTX23TextProjectionClip() file.</summary>
    public static readonly ModelAsset Ltx23TextProjection = new ModelAsset
    {
        Repo = "Kijai/LTX2.3_comfy",
        RepoPath = "text_encoders/ltx-2.3_text_projection_bf16.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "LTX-2/ltx-2.3_text_projection_bf16.safetensors",
        Role = "text encoder",
        Sha256 = "911d59bb4cb7708179c9a0045ea0fe41212ecfb77aed3a02702b7c0a8274911f"
    };

    /// <summary>LTX-2.5 learned x2 spatial latent upsampler for the distilled two-stage flow (~950 MB BF16).</summary>
    public static readonly ModelAsset Ltx25LatentUpsampler = new ModelAsset
    {
        Repo = "comfyicu/LTX-2.5",
        RepoPath = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        TargetSubdir = "latent_upscale_models",
        TargetName = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        Role = "latent upsampler",
        Sha256 = "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8"
    };

    /// <summary>LTX-2.5 Gemma-4-12B text tower (with projection, comfy int8 convrot) — split out of the DiT file on a
    /// DiT-only "diffusion_models" LTX-2.5 checkpoint. Sourced from mcmonkey's ungated swarm-models repack rather than
    /// the gated Lightricks/LTX-2.5 repo (same file SwarmUI core's ComfyUI backend resolves via GetLTX25Gemma4Model()),
    /// so no HuggingFace auth is required. Ships its own tokenizer_json tensor — see LtxVideo2Recipe.</summary>
    public static readonly ModelAsset Gemma4Ltx25 = new ModelAsset
    {
        Repo = "mcmonkey/swarm-models",
        RepoPath = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot-v2.safetensors",
        TargetSubdir = "text_encoders",
        TargetName = "LTX-2/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot-v2.safetensors",
        Role = "text encoder",
        Sha256 = "6ce688a0aa98a5fa36a9f1e6c3f42152a498cc2b53ee8c15674c64244f91487f"
    };

    /// <summary>LTX-2.5 video VAE (bf16) — split out of the DiT file; path/URL/hash match SwarmUI core's ltx2-5-video-vae,
    /// auto-resolved when a DiT-only LTX-2.5 checkpoint carries no bundled VAE.</summary>
    public static readonly ModelAsset Ltx25VideoVae = new ModelAsset
    {
        Repo = "mcmonkey/swarm-vaes",
        RepoPath = "ltx-2.5-video-vae-conv-bf16.safetensors",
        TargetSubdir = "VAE",
        TargetName = "LTX-2/ltx-2.5-video-vae-conv-bf16.safetensors",
        Role = "vae",
        Sha256 = "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"
    };

    /// <summary>LTX-2.5 audio VAE (bf16) — split out of the DiT file; path/URL/hash match SwarmUI core's ltx2-5-audio-vae.</summary>
    public static readonly ModelAsset Ltx25AudioVae = new ModelAsset
    {
        Repo = "mcmonkey/swarm-vaes",
        RepoPath = "ltx-2.5-audio-vae-bf16.safetensors",
        TargetSubdir = "VAE",
        TargetName = "LTX-2/ltx-2.5-audio-vae-bf16.safetensors",
        Role = "vae",
        Sha256 = "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"
    };

    // ── TAESD preview decoders (folder = "VAE", subfolder "Taesd/") ──

    /// <summary>TAESD SD 1.5 preview decoder (madebyollin, ~10 MB); hash intentionally empty (upstream publishes no canonical sha256, loader fails loudly on truncation).</summary>
    public static readonly ModelAsset TaesdSd15 = new ModelAsset
    {
        Repo = "madebyollin/taesd",
        RepoPath = "taesd_decoder.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Taesd/sd_decoder.safetensors",
        Role = "vae",
        Sha256 = null
    };

    /// <summary>TAESD SDXL preview decoder (madebyollin, ~10 MB); hash intentionally empty (upstream publishes no canonical sha256).</summary>
    public static readonly ModelAsset TaesdSdxl = new ModelAsset
    {
        Repo = "madebyollin/taesdxl",
        RepoPath = "taesdxl_decoder.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Taesd/sdxl_decoder.safetensors",
        Role = "vae",
        Sha256 = null
    };

    /// <summary>TAESD SD3 preview decoder (madebyollin, ~10 MB); hash intentionally empty (upstream publishes no canonical sha256).</summary>
    public static readonly ModelAsset TaesdSd3 = new ModelAsset
    {
        Repo = "madebyollin/taesd3",
        RepoPath = "taesd3_decoder.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Taesd/sd3_decoder.safetensors",
        Role = "vae",
        Sha256 = null
    };

    /// <summary>TAESD Flux.1 preview decoder (madebyollin, ~10 MB); hash intentionally empty (upstream publishes no canonical sha256).</summary>
    public static readonly ModelAsset TaesdFlux = new ModelAsset
    {
        Repo = "madebyollin/taef1",
        RepoPath = "taef1_decoder.safetensors",
        TargetSubdir = "VAE",
        TargetName = "Taesd/flux_decoder.safetensors",
        Role = "vae",
        Sha256 = null
    };

    // ── Ming-Image 0.2 Design (Comfy-Org/Ming-Image, MIT, ungated). Each hash is the manifest's; the resolver identifies a file by it. ──

    /// <summary>Ming-Image 0.2 Design transformer, int8 ConvRot: the build SwarmUI pairs with the int8 text encoder.</summary>
    public static readonly ModelAsset MingImageDit02DesignInt8 = new ModelAsset
    {
        Repo = MingImageManifest.Repository,
        RepoPath = "diffusion_models/" + MingImageManifest.Dit02DesignInt8ConvRot.FileName,
        TargetSubdir = "Stable-Diffusion/Ming-Image",
        TargetName = MingImageManifest.Dit02DesignInt8ConvRot.FileName,
        Role = "transformer",
        Sha256 = MingImageManifest.Dit02DesignInt8ConvRot.Sha256,
    };

    /// <summary>Ming-Image 0.2 Ling-mini-2.0 text encoder (with connector, projectors and embedded tokenizer), int8 ConvRot.</summary>
    public static readonly ModelAsset MingImageTextEncoder02Int8ConvRot = new ModelAsset
    {
        Repo = MingImageManifest.Repository,
        RepoPath = "text_encoders/" + MingImageManifest.TextEncoder02Int8ConvRot.FileName,
        TargetSubdir = "text_encoders",
        TargetName = "Ming-Image/" + MingImageManifest.TextEncoder02Int8ConvRot.FileName,
        Role = "text encoder",
        Sha256 = MingImageManifest.TextEncoder02Int8ConvRot.Sha256,
    };

    /// <summary>Ming-Image 0.2 Ling-mini-2.0 text encoder, w4a8.</summary>
    public static readonly ModelAsset MingImageTextEncoder02W4A8 = new ModelAsset
    {
        Repo = MingImageManifest.Repository,
        RepoPath = "text_encoders/" + MingImageManifest.TextEncoder02W4A8.FileName,
        TargetSubdir = "text_encoders",
        TargetName = "Ming-Image/" + MingImageManifest.TextEncoder02W4A8.FileName,
        Role = "text encoder",
        Sha256 = MingImageManifest.TextEncoder02W4A8.Sha256,
    };

    /// <summary>Ming-Image VAE: the Qwen-Image VAE with a 4-channel decoder head, shared by both releases. Its canonical save is
    /// under <c>VAE/Ming-Image/</c>; an install that holds it flat in <c>VAE/</c> (the layout of the other VAEs) keeps resolving
    /// it there, through <see cref="ModelAsset.LegacyTargetNames"/>, instead of fetching it again.</summary>
    public static readonly ModelAsset MingImageVae = new ModelAsset
    {
        Repo = MingImageManifest.Repository,
        RepoPath = "vae/" + MingImageManifest.Vae.FileName,
        TargetSubdir = "VAE",
        TargetName = "Ming-Image/" + MingImageManifest.Vae.FileName,
        LegacyTargetNames = [MingImageManifest.Vae.FileName],
        Role = "vae",
        Sha256 = MingImageManifest.Vae.Sha256,
    };

    // ── CLIP-Vision (folder = "ClipVision") ──

    /// <summary>CLIP-ViT-H/14 image encoder used by IP-Adapter SDXL standard + Plus; the canonical version from the
    /// h94/IP-Adapter repo.</summary>
    public static readonly ModelAsset ClipVisionH14 = new ModelAsset
    {
        Repo = "h94/IP-Adapter",
        RepoPath = "models/image_encoder/model.safetensors",
        TargetSubdir = "ClipVision",
        TargetName = "clip-vision-h-14.safetensors",
        Role = "clip vision",
        Sha256 = "6ca9667da1ca9e0b0f75e46bb030f7e011f44f86cbfb8d5a36590fcd7507b030"
    };

    /// <summary>SigLIP so400m/14 384 vision tower (Comfy-Org packaging) — the image encoder FLUX.1 Redux consumes
    /// (729 × 1152 patch tokens).</summary>
    public static readonly ModelAsset SigclipVision384 = new ModelAsset
    {
        Repo = "Comfy-Org/sigclip_vision_384",
        RepoPath = "sigclip_vision_patch14_384.safetensors",
        TargetSubdir = "ClipVision",
        TargetName = "sigclip_vision_patch14_384.safetensors",
        Role = "clip vision",
        Sha256 = "1fee501deabac72f0ed17610307d7131e3e9d1e838d0363aa3c2b97a6e03fb33"
    };

    /// <summary><paramref name="assets"/> with each of <see cref="Choices"/> listed as the build in use
    /// (<see cref="SideModelChoice.Selected"/>): the default build's files are replaced by another build's when that one is.</summary>
    public static IReadOnlyList<ModelAsset> Selected(IReadOnlyList<ModelAsset> assets)
    {
        foreach (SideModelChoice choice in Choices)
        {
            assets = choice.Apply(assets);
        }
        return assets;
    }
}
