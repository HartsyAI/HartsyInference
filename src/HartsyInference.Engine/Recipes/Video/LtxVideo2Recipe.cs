using HartsyInference.ModelAssets.Checkpoints;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.IO;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video.Pipelines;

using HartsyInference.Engine.Features;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>LTX-2.3 / LTX-2.5 recipe (Lightricks, 22B audiovisual; SwarmUI compat class <c>lightricks-ltx-video-2</c>). The
/// bundled single-file/sharded checkpoint carries the dual-stream DiT, the per-modality text connectors, the video VAE,
/// the audio VAE, the vocoder, and — when present — the Gemma text tower (Gemma-3 for 2.3, Gemma-4 for 2.5); a SPLIT
/// "diffusion_models"-only checkpoint ships the DiT alone and the missing pieces are resolved as side models — video
/// VAE / audio VAE / text projection for 2.3 (<see cref="SideModels.Ltx23VideoVae"/>, <see cref="SideModels.Ltx23AudioVae"/>,
/// <see cref="SideModels.Ltx23TextProjection"/>) or video VAE / audio VAE for 2.5 (<see cref="SideModels.Ltx25VideoVae"/>,
/// <see cref="SideModels.Ltx25AudioVae"/>), plus the standalone Gemma tower when the checkpoint omits it
/// (<see cref="SideModels.GemmaLtx2"/> for Gemma-3, <see cref="SideModels.Gemma4Ltx25"/> for Gemma-4). All resolved
/// with <c>downloadIfMissing: true</c> — matching SwarmUI's own ComfyUI-backend behavior (<c>RequireClipModel</c> /
/// <c>DownloadModel</c>): no confirmation prompt, the missing file is fetched automatically the first time it's
/// needed, sourced from ungated repacks (mcmonkey/Kijai) rather than the gated Lightricks repos. Lifted from the
/// SwarmUI backend's <c>LtxVideo2Loader</c>.</summary>
public sealed class LtxVideo2Recipe : IVideoRecipe
{
    /// <summary>Gemma context length fed to the connectors (padded to a register multiple inside the pipeline).</summary>
    internal const int TokenLength = 256;

    /// <summary>Upstream's <c>DEFAULT_NEGATIVE_PROMPT</c> (Lightricks/LTX-2 <c>ltx_pipelines/utils/constants.py</c>), the CLI's
    /// <c>--negative-prompt</c> default.</summary>
    internal const string DefaultNegativePrompt =
        "has_subtitles, has_blurbox, transition from black, transition to black, speech_ending_short, "
        + "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
        + "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
        + "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
        + "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
        + "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
        + "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
        + "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
        + "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
        + "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
        + "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
        + "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts.";

    /// <summary>Models-root-relative folder the shipped workflows keep the latent upsampler in.</summary>
    private const string UpsamplerSubdir = "latent_upscale_models";
    private const string DefaultLatentUpsamplerFile = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";

    private static readonly string[] DevFamilyIds = ["ltx-video-2", "ltx-video2", "lightricks-ltx-video-2", "ltx-2", "ltx-2.3", "ltx-2.5"];

    private readonly bool _distilled;

    /// <summary>Constructs the recipe for the dev/base LTX-2 families.</summary>
    public LtxVideo2Recipe() : this(distilled: false) { }

    /// <summary>Constructs the recipe. <paramref name="distilled"/> selects the 2.5 distilled sampling contract, which cannot be detected from a checkpoint — the dev and distilled 2.5 transformers share a model version, architecture config and tensor keys, so the choice has to arrive as user intent via the model id.</summary>
    public LtxVideo2Recipe(bool distilled)
    {
        _distilled = distilled;
        if (distilled)
        {
            // The shipped template geometry: 1280x736 nominal (the two-stage half-grid snap decodes it at
            // 1280x704). Frames and guidance are SwarmUI core's for every LTX-2 model, distilled included: 97 frames
            // (WorkflowGeneratorModelSupport.cs) at CFG 3 (WorkflowGenerator.cs). The docs and the distilled
            // contract (LtxVideo2Config.V25Distilled) say CFG 1.
            Defaults = new VideoDefaults
            {
                Revision = 2,
                Steps = LtxVideo2Config.V25Distilled.NumInferenceSteps,
                CfgScale = 3.0f,
                Width = 1280,
                Height = 736,
                Frames = 97,
                Fps = 24,
            };
        }
    }

    /// <inheritdoc/>
    public string Name => _distilled ? LtxVideo2Variants.DistilledFamilyId : "ltx-video-2";

    /// <inheritdoc/>
    /// <remarks>The guide states a negative only for the dev build. A file under a dev id may be distilled, so the variant-less answer leaves it unset.</remarks>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "video", Encoders = ["llm"], Format = "text", Supports = [], Guide = "docs/prompting/ltx-video.md",
    };

    /// <inheritdoc/>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) =>
        !_distilled && variant is not null && variant.Is(LtxVideo2Variants.Dev) ? Prompt! with { Negative = "separate" } : Prompt;

    /// <inheritdoc/>
    public bool Matches(string familyId) => _distilled
        ? string.Equals(familyId, LtxVideo2Variants.DistilledFamilyId, StringComparison.OrdinalIgnoreCase)
        : DevFamilyIds.Contains(familyId, StringComparer.OrdinalIgnoreCase);

    /// <inheritdoc/>
    /// <remarks>Declared by the dev instance only: a distilled checkpoint under a dev id resolves to the distilled
    /// variant, which routes to the distilled instance.</remarks>
    public ModelVariantCatalog? Variants => _distilled ? null : LtxVideo2Variants.Catalog;

    /// <summary>Dev-family defaults: 20 steps at cfg 3.0, 1280x736, 97 frames @ 24 fps. The size is the geometry Lightricks ships (their template's 0.9 MP ResolutionSelector output); cfg 3 and 97 frames are SwarmUI core's LTX-2 values (<c>WorkflowGenerator.cs</c>, <c>WorkflowGeneratorModelSupport.cs</c>). MODEL_STATUS_VIDEO.md's LTX-2.5 parity row was measured at cfg 4.0 and 121 frames. The distilled 2.5 variant carries the same geometry with its 8-step contract (ctor above).</summary>
    public VideoDefaults Defaults { get; private init; } = new VideoDefaults { Revision = 2, Steps = 20, CfgScale = 3.0f, Width = 1280, Height = 736, Frames = 97, Fps = 24 };

    /// <inheritdoc/>
    public VideoConstraints Constraints { get; } = new VideoConstraints { Frames = FrameGrid.StepPlusOne(new LtxVideo2Config().VaeTemporalCompression, FrameNormalization.SnapNearest) };

    /// <inheritdoc/>
    /// <remarks><see cref="VideoFeatures.Lora"/> added 2026-08-20 — the first conditioning this family declares at all (it previously inherited <see cref="IVideoRecipe"/>'s <c>None</c>). NOTE: when the backend reports <c>SupportsQuantizedType(DType.F4E2M1)</c> this recipe keeps the DiT resident as PACKED nvfp4. <c>LoraStack</c> merges fp8 and int8 weights and attaches a LoRA to any other quantized weight as a runtime adjunct, so a LoRA on a resident-nvfp4 LTX-2 build takes that adjunct path. That path is unverified on LTX-2's packed DiT with real weights. Image-to-video is still absent and tracked separately: only <c>LtxVideo2VaeDecoder</c> is ported, so there is no encoder to turn an init image into latents.</remarks>
    public VideoFeatures Supports => VideoFeatures.Lora;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: LTX-2 loads its TE through
    /// <c>sd.py</c>'s <c>CLIPType.LTXV</c> branch → <c>lt.LTXAVGemmaTokenizer</c> → <c>Gemma3_12BTokenizer</c>,
    /// <c>disable_weights</c> at <c>lt.py:76</c>; a Gemma-4 TE takes the sibling branch and is also disabled.
    /// Both arms agree, so the family is CondScale, and one recipe class serves <c>ltx-video-2</c> and
    /// <c>ltx-2.5-distilled</c> alike.
    /// <para>The scale is applied inside <c>LtxVideo2TextConnectors</c>, after the per-modality projection and
    /// before the learnable registers — the only placement that reproduces ComfyUI's default path. See that
    /// method's remarks for why the connector's output and its input are both wrong.</para>
    /// <para><b>Loading this family peaks at ~42 GB of host RSS</b> — measured across three completed runs
    /// (42.1 / 42.3 / 42.5 GB) against a 21 GB on-disk int8-convrot checkpoint, so roughly 2x the file. That is
    /// the number to plan against: it fits a 62 GB box only with nothing else large resident, which is why a
    /// gate run concurrently with anything else gets OOM-killed during load rather than failing in a way that
    /// names itself.</para>
    /// <para>Gated at 320x192 / 25 frames / seed 1 on FRAME PNGs rather than the mp4 — this family's audio
    /// decode is nondeterministic run to run while its video is not, so a container hash cannot separate a logic
    /// bug from noise. Two same-code plain runs hash identically, which establishes that floor;
    /// <c>(fox:1.0)</c> matches plain byte for byte, and <c>(fox:0.5)</c> and <c>(fox:1.5)</c> both differ and
    /// differ from each other.</para></remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting =>
        Diffusion.Prompting.PromptWeightingMode.CondScale;

    /// <inheritdoc/>
    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.ComponentPlacement;

    public IVideoRecipePipeline Construct(RecipeContext context)
    {
        // TODO(E-IMG-4/5): LoRA, image-to-video conditioning, and a VideoRequest.Components Gemma/VAE override are deferred.
        // IDisposable rather than SafeTensorsLoader: the container owns the mapping whatever the format is.
        List<IDisposable> loaders = new List<IDisposable>();
        Dictionary<string, Tensor> merged = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        try
        {
            // An nvfp4 build only stays packed where the backend can consume a packed weight; CPU and Vulkan need the
            // eager unpack. SupportsQuantized for the packed FP4 type is that line — "this backend has a packed-weight
            // GEMM path for it"; Vulkan's quantized support covers GGUF blocks only.
            bool residentNvfp4 = context.Backend.Capabilities.SupportsQuantizedType(DType.F4E2M1);
            AddFile(context.CheckpointPath, loaders, merged);
            // The DiT file's own metadata: the file-level full_precision_matrix_mult marks it carries reach the resident path.
            // Read before any side file is merged, so it is the checkpoint's header whichever later Convert call runs.
            IReadOnlyDictionary<string, string>? metadata = loaders.OfType<CheckpointSource>()
                .FirstOrDefault(l => l.Header.Descriptors.Keys.Any(LtxVideo2CheckpointConverter.IsTransformerKey))
                ?.Header.Metadata;
            LtxVideo2CheckpointConverter.ConvertedWeights conv = LtxVideo2CheckpointConverter.Convert(merged, residentNvfp4, metadata);

            if (conv.Transformer.Count == 0)
            {
                throw new InvalidOperationException($"LTX-2 checkpoint '{context.CheckpointPath}' has no recognized DiT weights after conversion.");
            }
            if (conv.Connectors.Count == 0)
            {
                throw new InvalidOperationException(
                    $"LTX-2 checkpoint '{context.CheckpointPath}' has no text-connector weights — the bundle must include the per-modality embeddings connectors.");
            }

            // Variant detection runs off transformer-bucket keys alone (metadata + DiT tensor keys), so it is reliable
            // BEFORE any side model is fetched — that is exactly what tells a split "diffusion_models"-only LTX-2.5
            // checkpoint apart from a split LTX-2.3 one, so the auto-download below reaches for the right side files
            // instead of guessing 2.3 (the family this recipe originally shipped for).
            LtxVideo2Config config = LtxVideo2VariantDetector.Detect(metadata, conv.Transformer.ContainsKey);
            bool isV25 = config.UseKeyframesAbsPosEmbedding;

            if (conv.Vae.Count == 0)
            {
                // No confirmation prompt — matches SwarmUI's own ComfyUI-backend behavior (RequireClipModel /
                // DownloadModel): the missing companion is fetched automatically the first time it's needed, from an
                // ungated repack, not the gated Lightricks repo.
                if (isV25)
                {
                    Logs.Info("[LtxVideo2Recipe] Split LTX-2.5 model (no bundled VAE) — auto-downloading side files: "
                        + "video VAE, audio VAE (mcmonkey/swarm-vaes ungated repack).");
                    AddFile(ModelDownloader.EnsureSideModelAsync(SideModels.Ltx25VideoVae, downloadIfMissing: true, onProgress: null, context.Cancel).GetAwaiter().GetResult(), loaders, merged);
                    AddFile(ModelDownloader.EnsureSideModelAsync(SideModels.Ltx25AudioVae, downloadIfMissing: true, onProgress: null, context.Cancel).GetAwaiter().GetResult(), loaders, merged);
                }
                else
                {
                    Logs.Info("[LtxVideo2Recipe] Split LTX-2.3 model (no bundled VAE) — auto-downloading side files: "
                        + "video VAE, audio VAE, text projection.");
                    AddFile(ModelDownloader.EnsureSideModelAsync(SideModels.Ltx23VideoVae, downloadIfMissing: true, onProgress: null, context.Cancel).GetAwaiter().GetResult(), loaders, merged);
                    AddFile(ModelDownloader.EnsureSideModelAsync(SideModels.Ltx23AudioVae, downloadIfMissing: true, onProgress: null, context.Cancel).GetAwaiter().GetResult(), loaders, merged);
                    AddFile(ModelDownloader.EnsureSideModelAsync(SideModels.Ltx23TextProjection, downloadIfMissing: true, onProgress: null, context.Cancel).GetAwaiter().GetResult(), loaders, merged);
                }
                conv = LtxVideo2CheckpointConverter.Convert(merged, residentNvfp4, metadata);
            }
            if (conv.Vae.Count == 0)
            {
                throw new InvalidOperationException($"LTX-2 checkpoint '{context.CheckpointPath}' has no bundled video VAE weights.");
            }

            if (conv.TextEncoder.Count == 0 && isV25)
            {
                // Gemma-3 (LTX-2.3) resolution stays lazy, further down, keyed off the isGemma4 discriminator on
                // whatever ends up in conv.TextEncoder — but an empty bucket on a 2.5 checkpoint has no keys to
                // discriminate with, so the DiT-variant signal (isV25) picks the side model here instead.
                Logs.Info("[LtxVideo2Recipe] Split LTX-2.5 model (no bundled Gemma-4 text tower) — auto-downloading "
                    + "side file (mcmonkey/swarm-models ungated repack, avoids the gated Lightricks/LTX-2.5 repo).");
                AddFile(ModelDownloader.EnsureSideModelAsync(SideModels.Gemma4Ltx25, downloadIfMissing: true, onProgress: null, context.Cancel).GetAwaiter().GetResult(), loaders, merged);
                conv = LtxVideo2CheckpointConverter.Convert(merged, residentNvfp4, metadata);
            }

            Logs.Info($"[LtxVideo2Recipe] Converted {conv.Transformer.Count} DiT, {conv.Connectors.Count} connector, {conv.Vae.Count} VAE, "
                + $"{conv.AudioVae.Count} audio-VAE, {conv.Vocoder.Count} vocoder, {conv.TextEncoder.Count} text-encoder keys.");

            if (_distilled)
            {
                // ApplyDistilledContract always sets TwoStage = false here (two-stage is opt-in, decided later by
                // LoadLatentUpsampler off the numerics.ltx2TwoStage knob) — so this message no longer branches on
                // config.TwoStage; that ternary was dead code left over from when two-stage defaulted on.
                config = ApplyDistilledContract(config);
                Logs.Info("[LtxVideo2Recipe] Distilled variant selected — 8-step baked schedule, guidance 1, "
                    + "single-pass by default (set numerics.ltx2TwoStage to enable the two-stage latent-upsample refine).");
            }
            LtxVideo2Transformer transformer = new LtxVideo2Transformer(config);
            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            MergedLoraStack? loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = conv.Transformer },
                "LtxVideo2Recipe");
            transformer.LoadWeights(conv.Transformer);
            LtxVideo2TextConnectors connectors = new LtxVideo2TextConnectors(config);
            connectors.LoadWeights(conv.Connectors);

            // LTX-2.5's diffusion video decoder is what the official workflows decode with, and it decodes
            // CORRECTLY — verified stage by stage against the ComfyUI reference, and cleaner than the conv decoder
            // it replaces (high-frequency energy 2.06 vs 3.10 on the same latent), which is what the model card
            // claims for it. Every pass now runs over halo-padded temporal chunks sized off free VRAM
            // (LtxVideo25TemporalChunks), exact rather than blended, so the geometry ceiling is gone and
            // 768x512x97f decodes. It stays opt-in on cost, not correctness: ~40x the conv decoder at matched
            // geometry (12.9 s vs 2.878 s at 768x512x97f).
            bool wantDiffusionVae = EngineKnobs.Ltx2DiffusionVae.Value;
            bool haveConvDecoder = conv.Vae.ContainsKey("decoder.conv_in.conv.weight");
            LtxVideo25DiffusionDecoder? diffusionVae = null;
            if (conv.VaeDiffusionDecoder.Count > 0 && wantDiffusionVae)
            {
                // Pinning the budget pins the chunk PLAN, and decode time is a function of the plan — so an A/B or a
                // reproducible benchmark row needs this, and so does proving a plan change leaves the pixels alone.
                long chunkMb = Math.Max(0, EngineKnobs.Ltx25VaeChunkMb.Value);
                diffusionVae = chunkMb > 0
                    ? new LtxVideo25DiffusionDecoder(new LtxVideo25DiffusionDecoderConfig { ChunkWorkspaceBytes = chunkMb << 20 })
                    : new LtxVideo25DiffusionDecoder();
                diffusionVae.LoadWeights(VaePrecisionHelper.CastVaeWeights(conv.VaeDiffusionDecoder, DType.F32));
                Logs.Info($"[LtxVideo2Recipe] numerics.ltx2DiffusionVae set — decoding with the LTX-2.5 diffusion "
                    + $"video decoder ({conv.VaeDiffusionDecoder.Count} tensors). Temporally chunked: no geometry "
                    + "ceiling, but ~13 s at 768x512x97f against the conv decoder's ~3 s.");
            }
            else if (conv.VaeDiffusionDecoder.Count > 0 && haveConvDecoder)
            {
                Logs.Info("[LtxVideo2Recipe] Checkpoint carries the LTX-2.5 diffusion video decoder; using the conv "
                    + "decoder, which is ~40x faster at matched geometry (numerics.ltx2DiffusionVae=true to select "
                    + "the diffusion one).");
            }
            else if (conv.VaeDiffusionDecoder.Count > 0)
            {
                throw new InvalidOperationException(
                    $"LTX-2 checkpoint '{context.CheckpointPath}' carries ONLY the LTX-2.5 diffusion video VAE "
                    + $"({conv.VaeDiffusionDecoder.Count} decoder tensors), which decodes correctly but is currently "
                    + "~40x slower at matched geometry. Supply the convolutional VAE "
                    + "(ltx-2.5-video-vae-conv-bf16.safetensors) for the fast path, or set "
                    + "numerics.ltx2DiffusionVae=true to use this one.");
            }
            // Gemma 4 (LTX-2.5) vs Gemma 3 (LTX-2.3). `layer_scalar` is the discriminator because it is per-block
            // and Gemma 3 has no counterpart; do NOT probe for a missing v_proj — layer 0 is a sliding layer and
            // has one, so that test would misclassify every Gemma 4 checkpoint as Gemma 3.
            bool isGemma4 = conv.TextEncoder.ContainsKey("model.layers.0.layer_scalar");

            (float[]? videoMean, float[]? videoStd) = ReadStats(conv.Vae, config.InChannels);
            // BF16 where the backend has it (the engine-wide VAE policy — never F16, see VaePrecisionHelper).
            // At 768x512x97f the decode's peak transient set is several full-output-grid tensors; halving their
            // width is what keeps it under the VRAM the DiT's resident prefix leaves behind, so the prefix no
            // longer has to be evicted and re-uploaded around every decode.
            DType vaeDtype = VaePrecisionHelper.PreferredVaeDtype(context.Backend);
            LtxVideo2VaeDecoder vae = new LtxVideo2VaeDecoder(latentsMean: videoMean, latentsStd: videoStd,
                computeDtype: vaeDtype);
            // A diffusion-decoder checkpoint carries no conv decoder keys, so only load one when they are there.
            if (haveConvDecoder)
            {
                vae.LoadWeights(VaePrecisionHelper.CastVaeWeights(conv.Vae, vaeDtype));
            }
            else if (diffusionVae is null)
            {
                throw new InvalidOperationException(
                    $"LTX-2 checkpoint '{context.CheckpointPath}' has no usable video decoder: no conv decoder keys "
                    + "and no diffusion decoder (or numerics.ltx2DiffusionVae selected one that is not in the checkpoint).");
            }

            LtxAudioVaeDecoder? audioVae = null;
            LtxAudioVocoder? vocoder = null;
            float[]? audioMean = null;
            float[]? audioStd = null;
            if (conv.AudioVae.Count > 0 && conv.Vocoder.Count > 0)
            {
                // Audio latent stats are stored over the packed feature axis (8 latent ch x 16 mel = 128).
                (audioMean, audioStd) = ReadStats(conv.AudioVae, config.AudioInChannels);
                audioVae = new LtxAudioVaeDecoder();
                audioVae.LoadWeights(VaePrecisionHelper.CastVaeWeights(conv.AudioVae, DType.F32));
                vocoder = new LtxAudioVocoder();
                vocoder.LoadWeights(conv.Vocoder);
                Logs.Info("[LtxVideo2Recipe] Audio decode wired (VAE + vocoder).");
            }
            else
            {
                Logs.Info("[LtxVideo2Recipe] No bundled audio VAE/vocoder — video-only output.");
            }

            // The standalone Gemma safetensors stays mapped for the pipeline's lifetime: its tensors are mmap views.
            ILtx2TextTower gemma;
            ILtx2PromptTokenizer tokenizer;
            string? gemmaSidePath = null;
            if (isGemma4)
            {
                // The 49-state harvest's final norm is an unresolved divergence (docs/Research/LTX_2_5.md
                // "Divergence 1"): `model.norm.weight` measures max 600 / mean 20 on the real checkpoint, so
                // norming ONLY the last state makes it outweigh the other 48 by that factor. The verified
                // LTX-2.3 path norms no state and drives the SAME connector, so this matches it.
                Gemma4TextEncoder gemma4 = new Gemma4TextEncoder(
                    Gemma4TextEncoderConfig.Gemma4_12B with { ApplyFinalNormToLastState = false });
                gemma4.LoadWeights(conv.TextEncoder);
                gemma = gemma4;
                // Gemma 4 ships its own tokenizer INSIDE the encoder safetensors as a U8 `tokenizer_json` tensor,
                // so unlike Gemma 3 there is no side file to locate.
                if (!conv.TextEncoder.TryGetValue("tokenizer_json", out Tensor? tokenizerJson))
                {
                    throw new InvalidOperationException(
                        $"LTX-2.5 checkpoint '{context.CheckpointPath}' has a Gemma 4 text tower but no embedded "
                        + "'tokenizer_json' tensor; the Gemma 4 vocabulary ships only inside that file.");
                }
                tokenizer = ReadGemma4Tokenizer(tokenizerJson);
                Logs.Info($"[LtxVideo2Recipe] Gemma-4-12B text tower loaded ({conv.TextEncoder.Count} keys), "
                    + $"conditioning length {Gemma4Tokenizer.LtxMinLength}.");
            }
            else
            {
                LlamaStyleEncoder gemma3 = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Gemma3_12B);
                if (conv.TextEncoder.Count > 0)
                {
                    gemma3.LoadWeights(conv.TextEncoder);
                    Logs.Info("[LtxVideo2Recipe] Gemma-3-12B text tower loaded (bundled).");
                }
                else
                {
                    Logs.Info("[LtxVideo2Recipe] No bundled Gemma-3 text tower — auto-downloading side file (Comfy-Org/ltx-2).");
                    gemmaSidePath = ModelDownloader.EnsureSideModelAsync(SideModels.GemmaLtx2, downloadIfMissing: true, onProgress: null, context.Cancel).GetAwaiter().GetResult();
                    SafeTensorsLoader gemmaLoader = new SafeTensorsLoader();
                    gemmaLoader.Load(gemmaSidePath);
                    loaders.Add(gemmaLoader);
                    gemma3.LoadWeights(gemmaLoader.GetAllTensors());
                    Logs.Info($"[LtxVideo2Recipe] Gemma-3-12B text tower loaded (standalone: {Path.GetFileName(gemmaSidePath)}).");
                }
                gemma = gemma3;
                tokenizer = new GemmaTokenizer(LocateGemmaTokenizer(context.CheckpointPath, gemmaSidePath), maxLength: TokenLength);
            }

            LtxLatentUpsampler? latentUpsampler = LoadLatentUpsampler(config, loaders, context.Cancel);

            LtxVideo2Pipeline pipeline = new LtxVideo2Pipeline(context.Backend, transformer, connectors, vae, gemma, config,
                audioVae, vocoder, audioMean, audioStd, diffusionVae, videoMean, videoStd)
            {
                MinimumTextConditioningLength = tokenizer.MinimumConditioningLength,
                TextEncoderBackend = context.TextEncoderBackendOrDefault,
                VaeBackend = context.VaeBackendOrDefault,
                TwoStage = latentUpsampler is not null,
                LatentUpsampler = latentUpsampler,
            };
            Logs.Info($"[LtxVideo2Recipe] LTX-2 ready (text-to-video{(vocoder is not null ? "+audio" : "")}).");
            return new LtxVideo2RecipePipeline(pipeline, config, tokenizer, gemma, transformer, connectors, vocoder, loaders, loraStack);
        }
        catch (Exception ex)
        {
            Logs.Error("[LtxVideo2Recipe] Construction failed.", ex);
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
            throw;
        }
    }

    /// <summary>The distilled sampling contract over a DETECTED architecture config. The 8-step base schedule is shared by every 2.x distilled template. Two-stage is left off: it is opt-in through <c>numerics.ltx2TwoStage</c>, and even then stays 2.5-only (<see cref="TwoStageRefusal"/>), because distilled builds exist for older generations too (2.0's templates ship a 0.909375-head refine; a 2.3 distilled LoRA is documented) and the x2 upsampler is a 2.5 model — running it on 2.3 latents is unverified numerics.</summary>
    internal static LtxVideo2Config ApplyDistilledContract(LtxVideo2Config detected) => detected with
    {
        FixedSigmas = LtxVideo2Config.Ltx25DistilledSigmas,
        NumInferenceSteps = LtxVideo2Config.V25Distilled.NumInferenceSteps,
        GuidanceScale = LtxVideo2Config.V25Distilled.GuidanceScale,
        TwoStage = false,
    };

    /// <summary>Why the two-stage refine cannot run on this checkpoint even when asked for, or null when it can. It is
    /// documented only for the distilled family, and the x2 latent upsampler is an LTX-2.5 model, so an earlier
    /// generation's distilled build stays single-pass.</summary>
    /// <remarks>This used to be decided in <see cref="ApplyDistilledContract"/>, which turned two-stage on for 2.5 only.
    /// Making two-stage opt-in moved the decision to the knob, which applied to any distilled checkpoint, so the 2.5
    /// check is made here instead.</remarks>
    internal static string? TwoStageRefusal(LtxVideo2Config config, bool distilled)
    {
        if (!distilled)
        {
            return "this is not the distilled family — the two-stage sigma schedule and upsample point are only "
                + "documented for ltx-2.5-distilled";
        }
        // The keyframe absolute-position embedding is what LTX-2.5 added to the DiT, and the flag the detected
        // config carries for it is this recipe's one 2.5 signal (the side-model choice above keys off it too). A later
        // generation that keeps the embedding would pass here; give it its own check when one ships.
        if (!config.UseKeyframesAbsPosEmbedding)
        {
            return "this is an earlier LTX generation than 2.5 — the x2 latent upsampler is a 2.5 model and is "
                + "unverified on these latents";
        }
        return null;
    }

    /// <summary>Loads the LTX-2.5 learned x2 latent upsampler for the two-stage flow, or returns null when the flow is
    /// off. Two-stage is opt-in because the upsampler is a separate Swarm model, not a required part of the LTX-2.5
    /// checkpoint bundle. Set the <c>numerics.ltx2TwoStage</c> knob (e.g. <c>{"settings": {"numerics.ltx2TwoStage":
    /// true}}</c> in <c>hartsyinference.settings.json</c>, or a host's <c>KnobStore.Set</c> call) to enable it;
    /// <c>paths.ltx2Upsampler</c> names a specific local file (never auto-downloaded — an explicit name is a request
    /// for exactly that file); otherwise the default shipped name is resolved under <c>Models/latent_upscale_models/</c>
    /// and, if missing, auto-downloaded with no confirmation prompt — same "starts, then fetches the refiner"
    /// behavior as SwarmUI's ComfyUI backend. (These knobs are NOT environment variables — the engine stopped
    /// reading its config from the process environment; see <c>KnobStore</c>/<c>KnobFile</c>.)</summary>
    private LtxLatentUpsampler? LoadLatentUpsampler(LtxVideo2Config config, List<IDisposable> loaders, CancellationToken cancel)
    {
        if (!(EngineKnobs.Ltx2TwoStage.Value ?? config.TwoStage))
        {
            return null;
        }
        string? refusal = TwoStageRefusal(config, _distilled);
        if (refusal is not null)
        {
            Logs.Warning($"[LtxVideo2Recipe] numerics.ltx2TwoStage is set but {refusal}. Running single-pass.");
            return null;
        }
        string? named = EngineKnobs.Ltx2Upsampler.Value is { Length: > 0 } n ? n : null;
        string requested = named ?? DefaultLatentUpsamplerFile;
        // The folder scan is DISCOVERY for the default name only. Falling back to it when the caller named a file
        // would load a different upsampler than the one they asked for.
        string? path = ModelFileLocator.Find(requested, UpsamplerSubdir)
            ?? (named is null ? FindAnyLatentUpsampler() : null);
        if (path is null && named is not null)
        {
            throw new FileNotFoundException(
                $"LTX-2.5 two-stage is enabled but the named latent upsampler '{requested}' was not found under "
                + $"'{Path.Combine(RepoPaths.ModelsRoot(), UpsamplerSubdir)}'. Ensure the file exists locally, or clear "
                + "the paths.ltx2Upsampler setting to fall back to the default (auto-downloadable) upsampler.");
        }
        if (path is null)
        {
            Logs.Info("[LtxVideo2Recipe] Two-stage enabled, latent upsampler not found locally — auto-downloading "
                + $"{SideModels.Ltx25LatentUpsampler.Repo}/{SideModels.Ltx25LatentUpsampler.RepoPath}.");
            path = ModelDownloader.EnsureSideModelAsync(SideModels.Ltx25LatentUpsampler, downloadIfMissing: true, onProgress: null, cancel).GetAwaiter().GetResult();
        }

        SafeTensorsLoader loader = new SafeTensorsLoader();
        loader.Load(path);
        loaders.Add(loader);
        LtxLatentUpsampler upsampler = new LtxLatentUpsampler();
        // F32 throughout: Conv3d has no lower-precision path on any backend, so the BF16 file doubles on load.
        upsampler.LoadWeights(VaePrecisionHelper.CastVaeWeights(loader.GetAllTensors(), DType.F32),
            loader.Metadata is not null && loader.Metadata.TryGetValue("config", out string? cfg) ? cfg : null);
        Logs.Info($"[LtxVideo2Recipe] Two-stage enabled: latent upsampler {Path.GetFileName(path)} "
            + $"(in={upsampler.InChannels} mid={upsampler.MidChannels} blocks={upsampler.NumBlocksPerStage} x{upsampler.SpatialScale}).");
        return upsampler;
    }

    /// <summary>Any safetensors under the upsampler folder whose name looks like a latent upscaler — the shipped file carries a version suffix that a future release will bump.</summary>
    private static string? FindAnyLatentUpsampler()
    {
        string dir = CaseInsensitivePath.ResolveDirectory(RepoPaths.ModelsRoot(), UpsamplerSubdir);
        if (!Directory.Exists(dir))
        {
            return null;
        }
        foreach (string file in Directory.EnumerateFiles(dir, "*.safetensors", SearchOption.AllDirectories))
        {
            string name = Path.GetFileName(file);
            if (name.Contains("upscaler", StringComparison.OrdinalIgnoreCase)
                || name.Contains("upsampler", StringComparison.OrdinalIgnoreCase))
            {
                return file;
            }
        }
        return null;
    }

    /// <summary>Merges one safetensors file (or every shard under a directory) into the routing dictionary.</summary>
    /// <summary>Merges one checkpoint file — or every shard of a directory — into <paramref name="merged"/>, through
    /// the container, so either format works and fp8/int8 companions are folded before the converter sees them.</summary>
    private static void AddFile(string path, List<IDisposable> loaders, Dictionary<string, Tensor> merged)
    {
        if (File.Exists(path))
        {
            CheckpointSource source = CheckpointSource.Open(path);
            loaders.Add(source);
            foreach (KeyValuePair<string, Tensor> kv in source.Weights)
            {
                merged[kv.Key] = kv.Value;
            }
            return;
        }
        if (Directory.Exists(path))
        {
            string[] shards = Directory.GetFiles(path, "*.safetensors", SearchOption.AllDirectories);
            if (shards.Length == 0)
            {
                throw new FileNotFoundException($"No safetensors shards in: {path}");
            }
            foreach (string shard in shards)
            {
                CheckpointSource loader = CheckpointSource.Open(shard);
                loaders.Add(loader);
                foreach (KeyValuePair<string, Tensor> kv in loader.Weights)
                {
                    merged[kv.Key] = kv.Value;
                }
            }
            return;
        }
        throw new FileNotFoundException($"LTX-2 file not found: {path}");
    }

    /// <summary>Reads the per-channel latent normalization stats from a converted VAE bucket, trying the original Lightricks names first and the diffusers names second; nulls mean "no denormalization".</summary>
    private static (float[]? Mean, float[]? Std) ReadStats(Dictionary<string, Tensor> vae, int channels)
    {
        Tensor? mean = Find(vae, "per_channel_statistics.mean-of-means", "latents_mean");
        Tensor? std = Find(vae, "per_channel_statistics.std-of-means", "latents_std");
        if (mean is null || std is null)
        {
            return (null, null);
        }
        return (ToFloatArray(mean, channels), ToFloatArray(std, channels));
    }

    /// <summary>First tensor matching any of <paramref name="keys"/>, or null.</summary>
    private static Tensor? Find(Dictionary<string, Tensor> weights, params string[] keys)
    {
        foreach (string key in keys)
        {
            if (weights.TryGetValue(key, out Tensor? tensor))
            {
                return tensor;
            }
        }
        return null;
    }

    /// <summary>Copies the first <paramref name="count"/> elements of a tensor into an F32 array.</summary>
    private static unsafe float[] ToFloatArray(Tensor tensor, int count)
    {
        Tensor f32 = tensor.DType == DType.F32 ? tensor : tensor.CastTo(DType.F32);
        int n = (int)Math.Min(count, f32.Shape.ElementCount);
        float[] result = new float[n];
        float* p = (float*)f32.DataPointer;
        for (int i = 0; i < n; i++)
        {
            result[i] = p[i];
        }
        return result;
    }

    /// <summary>Builds the Gemma 4 tokenizer from the <c>tokenizer_json</c> U8 tensor LTX-2.5 embeds in its text encoder — a ~32 MB HuggingFace <c>tokenizer.json</c> with no side file anywhere to fall back to.</summary>
    private static unsafe Gemma4Tokenizer ReadGemma4Tokenizer(Tensor tokenizerJson)
    {
        if (tokenizerJson.DType != DType.U8)
        {
            throw new InvalidOperationException(
                $"'tokenizer_json' must be a U8 blob; got {tokenizerJson.DType}.");
        }
        return Gemma4Tokenizer.FromTokenizerJson(
            new ReadOnlySpan<byte>(tokenizerJson.DataPointer, (int)tokenizerJson.ElementCount));
    }

    /// <summary>Finds the Gemma SentencePiece model next to the checkpoint, or next to the standalone Gemma tower — Gemma ships no embedded tokenizer in the engine.</summary>
    internal static string LocateGemmaTokenizer(string checkpointPath, string? gemmaSidePath)
    {
        List<string> dirs = new List<string>();
        string? ckptDir = File.Exists(checkpointPath) ? Path.GetDirectoryName(checkpointPath) : checkpointPath;
        if (!string.IsNullOrEmpty(ckptDir))
        {
            dirs.Add(ckptDir);
        }
        if (!string.IsNullOrEmpty(gemmaSidePath))
        {
            string? gemmaDir = Path.GetDirectoryName(gemmaSidePath);
            if (!string.IsNullOrEmpty(gemmaDir) && !dirs.Contains(gemmaDir))
            {
                dirs.Add(gemmaDir);
            }
        }
        foreach (string dir in dirs)
        {
            if (!Directory.Exists(dir))
            {
                continue;
            }
            foreach (string candidate in new[] { "tokenizer.model", "gemma.model", "gemma3.model" })
            {
                string path = Path.Combine(dir, candidate);
                if (File.Exists(path))
                {
                    return path;
                }
            }
            string[] spm = Directory.GetFiles(dir, "*.model");
            if (spm.Length > 0)
            {
                return spm[0];
            }
        }
        throw new FileNotFoundException($"A Gemma-3 text encoder needs its SentencePiece tokenizer (tokenizer.model) next to the checkpoint (searched: {string.Join(", ", dirs)}).");
    }
}
