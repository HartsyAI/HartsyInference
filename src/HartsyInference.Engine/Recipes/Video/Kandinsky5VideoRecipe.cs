using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video.Pipelines;

using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Kandinsky 5.0 T2V-Lite recipe (kandinskylab, ~2B video DiT): the checkpoint is the diffusers <c>Kandinsky-5.0-T2V-Lite-*-Diffusers</c> folder — a <c>transformer/</c> shard directory plus a bundled <c>vae/</c> shard that is the shared <see cref="HunyuanVideoVaeDecoder"/> in diffusers naming (per <c>Kandinsky5VideoGenerationTests</c>) — while the dual text stack (Qwen2.5-VL-7B sequence embeddings via <see cref="SideModels.Qwen2_5_VL_7B"/> + CLIP-L pooled via <see cref="SideModels.ClipL"/>) resolves as side models, reusing the exact live-encode path <see cref="Image.Kandinsky5Recipe"/> verified for T2I (<see cref="Kandinsky5TextEncoding"/>). Unlike the T2I checkpoint test's pre-computed embeddings, this recipe encodes the request's own prompt live.</summary>
public sealed class Kandinsky5VideoRecipe : IVideoRecipe
{
    /// <summary>Upstream's default negative caption (kandinskylab/kandinsky-5 <c>kandinsky/t2v_pipeline.py</c>
    /// <c>negative_caption</c>). Read only when the CFG scale is above 1.</summary>
    internal const string DefaultNegativePrompt =
        "Static, 2D cartoon, cartoon, 2d animation, paintings, images, worst quality, low quality, ugly, deformed, walking backwards";

    /// <inheritdoc/>
    public string Name => "kandinsky5-video";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "video", Encoders = ["vlm", "clip"], Format = "text", Negative = "separate", Supports = [],
        Guide = "docs/prompting/kandinsky5-video.md",
    };

    /// <inheritdoc/>
    /// <remarks>Start-frame image-to-video: the first frame is VAE-encoded and pinned as latent frame 0, with
    /// only frames 1.. denoising. No end-frame conditioning in this family.</remarks>
    /// <remarks><see cref="VideoFeatures.Lora"/> added 2026-08-20. Shares <see cref="HartsyInference.Diffusion.Models.Denoisers.Kandinsky5Transformer"/> with the T2I family, so its <c>text_transformer_blocks.{i}</c> / <c>visual_transformer_blocks.{i}</c> roots need the same widened bare-root LoRA detection.</remarks>
    public VideoFeatures Supports => VideoFeatures.InitImage | VideoFeatures.Lora;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: the CLIP-L arm keeps weights, so
    /// SwarmUI's probe selects ComfyBlend. The blend is nevertheless a verified END-TO-END NO-OP —
    /// <c>Kandinsky5TEModel.encode_token_weights</c> (<c>kandinsky5.py:39-43</c>) returns the Qwen cond plus
    /// CLIP-L's POOLED vector and discards the blended hidden states. Parity is therefore to strip the emphasis
    /// and apply nothing, which <c>Kandinsky5TextEncoding.StripEmphasis</c> does; declaring the mode is what
    /// keeps the grammar out of the encoder's input text. Blending the Qwen arm would BREAK parity.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting =>
        Diffusion.Prompting.PromptWeightingMode.ComfyBlend;
    /// <inheritdoc/>
    public bool Matches(string familyId) => string.Equals(familyId, "kandinsky5-video", StringComparison.OrdinalIgnoreCase);

    /// <summary>Kandinsky-5 Video's sampling settings: 50 steps (<c>Kandinsky5VideoPipeline</c> doc comment) at CFG 1, 640x640, 73 frames @ 24fps. CFG, size and frames are SwarmUI core's (<c>WorkflowGenerator.cs</c> Kandinsky 5 branch: CFG 1; class <c>kandinsky5-video-lite</c>/<c>-pro</c>: 640x640; <c>WorkflowGeneratorModelSupport.cs</c>: 73 frames). The docs give CFG 5 for the regular models and 1 for the distilled ones.</summary>
    public VideoDefaults Defaults { get; } = new VideoDefaults { Revision = 2, Steps = 50, CfgScale = 1.0f, Width = 640, Height = 640, Frames = 73, Fps = 24 };

    /// <inheritdoc/>
    public VideoConstraints Constraints { get; } = new VideoConstraints { Frames = FrameGrid.StepPlusOne(4, FrameNormalization.SnapNearest) };

    /// <inheritdoc/>
    public IVideoRecipePipeline Construct(RecipeContext context)
    {
        // TODO(E-IMG-4/5): a VideoRequest.Components Qwen2.5-VL / CLIP-L / VAE override is still deferred.
        string transformerDir = ResolveTransformerDir(context.CheckpointPath);
        string vaeDir = Path.Combine(Path.GetDirectoryName(transformerDir.TrimEnd('/', '\\'))!, "vae");
        List<IDisposable> loaders = new List<IDisposable>();
        try
        {
            Logs.Info($"[Kandinsky5VideoRecipe] Loading video transformer: {transformerDir}.");
            (Kandinsky5CheckpointConverter.ConvertedWeights converted, CheckpointSource transformerSource) = Kandinsky5CheckpointConverter.LoadTransformer(transformerDir);
            loaders.Add(transformerSource);
            if (converted.Transformer.Count == 0)
            {
                throw new InvalidOperationException($"Kandinsky 5 Video checkpoint '{transformerDir}' has no transformer weights.");
            }

            // BF16 -> F16 (native F16 GEMM), matching the T2I recipe and Kandinsky5VideoGenerationTests.
            Kandinsky5Config config = DetectConfig(converted.Transformer);
            Dictionary<string, Tensor> transformerWeights = VaePrecisionHelper.CastWeights(converted.Transformer, [DType.BF16], DType.F16);
            Kandinsky5Transformer transformer = new Kandinsky5Transformer(config);
            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            MergedLoraStack? loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = transformerWeights },
                "Kandinsky5VideoRecipe");
            transformer.LoadWeights(transformerWeights);

            Logs.Info($"[Kandinsky5VideoRecipe] Loading HunyuanVideo VAE (diffusers naming): {vaeDir}.");
            (Dictionary<string, Tensor> vaeWeightsRaw, CheckpointSource vaeSource) = Kandinsky5CheckpointConverter.LoadHunyuanVideoVae(vaeDir);
            loaders.Add(vaeSource);
            Dictionary<string, Tensor> vaeWeights = VaePrecisionHelper.CastWeights(vaeWeightsRaw, [DType.BF16], DType.F16);
            HunyuanVideoVaeDecoder vae = new HunyuanVideoVaeDecoder();
            vae.LoadWeights(vaeWeights);

            string qwenPath = ModelDownloader.EnsureSideModelAsync(SideModels.Qwen2_5_VL_7B, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            SafeTensorsLoader qwenLoader = new SafeTensorsLoader();
            qwenLoader.Load(qwenPath);
            loaders.Add(qwenLoader);
            LlamaStyleEncoder qwen = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen2_5_VL_7B);
            qwen.LoadWeights(qwenLoader.GetAllTensors());

            string clipPath = ModelDownloader.EnsureSideModelAsync(SideModels.ClipL, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            SafeTensorsLoader clipLoader = new SafeTensorsLoader();
            clipLoader.Load(clipPath);
            loaders.Add(clipLoader);
            ClipTextEncoder clipL = new ClipTextEncoder(ClipTextEncoderConfig.SdxlClipL);
            clipL.LoadWeights(LoaderClipUtils.StripClipPrefix(clipLoader.GetAllTensors(), "clip_l", 0), prefix: "text_model");

            // Encoder half from the same vae/ shard — this is what turns on the I2V path (EncodeFirstFrame).
            HunyuanVideoVaeEncoder? vaeEncoder = null;
            if (vaeWeights.ContainsKey("encoder.conv_in.conv.weight") || vaeWeights.ContainsKey("encoder.conv_in.weight"))
            {
                vaeEncoder = new HunyuanVideoVaeEncoder();
                vaeEncoder.LoadWeights(vaeWeights);
            }
            else
            {
                Logs.Info("[Kandinsky5VideoRecipe] VAE shard is decode-only — image-to-video will be refused for this checkpoint.");
            }

            Kandinsky5VideoPipeline pipeline = new Kandinsky5VideoPipeline(context.Backend, transformer, vae, config, vaeEncoder);
            Logs.Info("[Kandinsky5VideoRecipe] Kandinsky 5 T2V-Lite ready (Qwen2.5-VL + CLIP-L live encode).");
            return new Kandinsky5VideoRecipePipeline(pipeline, qwen, clipL, new Qwen2Tokenizer(), new ClipTokenizer(), context.Backend, transformer, loaders, loraStack);
        }
        catch (Exception ex)
        {
            Logs.Error("[Kandinsky5VideoRecipe] Construction failed.", ex);
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
            throw;
        }
    }

    /// <summary>Picks the Lite-2B vs. Pro-19B preset from the loaded weights, mirroring the weight-derived detection <c>WanConfigDetector</c> uses for Wan's variants. <c>text_embeddings.in_layer.weight</c> is a Linear projection from the shared 3584-wide Qwen2.5-VL input to <see cref="Kandinsky5Config.ModelDim"/> (1792 Lite / 4096 Pro) — its output dim (<c>Shape[0]</c>, PyTorch's <c>[out_features, in_features]</c> convention) is decisive without needing any other tensor. Falls back to Lite with a warning for an unrecognized dim rather than throwing — Lite is the only preset with real-weight validation (<see cref="Kandinsky5Config.VideoPro19B"/>'s doc: "weights untested in this engine"), so silently mis-selecting it for a genuinely novel checkpoint is the same risk either preset carries.</summary>
    internal static Kandinsky5Config DetectConfig(IReadOnlyDictionary<string, Tensor> transformerWeights)
    {
        if (!transformerWeights.TryGetValue("text_embeddings.in_layer.weight", out Tensor? textProj))
        {
            Logs.Warning("[Kandinsky5VideoRecipe] 'text_embeddings.in_layer.weight' missing — cannot detect Lite vs. Pro; defaulting to Lite-2B.");
            return Kandinsky5Config.VideoLite2B;
        }
        int modelDim = (int)textProj.Shape[0];
        if (modelDim == Kandinsky5Config.VideoPro19B.ModelDim)
        {
            Logs.Info($"[Kandinsky5VideoRecipe] Detected Pro-19B (model_dim={modelDim}).");
            return Kandinsky5Config.VideoPro19B;
        }
        if (modelDim != Kandinsky5Config.VideoLite2B.ModelDim)
        {
            Logs.Warning($"[Kandinsky5VideoRecipe] Unrecognized model_dim={modelDim} (expected {Kandinsky5Config.VideoLite2B.ModelDim} Lite or {Kandinsky5Config.VideoPro19B.ModelDim} Pro) — defaulting to Lite-2B.");
        }
        return Kandinsky5Config.VideoLite2B;
    }

    /// <summary>Maps the resolved checkpoint path to the diffusers <c>transformer/</c> directory <see cref="Kandinsky5CheckpointConverter.LoadTransformer"/> expects: the catalog's primary asset resolves to the transformer shard FILE inside that folder, so a file path degrades to its parent directory; a directory is used as-is (or its own <c>transformer</c> subfolder, when it is the checkpoint root rather than the transformer folder itself).</summary>
    private static string ResolveTransformerDir(string rawPath)
    {
        if (string.IsNullOrWhiteSpace(rawPath))
        {
            throw new ArgumentException("Kandinsky 5 Video checkpoint path is empty.", nameof(rawPath));
        }
        if (File.Exists(rawPath))
        {
            return Path.GetDirectoryName(rawPath)?.Replace('\\', '/')
                ?? throw new DirectoryNotFoundException($"Kandinsky 5 Video transformer file has no parent directory: {rawPath}");
        }
        if (Directory.Exists(rawPath))
        {
            if (string.Equals(Path.GetFileName(rawPath.TrimEnd('/', '\\')), "transformer", StringComparison.OrdinalIgnoreCase))
            {
                return rawPath;
            }
            string nested = Path.Combine(rawPath, "transformer");
            return Directory.Exists(nested) ? nested : rawPath;
        }
        throw new DirectoryNotFoundException($"Kandinsky 5 Video checkpoint not found: {rawPath}");
    }
}
