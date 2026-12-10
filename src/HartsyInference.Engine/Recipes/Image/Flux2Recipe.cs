using HartsyInference.Engine.Planning.Memory;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.HuggingFace;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

using HartsyInference.Engine.Features;
using HartsyInference.Engine.Variants;
using HartsyInference.Core.Runtime;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Flux.2 recipe (BFL; Klein 4B / Klein 9B / Dev). Variant comes from <see cref="Flux2Variants"/>, which reads the transformer's hidden size (3072 → Klein 4B, 4096 → Klein 9B, 6144 → Dev). Lifted from the SwarmUI backend's <c>Flux2Loader</c>: the checkpoint is the transformer; the matching text encoder — Qwen3-4B (<see cref="SideModels.Qwen3_4B"/>), Qwen3-8B (<see cref="SideModels.Qwen3_8B"/>), or Mistral-Small-3 (<see cref="SideModels.MistralSmallFlux2"/>) — and the Flux.2 VAE (<see cref="SideModels.Flux2Vae"/>, 32-channel latent + BatchNorm stats) resolve as side models. Constructs and drives through <see cref="Flux2RecipePipeline"/>.</summary>
public sealed class Flux2Recipe : IArchitectureRecipe
{
    /// <summary>Refuses the CFG-parallel, DiT-shard and context-parallel placements before the memory report (see IArchitectureRecipe).</summary>
    public bool RefusesUnhonouredPlacements => true;

    /// <summary>Flux.2 Dev system prompt — verbatim from ComfyUI <c>comfy/text_encoders/flux.py</c> (the newline mid-sentence is in the original).</summary>
    private const string MistralDevSystemPrompt =
        "You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object\nattribution and actions without speculation.";

    /// <inheritdoc/>
    public string Name => "flux2";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["llm"], Format = "text",
        Supports = ["regions", "text-rendering"], Guide = "docs/prompting/flux-2.md",
    };

    /// <inheritdoc/>
    /// <remarks>The guide's negative evidence is the diffusers Klein pipeline, which passes an empty negative, and the Klein builds are
    /// the engine's guidance-free ones. It states nothing for Dev, nor for a Base Klein run with guidance, so only Klein 4B and 9B say none.</remarks>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) =>
        variant is null ? Prompt
        : Flux2Variants.IsIrisZ(variant) || Flux2Variants.IsOpenVisionBanana(variant) ? Prompt!.ArchitectureOnly()
        : variant.Is(Flux2Variants.Klein4B) || variant.Is(Flux2Variants.Klein9B) ? Prompt! with { Negative = "none" }
        : Prompt;

    /// <inheritdoc/>
    /// <remarks>Flux.2's BN-style latent normalization is applied at the pipeline boundary; the encode-side inverse already lives in Flux2Pipeline.
    /// <para><see cref="ImageFeatures.Regional"/> added 2026-08-11 (Tier 3.7): <see cref="Flux2Transformer"/>'s double/single blocks
    /// gained an <c>attnBias</c> slot (mirroring <see cref="FluxTransformer"/>'s), wired through <see cref="Flux2Pipeline.GenerateFromTokens"/>
    /// and <see cref="Flux2RecipePipeline.BuildRegionalPlan"/> — real-weight verified with a two-region prompt.</para></remarks>
    public ImageFeatures Supports => ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.Regional | ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed | ImageFeatures.Refiner | ImageFeatures.Lora
        // Declared only because Flux2RecipePipeline builds a ScheduledPrompt and Flux2Pipeline selects per step.
        // The bit is what keeps <alternate:>/<fromto[N]:> in the prompt at all, so declaring it without consuming
        // one would hand the encoder the literal tag text as prose.
        | ImageFeatures.PromptScheduling;

    /// <summary>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>: every Flux.2 text stack — Klein's Qwen3, the
    /// 8B Klein and Dev's Mistral — disables weights in ComfyUI, so the prompt is encoded at weight 1 and each token's
    /// cond row is scaled afterwards. Nothing is trimmed off this family's encoder output, so the alignment offset
    /// is 0.</summary>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting => Diffusion.Prompting.PromptWeightingMode.CondScale;

    /// <inheritdoc/>
    /// <remarks>Open Vision Banana's task prompts carry parentheses, brackets and braces as text and reach the encoder verbatim, so it
    /// applies no weighting and must not advertise it.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeightingFor(ResolvedModelVariant? variant) =>
        Flux2Variants.IsOpenVisionBanana(variant) ? Diffusion.Prompting.PromptWeightingMode.None : PromptWeighting;

    /// <inheritdoc/>
    /// <remarks>The two Klein 9B builds only. Their pipeline has no masked denoise, which a <c>&lt;segment:&gt;</c> pass is made of, so the tag is
    /// refused even where the pass would have been skipped (no CLIPSeg model, no match): whether it runs is not known this early.</remarks>
    public string? PromptRefusalFor(ResolvedModelVariant? variant, string prompt)
    {
        if (variant is null || !Flux2Variants.IsKlein9B(variant))
            return null;
        string family = variant.Variant.DisplayName;
        if (SegmentRefinement.HasSegmentParts(prompt))
            return $"{family} has no inpaint, which <segment:> refinement needs; remove the <segment:> parts from the prompt.";
        return Flux2EditRecipePipeline.RegionRefusal(family, prompt);
    }

    /// <inheritdoc/>
    /// <remarks>Matches the Klein catalog ids as well: the registry resolves a catalog entry by its id. The variant still comes from the
    /// transformer's hidden size, except the 9B base build, which its id names (<see cref="Flux2Variants.KleinBase9B"/>).</remarks>
    public bool Matches(string familyId) =>
        string.Equals(familyId, "flux2", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "flux2-klein-4b", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "flux2-klein-9b", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "flux2-klein-base-9b", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, Flux2Variants.OpenVisionBanana4B.Id, StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, Flux2Variants.OpenVisionBanana9B.Id, StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "iris-z-small", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, "iris-z-big", StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    /// <remarks>Only the Klein 9B and Open Vision Banana builds place their DiT through the streaming scope
    /// (<see cref="Flux2EditPipeline"/>). The plain
    /// FLUX.2 and Iris-Z pipelines preload the whole DiT, so they declare nothing and the family-level answer stays none.</remarks>
    public MemoryCapabilities MemorySupportsFor(ResolvedModelVariant? variant) =>
        Flux2Variants.RunsEditPipeline(variant) ? MemoryCapabilities.BlockStreaming : MemoryCapabilities.None;

    /// <inheritdoc/>
    /// <remarks>The edit-pipeline builds only: the activation term is <see cref="Flux2EditPipeline.ActivationReserveBytes"/>, the formula the
    /// pipeline hands its block placement, for the prompt and two grids (the target and the photo) at the size the pipeline runs
    /// (<see cref="Flux2EditRecipePipeline.ReferenceSize"/>). The release is FP32 and is held at F16, so the weights are sized at F16.</remarks>
    public Planning.Memory.RecipeMemoryModel? DescribeMemoryFor(ResolvedModelVariant? variant, CheckpointHeader header)
    {
        if (!Flux2Variants.RunsEditPipeline(variant))
        {
            return null;
        }
        // A reference answer is the photo's size, capped at one megapixel; Klein's text-to-image runs one grid at the size asked for.
        bool textToImage = Flux2Variants.IsKlein9B(variant);
        Flux2Config config = Flux2Variants.ConfigFor(variant!);
        return new Planning.Memory.RecipeMemoryModel
        {
            DenoiserActivationBytes = request =>
            {
                (int width, int height) = Flux2EditRecipePipeline.ReferenceSize(request.Width, request.Height);
                long gridTokens = GridTokens(width, height);
                long imageTokens = textToImage ? Math.Max(2 * gridTokens, GridTokens(request.Width, request.Height)) : 2 * gridTokens;
                // No transformer is loaded when a plan is made; the load reads this same knob to pick the block loop's dtype.
                return Flux2EditPipeline.ActivationReserveBytes(Flux2EditRecipePipeline.PromptTokens, imageTokens, config,
                    EngineKnobs.DitF16.Value);
            },
            DenoiserLoadedDType = stored => LoadedDType(variant!, stored),
            // The build in use now, as the load picks it: the three Qwen3-8B builds hold different amounts.
            TextEncoder = TextEncoderFor(config, variant!).Files,
            Vae = SideModels.Flux2Vae,
        };

        long GridTokens(int width, int height) =>
            (long)Math.Max(1, width / config.VaeDownscaleFactor) * Math.Max(1, height / config.VaeDownscaleFactor);
    }

    /// <inheritdoc/>
    /// <remarks>Every build narrows its DiT into F16 copies at load (<see cref="LoadedDType"/>) and opens the checkpoint with the default
    /// options, which unpack NVFP4 to F16. The text encoder opens for an NVFP4 consumer: fp8 copies on a card without FP4 tensor cores.
    /// Only Open Vision Banana's copies were checked against measured runs, so only they refuse; every other build warns.</remarks>
    public HostMemoryModel? DescribeHostMemoryFor(ResolvedModelVariant? variant) => new()
    {
        DenoiserCopiedAs = stored => LoadedDType(variant, stored),
        DenoiserNvfp4As = DType.F16,
        TextEncoderNvfp4As = DType.F8E4M3,
        Refuses = Flux2Variants.IsOpenVisionBanana(variant),
    };

    /// <summary>The length the Qwen3 tokenizer pads every prompt to (diffusers' <c>max_sequence_length</c>).</summary>
    public const int QwenPromptTokens = 512;

    /// <summary>What the Iris-Z builds apply: the init image is a given grid (the photo for <c>depth</c>, the depth map for
    /// <c>paint</c>), never a noised start, and LoRAs merge as for their FLUX.2 bases. Image-to-image, inpaint, regions,
    /// prompt scheduling and the refiner are not part of the model.</summary>
    public const ImageFeatures IrisZSupports = ImageFeatures.RefEdit | ImageFeatures.Lora;

    /// <summary>Iris-Z-small's official generation settings (speridlabs/iris-z model card): 50 steps, true CFG 4.0.</summary>
    public static ImageDefaults IrisZSmallDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 4.0f, Width = 1024, Height = 1024 };

    /// <summary>Iris-Z-big's official generation settings (speridlabs/iris-z model card): 50 steps, true CFG 3.5.</summary>
    public static ImageDefaults IrisZBigDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 3.5f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageFeatures SupportsFor(ResolvedModelVariant? variant) =>
        Flux2Variants.IsIrisZ(variant) ? IrisZSupports : Flux2Variants.RunsEditPipeline(variant) ? EditPipelineSupports : Supports;

    /// <summary>What the builds on <see cref="Flux2EditPipeline"/> (Klein 9B, Open Vision Banana) apply: the photo is a reference the DiT
    /// reads at full strength (never a noised start), and LoRAs merge as for Klein 4B. Strength-based image-to-image, inpaint, regions,
    /// prompt scheduling and the refiner are not part of that pipeline.</summary>
    public const ImageFeatures EditPipelineSupports = ImageFeatures.RefEdit | ImageFeatures.Lora;

    /// <summary>Open Vision Banana's published sampling: 28 steps, CFG 3.5, seed 0, input size capped at 1 MP (README quickstart,
    /// FunAILab/Open-Vision-Banana). Perception outputs carry no creative variation, so these are the values every task uses.</summary>
    public static ImageDefaults OpenVisionBananaDefaults { get; } = new ImageDefaults { Steps = 28, CfgScale = 3.5f, Width = 1024, Height = 1024 };

    /// <summary>Flux.2 Dev's official sampling settings: 50 steps at guidance 3.5, 1024x1024 (SwarmUI <c>Model Support.md</c>, Flux.2: Flux Guidance defaults to 3.5, 4 is the optional tweak); the distilled Klein variants narrow this via <see cref="DefaultsFor"/>.</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Revision = 2, Steps = 50, CfgScale = 3.5f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <summary>Flux.2 Klein's sampling settings: 8 steps, guidance-free (CFG 1.0), SwarmUI's settings for the distilled
    /// Klein checkpoints (<c>Model Support.md</c>, Flux.2 Klein), which carry no guidance embedding. <see cref="Flux2RecipePipeline"/> does not read CfgScale yet.</summary>
    public static ImageDefaults KleinDefaults { get; } = new ImageDefaults { Revision = 2, Steps = 8, CfgScale = 1.0f, Width = 1024, Height = 1024 };

    /// <summary>FLUX.2 Klein Base 9B's model-card sampling: 50 steps, true CFG 4.0. SwarmUI documents "high step counts" and CFG "eg 7"
    /// for the base builds without a step number, so the card's values are used.</summary>
    public static ImageDefaults KleinBaseDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 4.0f, Width = 1024, Height = 1024 };

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => Flux2Variants.Catalog;

    /// <inheritdoc/>
    /// <remarks>Keyed on the variant's guidance embedding, the property that makes Klein guidance-free, so a variant added
    /// to <see cref="Flux2Variants"/> gets the right defaults without a second list here.</remarks>
    public ImageDefaults DefaultsFor(ResolvedModelVariant? variant)
    {
        if (variant is null)
        {
            return FamilyDefaults;
        }
        if (Flux2Variants.IsIrisZ(variant))
        {
            return variant.Is(Flux2Variants.IrisZSmall) ? IrisZSmallDefaults : IrisZBigDefaults;
        }
        if (Flux2Variants.IsOpenVisionBanana(variant))
        {
            return OpenVisionBananaDefaults;
        }
        if (variant.Is(Flux2Variants.KleinBase9B))
        {
            return KleinBaseDefaults;
        }
        return Flux2Variants.ConfigFor(variant).GuidanceEmbed ? FamilyDefaults : KleinDefaults;
    }

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        UnhonouredBackends.Refuse(context, "FLUX.2", warn: false);
        // TODO(E-IMG-4/5): split-file / user overrides from ImageRequest.Components, and img2img are deferred —
        // this ports the text-to-image core.
        // IDisposable, not SafeTensorsLoader: the text encoder now opens through CheckpointSource. Same widening
        // a66afece made for MiniMax-H3 — a foreach over the narrower type compiles and throws at teardown.
        List<IDisposable> loaders = new List<IDisposable>();
        IDisposable? checkpoint = null;
        // Handed to the recipe pipeline on success; released here when construction fails part-way.
        MergedLoraStack? loraStack = null;
        Flux2Transformer? transformer = null;
        LlamaStyleEncoder? encoder = null;
        Qwen3Tokenizer? qwenTokenizer = null;
        ErnieTokenizer? mistralTokenizer = null;
        try
        {
            // One container for either format: a Flux.2 GGUF is a repack of this same file and keeps its BFL key
            // names, so nothing below needs to know which one arrived. Quantized tensors stay packed and dequantize
            // transiently per GEMM.
            // A sharded release (Iris-Z ships a transformer index and its shards) opens as one key set.
            IReadOnlyList<string> files = HfCheckpointDirectory.CheckpointFiles(context.CheckpointPath);
            CheckpointSource source = files.Count == 1 ? CheckpointSource.Open(files[0]) : CheckpointSource.OpenShards(files);
            checkpoint = source;
            // Pre-cast BF16 → F16 on CPU (F16 keeps the same footprint as BF16 and F16↔F32 is supported on every op).
            // Quantized tensors stay native — they dequant transiently per-GEMM elsewhere, and a plain CastTo throws
            // for quantized dtypes (needs GgufDequantizer instead).
            // Resolved before the cast: Open Vision Banana ships fp32 shards, which would sit at twice the bf16 footprint.
            ResolvedModelVariant variant = context.ResolveVariant(Flux2Variants.Catalog);
            Flux2Config config = Flux2Variants.ConfigFor(variant);
            Logs.Info($"[Flux2Recipe] Architecture: hidden={config.HiddenSize}, depth={config.Depth} double + {config.DepthSingleBlocks} single → {DescribeConfig(config)}.");

            int mlpInner = (int)(config.HiddenSize * config.MlpRatio);
            Flux2CheckpointConverter converter = new Flux2CheckpointConverter(config.HiddenSize, mlpInner);
            Dictionary<string, Tensor> converted = converter.ConvertTransformer(source.Weights, tensor => NarrowOnLoad(variant, tensor));
            // Taken before the quant pass, which may swap in widened copies: what still reads the file is decided by the weights it read.
            Tensor[] loaded = [.. converted.Values];
            // context.TransformerBackends is the primary alone: UnhonouredBackends.Refuse above rejected every other transformer placement.
            // Any quant this backend has no packed-weight kernel for widens here rather than failing inside the
            // first GEMM, minutes into a generation.
            QuantizedWeightPolicy.PreparedWeights prepared =
                QuantizedWeightPolicy.PrepareForBackends(converted, context.TransformerBackends);
            // Tracked before the source can be released, so a failure there or further down frees the widened copies.
            checkpoint = new CompositeDisposable(source, prepared);
            checkpoint = ReleaseUnborrowedSource(source, loaded, prepared);

            // The release's empty-prompt tensor loads first: it can need a download, and nothing heavier exists yet to strand.
            Tensor? irisEmptyPrompt = Flux2Variants.IsIrisZ(variant) ? LoadIrisZEmptyPrompt(context, variant, loaders) : null;

            transformer = new Flux2Transformer(config);
            if (irisEmptyPrompt is not null || Flux2Variants.RunsEditPipeline(variant))
            {
                // An Iris-Z, Klein 9B or Open Vision Banana transformer is released with the loaders: neither captures a step graph, so
                // nothing outlives the pipeline. The plain FLUX.2 pipelines keep theirs alive as before: its fixed buffers back
                // a captured step graph.
                loaders.Add(transformer);
            }
            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = converted },
                "Flux2Recipe");
            transformer.LoadWeights(converted);
            converted.Clear();

            // Resolve + load the variant's text encoder. Opened through the container so any nvfp4 groups land where
            // the backend can use them — packed on a card that multiplies them natively, at fp8 elsewhere (the
            // fp4-mixed Qwen3-8B is 173 nvfp4 groups plus 76 fp8; the F16 expansion costs ~3 GB more for no accuracy the
            // fp8 GEMM path does not already give). The container also OWNS what it allocates, which the raw loader route
            // did not: LlamaStyleEncoder.Dispose never frees projection tensors, so every dequantized weight leaked.
            (LlamaStyleEncoderConfig encoderConfig, SideModelSet encoderFiles, SideModelChoice? encoderChoice) = TextEncoderFor(config, variant);
            // A side model with several builds loads the one in use; an install that holds only the older build keeps it.
            SideModelSelection? encoderBuild = encoderChoice is null
                ? null
                : ModelDownloader.EnsureSideModelSetAsync(encoderChoice, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            IReadOnlyList<string> encoderPaths = encoderBuild?.Paths
                ?? ModelDownloader.EnsureSideModelSetAsync(encoderFiles, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            Logs.Info($"[Flux2Recipe] Text encoder: {string.Join(" + ", encoderPaths.Select(Path.GetFileName))}"
                + (encoderBuild is null ? "." : $", build {encoderBuild.Describe()}."));
            // A shard set folds its companions once over the whole: a weight and its scale may sit in different shards.
            CheckpointSource encoderSource = CheckpointSource.OpenShards(
                encoderPaths, CheckpointOpenOptions.ForNvfp4Consumer(context.Backend));
            loaders.Add(encoderSource);
            Dictionary<string, Tensor> qwenRaw = new Dictionary<string, Tensor>(encoderSource.Weights, StringComparer.Ordinal);

            // LoadWeights runs the raw dict through TextEncoderQuantNormalizer (folds fp8 weight_scale companions,
            // dequantizes U8-packed NVFP4, drops .comfy_quant blobs) — hand it the RAW dict, do not pre-cast.
            encoder = new LlamaStyleEncoder(encoderConfig);
            encoder.LoadWeights(qwenRaw);

            // Flux.2 VAE (distinct from Flux.1's ae): 32-channel latent + BatchNorm running stats stored alongside.
            string vaePath = ModelDownloader.EnsureSideModelAsync(SideModels.Flux2Vae, onProgress: null, context.Cancel).GetAwaiter().GetResult();
            Flux2VaeComponents vae = Flux2VaeComponents.Load(vaePath, "Flux2Recipe");
            loaders.Add(vae);

            // Tokenizer: Klein → embedded Qwen3 vocab/merges; Dev → Mistral tekken (HF tokenizer.json).
            if (config.TextEncoderType == Flux2TextEncoderType.Mistral)
            {
                string mistralTokPath = EnsureMistralTokenizerJson();
                Logs.Info($"[Flux2Recipe] Loading Mistral tekken tokenizer: {Path.GetFileName(mistralTokPath)}.");
                mistralTokenizer = new ErnieTokenizer(mistralTokPath);
            }
            else
            {
                qwenTokenizer = new Qwen3Tokenizer(maxLength: QwenPromptTokens);
            }

            if (irisEmptyPrompt is not null)
            {
                if (vae.Encoder is null)
                {
                    throw new NotSupportedException("Iris-Z needs the FLUX.2 VAE encoder; the VAE file found is decode-only.");
                }
                IrisZPipeline irisPipeline = new IrisZPipeline(
                    context.Backend, encoder, transformer, vae.Decoder, vae.Encoder, vae.BnMean, vae.BnVar, config, irisEmptyPrompt,
                    IrisZSkyCeiling(variant), TextEncoderLayers(config));
                Logs.Info($"[Flux2Recipe] Iris-Z ready ({DescribeConfig(config)}).");
                return new IrisZRecipePipeline(irisPipeline,
                    new Flux2PromptTokenizer(config, qwenTokenizer, mistralTokenizer, MistralDevSystemPrompt), IrisZSkyCeiling(variant),
                    variant.Id, qwenTokenizer, mistralTokenizer, encoder, loaders, checkpoint, loraStack);
            }

            if (Flux2Variants.RunsEditPipeline(variant))
            {
                if (vae.Encoder is null)
                {
                    throw new NotSupportedException(
                        $"{variant.Variant.DisplayName} reads a reference photo through the FLUX.2 VAE encoder; the VAE file found is decode-only.");
                }
                // bnEps is the VAE's batch_norm_eps (1e-4 in the FLUX.2 VAE config), which diffusers' pipeline reads.
                Flux2EditPipeline editPipeline = new Flux2EditPipeline(
                    context.Backend, encoder, transformer, vae.Decoder, vae.Encoder, vae.BnMean, vae.BnVar, config,
                    TextEncoderLayers(config), bnEps: 1e-4f);
                Logs.Info($"[Flux2Recipe] {variant.Variant.DisplayName} ready ({DescribeConfig(config)}, {variant.Id}).");
                return new Flux2EditRecipePipeline(editPipeline, qwenTokenizer!, variant.Id, encoder, loaders, checkpoint, loraStack)
                {
                    Family = variant.Variant.DisplayName,
                    // Klein takes ordinary prompts, emphasis included; a task prompt reaches the encoder verbatim.
                    PromptTokenizer = Flux2Variants.IsKlein9B(variant)
                        ? new Flux2PromptTokenizer(config, qwenTokenizer, mistralTokenizer, MistralDevSystemPrompt) : null,
                    TextEncoderBuild = encoderBuild?.Describe(),
                };
            }

            Flux2Pipeline pipeline = new Flux2Pipeline(
                context.Backend, encoder, transformer, vae.Decoder, vae.Encoder,
                vae.BnMean, vae.BnVar, config,
                hiddenLayers: null,
                bnEps: 1e-5f);
            Logs.Info($"[Flux2Recipe] Flux.2 ready ({DescribeConfig(config)}).");
            return new Flux2RecipePipeline(
                pipeline, config, qwenTokenizer, mistralTokenizer, MistralDevSystemPrompt, encoder, loaders, checkpoint, loraStack)
            {
                TextEncoderBuild = encoderBuild?.Describe(),
            };
        }
        catch (Exception ex)
        {
            Logs.Error("[Flux2Recipe] Construction failed.", ex);
            // Every handle is released even if one throws; the LoRA stack goes last, it owns the merged weights.
            new CompositeDisposable([qwenTokenizer, mistralTokenizer, encoder, transformer, .. loaders, checkpoint, loraStack]).Dispose();
            throw;
        }
    }

    /// <summary>The dtype a checkpoint tensor is held in after load: BF16 narrows to F16 (same footprint, supported by every op),
    /// and an Open Vision Banana FP32 tensor does too, since its release is fp32 and was trained and evaluated in bf16, so a 4B
    /// DiT stays 7.75 GB resident instead of 15.5 GB. Everything else, quantized tensors included, is kept as read.</summary>
    internal static DType LoadedDType(ResolvedModelVariant? variant, DType stored) =>
        stored == DType.BF16 || (stored == DType.F32 && Flux2Variants.IsOpenVisionBanana(variant)) ? DType.F16 : stored;

    /// <summary>What holds the loaded DiT's memory: <paramref name="prepared"/> alone once no loaded weight borrows from the source.</summary>
    /// <remarks>Call with every weight the transformer loads: a partial list would close a file that a missing weight still reads. A weight
    /// borrows when it is one of the source's own tensors (which catches the source-owned decodes), any view of a file mapping, or a
    /// quantized weight: a split copies the packed rows, but the scales in its <see cref="Tensor.QuantInfo"/> stay the source's.</remarks>
    internal static IDisposable ReleaseUnborrowedSource(CheckpointSource source, IReadOnlyCollection<Tensor> loaded, IDisposable prepared)
    {
        if (loaded.Count == 0)
            throw new InvalidOperationException("No loaded weights were given: the borrow check needs every one.");
        HashSet<Tensor> stored = new(source.Weights.Values, ReferenceEqualityComparer.Instance);
        foreach (Tensor weight in loaded)
        {
            if (stored.Contains(weight) || weight.QuantInfo is not null || MappedTensorReads.IsMappedView(weight))
            {
                return new CompositeDisposable(source, prepared);
            }
        }
        // Every weight was narrowed into a copy; a held mapping would crowd the text encoder's file out of the page cache.
        source.Dispose();
        return prepared;
    }

    /// <summary>The tensor as <see cref="LoadedDType"/> holds it: <paramref name="tensor"/> itself when its dtype is kept,
    /// otherwise a fresh owned allocation, never a view of it.</summary>
    internal static Tensor NarrowOnLoad(ResolvedModelVariant variant, Tensor tensor)
    {
        DType target = LoadedDType(variant, tensor.DType);
        return target == tensor.DType ? tensor : tensor.CastTo(target);
    }

    /// <summary>The LlamaStyleEncoder preset and the side model for the variant, with the choice of builds when it has one.
    /// Klein 4B: Qwen3-4B. Klein 9B and Open Vision Banana 9B: Qwen3-8B, the build <see cref="SideModels.Qwen3_8B"/> has in use
    /// (FP8 unless <c>numerics.flux2Qwen8bEncoder</c> names another, or only the fp4-mixed file is on disk). Iris-Z-small: the
    /// fp4-mixed Qwen3-8B. Dev and Iris-Z-big: Mistral-Small-3.</summary>
    internal static (LlamaStyleEncoderConfig Encoder, SideModelSet Files, SideModelChoice? Choice) TextEncoderFor(
        Flux2Config config, ResolvedModelVariant variant)
    {
        return config.HiddenSize switch
        {
            3072 => (LlamaStyleEncoderConfig.Qwen3_4B, SideModelSet.Of(SideModels.Qwen3_4B), null),
            // Iris-Z-small keeps the build it was wired with until its reference's encoder has been compared.
            4096 when Flux2Variants.IsIrisZ(variant) =>
                (LlamaStyleEncoderConfig.Qwen3_8B, SideModelSet.Of(SideModels.Qwen3_8B_Fp4Mixed), null),
            4096 => (LlamaStyleEncoderConfig.Qwen3_8B, SideModels.Qwen3_8B.Selected.Set, SideModels.Qwen3_8B),
            6144 => (LlamaStyleEncoderConfig.MistralSmall3, SideModelSet.Of(SideModels.MistralSmallFlux2), null),
            _ => throw new NotSupportedException(
                $"Flux.2 {DescribeConfig(config)} (hidden={config.HiddenSize}) is not a recognized variant. Expected hidden ∈ {{3072, 4096, 6144}}."),
        };
    }

    /// <summary><paramref name="meta"/> with the text encoder build recorded under <c>text_encoder_build</c> when there is one to
    /// record, so two results made with different builds can be told apart.</summary>
    internal static Dictionary<string, string> WithTextEncoderBuild(string? build, Dictionary<string, string> meta)
    {
        if (build is not null)
        {
            meta["text_encoder_build"] = build;
        }
        return meta;
    }

    /// <summary>The sky ceiling each Iris-Z build was trained with (its <c>config.json</c>): Iris-Z-big keeps the top of
    /// the range for sky, Iris-Z-small has no sky class.</summary>
    private static float IrisZSkyCeiling(ResolvedModelVariant variant) => variant.Is(Flux2Variants.IrisZBig) ? 0.95f : 1.0f;

    /// <summary>The text-encoder taps the reference uses: 10/20/30 for Mistral-Small-3, 9/18/27 for Qwen3.</summary>
    private static int[] TextEncoderLayers(Flux2Config config) =>
        config.TextEncoderType == Flux2TextEncoderType.Mistral ? [10, 20, 30] : [9, 18, 27];

    /// <summary>Loads the release's <c>empty_prompt</c> tensor as F32: the file beside the checkpoint when it is there, the
    /// variant's side model otherwise. Whatever keeps it alive joins <paramref name="loaders"/>.</summary>
    private static Tensor LoadIrisZEmptyPrompt(RecipeContext context, ResolvedModelVariant variant, List<IDisposable> loaders)
    {
        ModelAsset asset = variant.Is(Flux2Variants.IrisZBig) ? SideModels.IrisZBigEmptyPrompt : SideModels.IrisZSmallEmptyPrompt;
        string? folder = Directory.Exists(context.CheckpointPath) ? context.CheckpointPath : Path.GetDirectoryName(context.CheckpointPath);
        string beside = Path.Combine(folder ?? "", asset.FileName);
        string path = File.Exists(beside)
            ? beside
            : ModelDownloader.EnsureSideModelAsync(asset, onProgress: null, context.Cancel).GetAwaiter().GetResult();
        CheckpointSource source = CheckpointSource.Open(path);
        loaders.Add(source);
        if (!source.Weights.TryGetValue("empty_prompt", out Tensor? stored))
        {
            throw new InvalidDataException($"'{path}' has no 'empty_prompt' tensor.");
        }
        Tensor emptyPrompt = TensorCasts.EnsureF32(stored);
        if (!ReferenceEquals(emptyPrompt, stored))
        {
            loaders.Add(emptyPrompt);
        }
        return emptyPrompt;
    }

    private static string DescribeConfig(Flux2Config config)
    {
        if (config.ModalityCount > 0)
        {
            return config.HiddenSize == 4096 ? "Iris-Z-small" : "Iris-Z-big";
        }
        return config.HiddenSize switch
        {
            3072 => "Klein 4B",
            4096 => "Klein 9B",
            6144 => "Dev (32B)",
            _ => $"unknown variant (hidden={config.HiddenSize})",
        };
    }

    /// <summary>Ensures the Mistral-Small-3 HF tokenizer.json is present under the models root, downloading the official conversion on first use (Flux.2 Dev only).</summary>
    private static string EnsureMistralTokenizerJson()
    {
        string path = ModelFolders.Under(RepoPaths.ModelsRoot(), ModelFolders.TextEncoders, "mistral3_flux2_tokenizer.json");
        if (!File.Exists(path))
        {
            Logs.Info("[Flux2Recipe] Downloading Mistral tokenizer.json (unsloth/Mistral-Small-3.1-24B-Instruct-2503)...");
            using HuggingFaceClient client = new HuggingFaceClient();
            client.DownloadFileAsync("unsloth/Mistral-Small-3.1-24B-Instruct-2503", "tokenizer.json", path, progress: null, sha256: null, CancellationToken.None)
                .GetAwaiter().GetResult();
        }
        return path;
    }
}
