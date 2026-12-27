using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;
using System.Linq;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Engine.Variants;
using HartsyInference.Core.Runtime;
using HartsyInference.ModelAssets.Metadata;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Qwen-Image recipe (Alibaba, 20B MMDiT): the checkpoint is transformer-only in the common Comfy <c>diffusion_models</c> layout, so the Qwen2.5-VL-7B text encoder (<see cref="SideModels.Qwen2_5_VL_7B"/>) and the 16-channel Qwen-Image VAE (<see cref="SideModels.QwenImageVae"/>) resolve as side models; an all-in-one file's bundled copies win when present. Lifted from the SwarmUI backend's <c>QwenImageLoader</c>; drives through <see cref="QwenImageRecipePipeline"/>.</summary>
public sealed class QwenImageRecipe : IArchitectureRecipe
{
    /// <inheritdoc/>
    public string Name => "qwen-image";

    /// <inheritdoc/>
    public PromptProfile? Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["vlm"], Format = "text", Supports = ["text-rendering"],
        Guide = "docs/prompting/qwen-image.md",
    };

    /// <inheritdoc/>
    public PromptProfile? PromptFor(ResolvedModelVariant? variant) =>
        variant is null ? Prompt
        : variant.Is(QwenImageVariants.Base) || variant.Is(QwenImageVariants.Layered) ? Prompt! with { Negative = "separate" }
        : variant.Is(QwenImageVariants.EditPlus) ? Prompt! with { Negative = "none" }
        : Prompt;

    /// <inheritdoc/>
    /// <remarks>The family-level union. The base offers classic strength-based img2img/inpaint only; the Edit variants
    /// add reference conditioning (<see cref="SupportsFor"/>), which is what makes them the only builds offering both
    /// init-image modes.</remarks>
    public ImageFeatures Supports => ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.RefEdit | ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed | ImageFeatures.Refiner | ImageFeatures.Lora | ImageFeatures.ControlNet | ImageFeatures.LayeredOutput
        // Declared only because QwenImageRecipePipeline builds a ScheduledPrompt and QwenImagePipeline selects per
        // step. The bit is what keeps <alternate:>/<fromto[N]:> in the prompt at all, so declaring it without
        // consuming one would hand the encoder the literal tag text as prose.
        | ImageFeatures.PromptScheduling;

    /// <inheritdoc/>
    /// <remarks>The init image, when present, is Picture 1; references work without it. This is the family ceiling;
    /// <see cref="InputLimitsFor"/> narrows it to the resolved variant.</remarks>
    public ImageInputLimits InputLimits => new ImageInputLimits(QwenImageEditTemplate.EditPlus.MaxReferences, ReferencesRequireInitImage: false);

    /// <inheritdoc/>
    /// <remarks>Each Edit build reads as many images as its template addresses; the base reads its init image only.</remarks>
    public ImageInputLimits InputLimitsFor(ResolvedModelVariant? variant) =>
        variant is null ? InputLimits
        : QwenImageVariants.TemplateFor(variant) is QwenImageEditTemplate template
            ? new ImageInputLimits(template.MaxReferences, ReferencesRequireInitImage: false)
            : ImageInputLimits.SingleInitImage;

    /// <inheritdoc/>
    /// <remarks>Ledger evidence in <c>PromptWeightingModeLedgerTests</c>. The Qwen tokenizer discards weights, so the
    /// prompt is encoded at weight 1 and each token's cond row is scaled afterwards — which on this family means after
    /// the template prefix drop, the case SwarmUI's negative right-alignment offset exists for.</remarks>
    public Diffusion.Prompting.PromptWeightingMode PromptWeighting => Diffusion.Prompting.PromptWeightingMode.CondScale;

    /// <inheritdoc/>
    public ModelVariantCatalog? Variants => QwenImageVariants.Catalog;

    /// <inheritdoc/>
    /// <remarks>Reference conditioning on the base would feed a text-to-image model an edit template it never saw,
    /// producing a plausible image that answers the wrong question, so the base does not declare it.</remarks>
    public ImageFeatures SupportsFor(ResolvedModelVariant? variant)
    {
        if (variant is null)
            return Supports;
        // Qwen-Image-Layered reads its one input image as the condition (the init image) and returns layers; it has no other
        // composition path. Every other build never returns layers.
        if (variant.Is(QwenImageVariants.Layered))
            return ImageFeatures.Img2Img | ImageFeatures.LayeredOutput;
        ImageFeatures plain = Supports & ~ImageFeatures.LayeredOutput;
        return QwenImageVariants.TemplateFor(variant) is null ? plain & ~ImageFeatures.RefEdit : plain;
    }

    /// <inheritdoc/>
    public bool Matches(string familyId) =>
        string.Equals(familyId, "qwen-image", StringComparison.OrdinalIgnoreCase)
        || string.Equals(familyId, QwenImageVariants.LayeredCatalogId, StringComparison.OrdinalIgnoreCase);

    /// <summary>Qwen-Image's official sampling settings: 50 steps at true-CFG 4.0 (diffusers <c>QwenImagePipeline.__call__</c>)
    /// at the model card's 1328x1328 (its 1:1 aspect entry).</summary>
    public static ImageDefaults FamilyDefaults { get; } = new ImageDefaults { Steps = 50, CfgScale = 4.0f, Width = 1328, Height = 1328 };

    /// <inheritdoc/>
    public ImageDefaults Defaults => FamilyDefaults;

    /// <inheritdoc/>
    /// <inheritdoc/>
    public MemoryCapabilities MemorySupports => MemoryCapabilities.BlockStreaming | MemoryCapabilities.DitSharding | MemoryCapabilities.ContextParallel | MemoryCapabilities.ComponentPlacement;

    /// <summary>Bind the exact ranges whose weights were admitted. Reading device free bytes again
    /// here could give a different partition and invalidate both the reservation and its forecast.</summary>
    internal static List<DitShardStage>? BindDitPlan(RecipeContext context, QwenImageTransformer transformer)
    {
        if (context.DitPlan is not { } plan) return null;
        if (plan.Failure is string reason) throw new InvalidOperationException(reason);
        if (context.DitShardBackends is not { Count: > 0 } others || plan.Stages.Count != others.Count + 1)
            throw new InvalidOperationException("The Qwen-Image DiT stage count changed after admission.");

        List<DitShardStage> result = new(plan.Stages.Count);
        Dictionary<string, long> resident = new(StringComparer.Ordinal);
        int start = 0;
        foreach (DitStageRange range in plan.Stages)
        {
            IBackend backend = result.Count == 0 ? context.Backend : others[result.Count - 1];
            if (backend.DeviceKey != range.Device)
                throw new InvalidOperationException($"Qwen-Image DiT expected {range.Device} but found {backend.DeviceKey}.");
            if (range.StartBlock != start || range.EndBlock <= start || range.EndBlock > transformer.BlockCount)
                throw new InvalidOperationException("Qwen-Image DiT ranges must cover consecutive, non-empty blocks.");

            long bytes = DitShardPlanner.SumWeightBytes(LowRankAdjunct.ExpandWeights(
                transformer.EnumerateBlockRangeWeights(start, range.EndBlock)));
            if (start == 0)
                bytes = checked(bytes + DitShardPlanner.SumWeightBytes(LowRankAdjunct.ExpandWeights(transformer.EnumerateSharedWeights())));
            if (bytes != range.WeightBytes)
                throw new InvalidOperationException($"Qwen-Image DiT on {range.Device} prepared {bytes:N0} B, planned {range.WeightBytes:N0} B.");
            resident[range.Device] = checked(resident.GetValueOrDefault(range.Device) + bytes);
            result.Add(new DitShardStage(backend, start, range.EndBlock));
            start = range.EndBlock;
        }
        if (start != transformer.BlockCount)
            throw new InvalidOperationException("Qwen-Image DiT ranges omit the final blocks.");
        foreach (DitStageBudget device in plan.Devices)
        {
            if (!resident.Remove(device.Device, out long bytes) || device.WeightBytes != bytes
                || device.RequiredBytes < bytes || (device.RequiredBytes ?? bytes) > device.AvailableBytes)
                throw new InvalidOperationException($"Qwen-Image DiT ranges do not match the admitted budget on {device.Device}.");
        }
        if (resident.Count > 0) throw new InvalidOperationException("A Qwen-Image DiT device has no admitted budget.");
        return result;
    }

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        // TODO(E-IMG-4): honor user VAE / Qwen text-encoder overrides from ImageRequest.Components (the loader read
        // T2IParamTypes.QwenModel / T2IParamTypes.VAE) instead of always taking the canonical SideModels entry.
        ResolvedModelVariant variant = context.ResolveVariant(QwenImageVariants.Catalog);
        List<IDisposable> loaders = new List<IDisposable>();
        IDisposable? checkpoint = null;
        try
        {
            // GGUF checkpoints (e.g. qwen-image Q5_K_M) stay quant-native: dequantizing a 20B Q4/Q5 file to F16 on
            // the host needs ~40 GB RAM. The Linear path dequantizes per-GEMM on the GPU instead. The container
            // handles the format difference, including ggml's [in, out] shape order, so the converter sees one dict.
            // numerics.qwenImageFullPrecision (off by default) keeps each fp8 layer that declares full_precision_matrix_mult off the
            // native fp8 GEMM; the Layered fp8mixed file declares all 839 of them.
            CheckpointSource source = CheckpointSource.Open(context.CheckpointPath,
                CheckpointOpenOptions.ForResidentNvfp4(context.TransformerBackends)
                    with { HonourFp8FullPrecision = EngineKnobs.QwenImageFullPrecision.Value });
            checkpoint = source;
            // Qwen-Image 2.1 is a different architecture that shares this family's transformer_blocks naming, so it
            // passes the emptiness check below and would load into the v1 denoiser as a shape mismatch at best and
            // noise at worst. Refuse it by name and point at its own family id.
            if (QwenImage21CheckpointConverter.MatchesByKeys([.. source.Weights.Keys]))
            {
                throw new InvalidOperationException(
                    $"'{Path.GetFileName(context.CheckpointPath)}' is a Qwen-Image 2.1 checkpoint, not Qwen-Image v1 — "
                    + "they share key names but not architecture. Use -m qwen-image-2.1.");
            }
            QwenImageCheckpointConverter.ConvertedWeights converted = QwenImageCheckpointConverter.Convert(source.Weights);
            if (converted.Transformer.Count == 0)
            {
                throw new InvalidOperationException($"Qwen-Image checkpoint '{Path.GetFileName(context.CheckpointPath)}' contains no transformer weights (looked for transformer_blocks.* / img_in.*).");
            }
            Logs.Info($"[QwenImageRecipe] Parsed checkpoint: {converted.Transformer.Count} transformer tensors.");

            // V1 is the released 20B Qwen-Image (depth=60, hidden=3072). The V2 presets are speculative
            // placeholders for unreleased weights, so there is no auto-detection into them.
            // Qwen-Image-Layered proves itself from the header (QwenImageVariants.AdditionalTCondMarker); everything else is the released V1.
            bool layered = variant.Is(QwenImageVariants.Layered);
            // A name or hint can select the layered variant for a file that is not one (a base checkpoint saved as "layered"); say so instead of
            // failing on a missing key inside the loader.
            if (layered && !converted.Transformer.ContainsKey(QwenImageVariants.AdditionalTCondMarker))
            {
                throw new InvalidOperationException(
                    $"'{Path.GetFileName(context.CheckpointPath)}' was selected as Qwen-Image-Layered ({variant.Source}: {variant.Evidence}) but has no "
                    + $"'{QwenImageVariants.AdditionalTCondMarker}', which only the layered checkpoint carries. Use the Qwen-Image-Layered checkpoint, "
                    + "or select the base model (-m qwen-image:base).");
            }
            QwenImageConfig config = layered ? QwenImageConfig.Layered : QwenImageConfig.V1;
            QwenImageTransformer transformer = new QwenImageTransformer(config);
            // Any quant this backend has no packed-weight kernel for widens here rather than failing inside the
            // first GEMM, minutes into a generation.
            QuantizedWeightPolicy.PreparedWeights prepared =
                QuantizedWeightPolicy.PrepareForBackends(converted.Transformer, context.TransformerBackends);
            // Tracked immediately so a failure further down frees the widened copies rather than
            // leaving them to the finalizer.
            checkpoint = new CompositeDisposable(source, prepared);
            // Weights load as-is (fp8/fp16 kept for the quantized GEMM path) — the reference does NOT upcast the
            // transformer to F32.
            // Merge any requested LoRAs BEFORE LoadWeights — device caches are identity-keyed, so merging
            // after would leave layers serving the pre-merge tensors (the Sd3Recipe ordering rule).
            MergedLoraStack? loraStack = RecipeLoraMerge.Apply(
                context,
                new LoraMergeTargets { Transformer = converted.Transformer },
                "QwenImageRecipe");
            transformer.LoadWeights(converted.Transformer);

            // fp8 single-file checkpoints (the Edit-2511 fp8mixed) on hardware without native FP8 GEMM cast each
            // fp8 weight to F16 on first use; caching those casts roughly doubles VRAM — fatal for the sharded
            // 3060 half. Same rule as Flux1Recipe: native-FP8 cards keep the cache, since the DiT casts nothing there,
            // unless numerics.qwenImageFullPrecision marked full_precision_matrix_mult layers, which do cast there and
            // turn the cache off on those cards too (below).
            // The FP8 text encoder is marked off the native GEMM and does cast on those cards, behind LinearImpl's
            // headroom gate. GGUF-quantized checkpoints (the usual Qwen-Image path) never hit this — quantized GEMM
            // reads blocks directly.
            bool hasFp8 = false;
            foreach (Tensor t in converted.Transformer.Values)
            {
                if (t.DType.IsFp8) { hasFp8 = true; break; }
            }
            if (hasFp8)
            {
                RecipeBackendFlags.DisableCacheWeightCasts(context, "QwenImageRecipe", onlyWithoutNativeFp8Gemm: true);
                loaders.Add(RecipeBackendFlags.DisableCacheWeightCastsForMarkedFp8(context, converted.Transformer.Values, "QwenImageRecipe"));
            }

            // Keep the admitted cuts when a header profile exists. Other layouts use the original split
            // against live free VRAM at construction. Qwen's 60 blocks are homogeneous, so the
            // count-proportional plan is already byte-accurate. Qwen-Image is the one recipe wired for N-way
            // sharding (ROADMAP.md item 7); the other five sharded families still resolve a single split point
            // from context.DitShardBackend.
            //
            // KNOWN LIMITATION (2026-08-06, QwenImageFp8PrecisionDiagnosticTests): cross-ordinal DiT sharding on
            // this checkpoint diverges from the unsharded baseline (SSIM ~0.18, informational-gate candidate, not
            // yet reclassified — see benchmarks/results/2026-08-05_multigpu_speeds.md's ‡ footnote). Root-caused to
            // the native fp8 GEMM path's per-TENSOR e4m3 ACTIVATION quantization being lossy at this checkpoint's
            // massive-activation-outlier-channel scale (relL2 0.80 vs a full-F32 reference at block 59, vs 2e-3 for
            // the non-native BF16-cast path) — NOT the non-native stage's weight-cast precision, which was the
            // original hypothesis and is refuted by the same test. The SHARDING ITSELF IS CORRECT: forcing the
            // whole process (baseline AND sharded engine) onto one regime restored real cross-device SSIM to
            // 0.9922 — the 0.18 measures the GEMM regime gap between SM 8.9 and SM 8.6, not a sharding defect. A
            // candidate CODE fix (equalizing only the sharded engine's own stages) was tried and REJECTED: it
            // leaves the separately-constructed baseline engine on native, so it measured WORSE (0.1017) than
            // doing nothing. Root cause: this checkpoint's per-block precision error (relL2 0.80 at block 59 alone)
            // compounds across depth — a whole-model, no-sharding, no-boundary regime change (native vs BF16-cast,
            // same GPU, same weights, one forward pass) already produces relL2 0.93 between the two velocities.
            // Matching the regime everywhere (not just across shard stages, which this recipe does not control)
            // would be required, at a real, model-wide throughput cost (~1.7x slower single-GPU, measured) — not a
            // decision to make here (same class of finding as MiniMaxH3Recipe's already-accepted cross-device
            // limitation). No code fix is wired here.
            List<DitShardStage>? ditShardStages = BindDitPlan(context, transformer);
            if (ditShardStages is null && context.DitShardBackends is { Count: > 0 })
            {
                long sharedWeightBytes = 0;
                foreach (Tensor t in transformer.EnumerateSharedWeights())
                {
                    sharedWeightBytes += t.DType.ComputeByteCount(t.ElementCount);
                }
                List<IBackend> stageBackends = new(1 + context.DitShardBackends.Count) { context.Backend };
                stageBackends.AddRange(context.DitShardBackends);
                // Stage entries can pool to one backend instance (EnsureBackend canonicalizes devices):
                // probe each distinct backend once and split its free bytes among the entries sharing it,
                // or a shared card's VRAM is double-counted.
                Dictionary<IBackend, long> freeByBackend = new(ReferenceEqualityComparer.Instance);
                foreach (IBackend stageBackend in stageBackends)
                {
                    if (!freeByBackend.ContainsKey(stageBackend))
                    {
                        (long free, _) = stageBackend.GetVramInfo();
                        freeByBackend[stageBackend] = free;
                    }
                }
                List<long> freeBytesPerStage = new(stageBackends.Count);
                foreach (IBackend stageBackend in stageBackends)
                {
                    int shares = stageBackends.Count(b => ReferenceEquals(b, stageBackend));
                    freeBytesPerStage.Add(freeByBackend[stageBackend] / shares);
                }
                IReadOnlyList<int> counts = PlacementPlanner.DitSplitPlan(freeBytesPerStage, transformer.BlockCount, sharedWeightBytes);
                ditShardStages = new List<DitShardStage>(stageBackends.Count);
                int start = 0;
                for (int i = 0; i < stageBackends.Count; i++)
                {
                    ditShardStages.Add(new DitShardStage(stageBackends[i], start, start + counts[i]));
                    start += counts[i];
                }
            }
            if (ditShardStages is not null)
            {
                Logs.Info($"[QwenImageRecipe] DiT sharding enabled across {ditShardStages.Count} stages: "
                    + string.Join(", ", ditShardStages.Select(s => $"[{s.StartBlock},{s.EndBlock})")));
            }

            LlamaStyleEncoder textEncoder = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen2_5_VL_7B);
            IReadOnlyDictionary<string, Tensor> encoderWeights;
            if (converted.TextEncoder.Count > 0)
            {
                encoderWeights = converted.TextEncoder;
            }
            else
            {
                string encoderPath = ModelDownloader.EnsureSideModelAsync(SideModels.Qwen2_5_VL_7B, onProgress: null, context.Cancel).GetAwaiter().GetResult();
                SafeTensorsLoader encoderLoader = new SafeTensorsLoader();
                encoderLoader.Load(encoderPath);
                loaders.Add(encoderLoader);
                encoderWeights = encoderLoader.GetAllTensors();
                Logs.Info("[QwenImageRecipe] Qwen2.5-VL-7B resolved as side model.");
            }
            textEncoder.LoadWeights(encoderWeights);

            // Edit conditioning routes the instruction through the text encoder's own vision tower; the base never
            // reads it, so it is only built for an Edit variant.
            Qwen25VlVisionEncoder? visionEncoder = null;
            Qwen25VlMultimodalEncoder? multimodalEncoder = null;
            if (QwenImageVariants.TemplateFor(variant) is not null && encoderWeights.ContainsKey("visual.patch_embed.proj.weight"))
            {
                Qwen25VlVisionConfig visionConfig = Qwen25VlVisionConfig.Qwen2_5_VL_7B;
                visionEncoder = new Qwen25VlVisionEncoder(visionConfig);
                visionEncoder.LoadWeights(encoderWeights);
                multimodalEncoder = new Qwen25VlMultimodalEncoder(textEncoder, visionEncoder, new Qwen25VlImageProcessor(visionConfig));
                Logs.Info("[QwenImageRecipe] Qwen2.5-VL vision tower loaded: reference-edit conditioning available.");
            }

            // Both VAE halves: the decoder for output, the encoder because it is what img2img / edit needs. A
            // decode-only VAE yields a null encoder, which the pipeline turns into a named refusal rather than a
            // silently text-to-image result.
            Dictionary<string, Tensor> vaeWeights;
            if (converted.Vae.Count > 0)
            {
                vaeWeights = VaePrecisionHelper.CastWeights(converted.Vae, [DType.F16, DType.BF16], DType.F32);
            }
            else
            {
                string vaePath = ModelDownloader.EnsureSideModelAsync(layered ? SideModels.QwenImageLayeredVae : SideModels.QwenImageVae, onProgress: null, context.Cancel).GetAwaiter().GetResult();
                SafeTensorsLoader vaeLoader = new SafeTensorsLoader();
                vaeLoader.Load(vaePath);
                loaders.Add(vaeLoader);
                vaeWeights = VaePrecisionHelper.CastWeights(vaeLoader.GetAllTensors(), [DType.F16, DType.BF16], DType.F32);
                Logs.Info(layered ? "[QwenImageRecipe] Qwen-Image-Layered RGBA VAE resolved as side model." : "[QwenImageRecipe] Qwen-Image VAE resolved as side model.");
            }
            QwenImageVaeDecoder vae = new QwenImageVaeDecoder(VaeConfig.QwenImage);
            vae.LoadWeights(vaeWeights);
            QwenImageVaeEncoder? vaeEncoder = LoaderVaeUtils.TryBuildQwenEncoder(VaeConfig.QwenImage, vaeWeights, "QwenImageRecipe");

            QwenImagePipeline pipeline = new QwenImagePipeline(context.Backend, textEncoder, transformer, vae, vaeEncoder, multimodalEncoder, config)
            {
                TextEncoderBackend = context.TextEncoderBackendOrDefault,
                VaeBackend = context.VaeBackendOrDefault,
                DitShardStages = ditShardStages,
                ReserveDitPreload = context.DitPlan is { } admitted
                    ? () => RecipeDitAdmission.ReservePreload(admitted, context.Backend, context.DitShardBackends!) : null,
                CpBackends = context.CpBackends,
            };
            Qwen3Tokenizer tokenizer = new Qwen3Tokenizer(maxLength: 512);
            // 2511's ref method (ComfyUI model_detection: the bare `__index_timestep_zero__` marker tensor).
            bool refTimestepZero = converted.Transformer.ContainsKey(QwenImageVariants.TimestepZeroMarker);
            Logs.Info($"[QwenImageRecipe] {variant.Variant.DisplayName} ready (Qwen2.5-VL-7B encoder; flow-match Euler, dynamic shift).");
            return new QwenImageRecipePipeline(pipeline, tokenizer, textEncoder, transformer, vae, vaeEncoder,
                multimodalEncoder, visionEncoder, variant, refTimestepZero, loaders, checkpoint, loraStack);
        }
        catch (Exception ex)
        {
            Logs.Error("[QwenImageRecipe] Construction failed.", ex);
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
            checkpoint?.Dispose();
            throw;
        }
    }
}
