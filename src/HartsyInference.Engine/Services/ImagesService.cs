using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Services;

/// <summary>Image-generation service: detects the checkpoint's architecture, resolves its recipe from the <see cref="RecipeRegistry"/>, constructs (and caches) the pipeline, and generates. Every composition object the request sets is mapped to an <see cref="ImageFeatures"/> bit and checked against the resolved recipe's <see cref="IArchitectureRecipe.Supports"/>, so an unwired feature is rejected by name rather than silently ignored. Every tunable the caller left null is filled from the resolved recipe's <see cref="ImageDefaults"/> before the pipeline is driven, so each family runs at its creator's recommended settings unless the caller overrides them.</summary>
public sealed class ImagesService : IImagesService
{
    private readonly InferenceEngine _engine;
    /// <summary>Tier 3.2 segment refinement's CLIPSeg backend — a service-owned cache (mirrors <c>VisionService</c>'s own <c>ClipSegSegmenter</c> instance) so a prompt with no <c>&lt;segment:&gt;</c> parts never loads it, and a repeat segment query on the same generation reuses the loaded weights.</summary>
    private readonly Vision.ClipSegSegmenter _clipSeg = new();

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal ImagesService(InferenceEngine engine) => _engine = engine;

    /// <inheritdoc/>
    public Task<IReadOnlyList<MaterialMap>> GenerateMaterialAsync(MaterialRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        TatamiMap[] maps = TatamiMaterial.Validate(request);
        return Task.Run(() => TatamiMaterial.Generate(_engine.Backend, request.Texture, maps, cancel), cancel);
    }

    /// <inheritdoc/>
    public Task<ImageResult> GenerateAsync(ModelSpec spec, ImageRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ImageFeatures supported = _engine.SupportedFeatures(spec);
        request = ResolveAutoInitMode(request, supported);
        if (request.Memory is not null || _engine.MemoryPolicy is not null)
        {
            _engine.ResolvePrimaryMemory(request.Memory);
            request = request with { Vram = RecipeMemoryAdmission.Overrides(_engine.MemoryPolicy, request.Memory, request.Vram) };
        }
        RejectUnsupported(spec, request, supported);
        BackgroundRemovalStage.ModelIdFor(request);
        if (PromptUpsamplingStage.IsRequested(request))
            PromptUpsamplingStage.Validate(_engine.RecipeFor(spec), request);
        long diagnosticId = _engine.StartDiagnostics();
        return Task.Run(
            () =>
            {
                // A generic-refiner request keeps the refiner checkpoint cached across generations too — see
                // EvictOtherCheckpointPipelines' alsoKeepPath doc for the ping-pong this prevents.
                // In force for the whole generation, including the refiner and segment passes nested below, so a
                // per-request override reaches the levers decided mid-generation rather than only the ones baked
                // in while the pipeline was constructed (it is cached, so those run once and never again).
                using IDisposable vramScope = VramPolicyScope.Push(
                    request.Vram is null ? null : VramPolicyRegistry.Resolve(_engine.Backend, request.Vram));
                // Same lifetime as the VRAM scope, and for the same reason: settings read DURING the
                // generation would otherwise answer from the machine's configuration, since the pipeline is cached.
                using IDisposable settingsScope = KnobProfileScope.Push(request.Settings?.Resolve());
                request = PromptUpsamplingStage.Apply(_engine, spec, request, cancel);
                string? keepRefiner = request.Refiner?.Model;
                LeasedRecipe leased = _engine.GetOrConstructRecipeLeased(spec, request, alsoKeepPath: keepRefiner, cancel: cancel);
                // Held to the end of this block, so the refiner and segment passes below run on a pipeline nothing evicts.
                using ReleasableLease recipeLease = new(leased.Lease);
                IRecipePipeline pipeline = leased.Pipeline;
                _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.ModelReady, backend: _engine.Backend);
                ImageDefaults defaults = _engine.DefaultsFor(spec);
                (int Width, int Height)? inputSize = request.Width is null && request.Height is null ? pipeline.DefaultSize(request) : null;
                ImageRequest resolved = defaults.Apply(
                    inputSize is { } size ? request with { Width = size.Width, Height = size.Height } : request);

                // Upstream of every pipeline AND of the segment/region parsing below, so no pipeline sees a raw
                // tag; what survives is whatever the resolved recipe declares it can act on.
                ImageFeatures promptFeatures = _engine.SupportedFeatures(spec);
                bool schedulingSupported = (promptFeatures & ImageFeatures.PromptScheduling) != 0;
                PromptWeightingMode weightingMode = _engine.PromptWeightingFor(spec);
                // Kept because preparation is per-family and destructive: once the base's mode has collapsed
                // <weight[N]:x> to x, a refiner from a family that CAN weight has nothing left to weight.
                string rawPrompt = resolved.Prompt;
                string? rawNegativePrompt = resolved.NegativePrompt;
                resolved = resolved with
                {
                    Prompt = PromptFeatureFlattening.Prepare(resolved.Prompt, weightingMode, schedulingSupported),
                    NegativePrompt =
                        PromptFeatureFlattening.Prepare(resolved.NegativePrompt, weightingMode, schedulingSupported),
                };

                // Base-prompt tag-leak fix: <segment:>/<clear:> text must not reach the BASE (full-canvas) pass's
                // text encoder — a segment's own sub-prompt is meant for its own later masked denoise only. Gated
                // on hasSegments so a segment-free prompt takes the identity path (basePass IS resolved, not a
                // re-serialized copy) — zero behavior change for every request without a <segment:>/<clear:> tag.
                bool hasSegments = SegmentRefinement.HasSegmentParts(resolved.Prompt);
                ImageRequest basePass = hasSegments
                    ? resolved with { Prompt = SegmentRefinement.StripSegmentText(resolved.Prompt) } : resolved;

                // basePass first: the crop is scaled to the resolution the model will actually run at, so it has to see
                // the defaults-filled request rather than the caller's.
                InpaintOnlyMasked.Plan? cropPlan = InpaintOnlyMasked.Prepare(basePass);
                // A declined crop runs as a plain full-canvas inpaint; the mask resolver refuses a lingering crop request.
                ImageRequest fullCanvas = InpaintOnlyMasked.WithoutCrop(basePass);
                ImageRequest cropped = cropPlan is null ? fullCanvas : InpaintOnlyMasked.Apply(basePass, cropPlan);
                ImageEffectiveSettings settings = ImageEffectiveSettings.Of(cropped);
                MemoryEstimateRequest work = new(settings.Width, settings.Height, Batch: cropped.Batch, Vram: cropped.Vram)
                {
                    Memory = cropped.Memory,
                    Components = cropped.Components,
                    EffectivePlacement = RecipeMemoryAdmission.ForImage(_engine.RecipePlacement, _engine.RecipeFor(spec), cropped),
                };
                ImageRequest run = RecipeMemoryAdmission.GenerationRequest(pipeline, cropped, _engine.MemoryPolicy);
                ImageResult generated = _engine.GenerateWithVramCleanup(
                    () => pipeline.Generate(run, settings, progress, cancel), spec, work, cancel);
                if (generated.Layers is not null)
                {
                    if ((promptFeatures & ImageFeatures.LayeredOutput) == 0)
                    {
                        throw new InvalidOperationException(
                            $"Family '{InferenceEngine.FamilyIdFor(spec)}' returned layers without declaring LayeredOutput.");
                    }
                    // The composite is defined by the layers, whatever the pipeline put in Rgb/Alpha.
                    generated = LayeredImage.WithComposite(generated);
                }
                ImageResult result = cropPlan is null
                    ? MaskRecomposite.Apply(fullCanvas, generated)
                    : InpaintOnlyMasked.Composite(generated, cropPlan);

                // Generic refiner (any model over any base, PostApply semantics): pixels from the base pass become
                // the refiner family's img2img init. Runs BEFORE segment refinement, matching Comfy's stage order.
                // The classic SDXL-on-SDXL pair is skipped here — SdxlRecipePipeline keeps that internally, with
                // RefinerStage.IsSdxlInternalPair as the single routing decision both sides consult.
                // The base family's sampling defaults (a Turbo's sampler, a shift) are not the refiner's; only the
                // caller's own choices carry over, and the refiner fills the rest from its family.
                result = RefinerStage.Apply(
                    _engine, spec, basePass with { Sampler = request.Sampler, Scheduler = request.Scheduler, SigmaShift = request.SigmaShift },
                    result, progress, cancel, rawPrompt, rawNegativePrompt);

                // Tier 3.2: <segment:X> runs AFTER pixels exist (it needs to segment the decoded image), so it
                // composes on top of whatever the ordinary inpaint-only-masked path above already produced —
                // a request can combine a top-level Inpaint.ShrinkGrow crop with segment refinement. Passes the
                // ORIGINAL resolved (tags intact), not basePass — SegmentRefinement.Apply re-parses resolved.Prompt
                // itself to find each segment's own sub-prompt/geometry.
                if (hasSegments)
                {
                    ImageRequest segments = RecipeMemoryAdmission.GenerationRequest(pipeline, resolved, _engine.MemoryPolicy);
                    result = SegmentRefinement.Apply(result, segments, pipeline, _engine.Backend, _clipSeg, progress, cancel);
                }
                // Last, over the final pixels, so the matte matches what the caller actually receives.
                if (BackgroundRemovalStage.NeedsGeneratorReleased(resolved))
                {
                    recipeLease.Release();
                }
                result = BackgroundRemovalStage.Apply(_engine, resolved, result, cancel);
                _engine.ReportDiagnostic(diagnosticId, Diagnostics.InferenceDiagnosticKind.RequestCompleted);
                RecipeIdentity recipe = RecipeIdentity.For(InferenceEngine.FamilyIdFor(spec), defaults.Revision,
                    RecipeResolution.ResolveVariant(spec));
                IReadOnlyDictionary<string, ResolvedParameter> provenance =
                    ParameterProvenance.ForImage(request, resolved, result.Seed);
                Logs.Info($"[ImagePlan] {ParameterProvenance.Describe(recipe, provenance)}");
                return result with { Recipe = recipe, Provenance = provenance };
            },
            cancel);
    }

    /// <summary>Which bit an init image asks for, given the caller's <see cref="Img2ImgMode"/> and what the family can actually do. Under <see cref="Img2ImgMode.Auto"/> a family that offers only reference editing gets <see cref="ImageFeatures.RefEdit"/>, one that offers only classic img2img gets <see cref="ImageFeatures.Img2Img"/>, and one offering both prefers classic — an <c>Init Image</c> plus a <c>Creativity</c> value conventionally means a strength-based denoise. An explicit mode is honoured as written so the refusal names the mode the caller asked for rather than silently doing the other thing.</summary>
    private static ImageFeatures Img2ImgBit(Img2Img img2img, ImageFeatures supported) => img2img.Mode switch
    {
        Img2ImgMode.Denoise => ImageFeatures.Img2Img,
        Img2ImgMode.Reference => ImageFeatures.RefEdit,
        _ => (supported & ImageFeatures.Img2Img) != 0 ? ImageFeatures.Img2Img
            : (supported & ImageFeatures.RefEdit) != 0 ? ImageFeatures.RefEdit
            : ImageFeatures.Img2Img,
    };

    /// <summary>The features <paramref name="request"/> asks for, one bit per composition object actually set. <paramref name="supported"/> only disambiguates the init-image mode; it never widens what is requested.</summary>
    private static ImageFeatures RequestedFeatures(ImageRequest request, ImageFeatures supported)
    {
        ImageFeatures features = ImageFeatures.None;
        if (request.Loras is { Entries.Count: > 0 })
        {
            features |= ImageFeatures.Lora;
        }
        if (request.ControlNets is { Count: > 0 })
        {
            features |= ImageFeatures.ControlNet;
        }
        if (request.IpAdapter is not null)
        {
            features |= ImageFeatures.IpAdapter;
        }
        if (request.Refiner is not null)
        {
            features |= ImageFeatures.Refiner;
        }
        if (request.Img2Img is not null)
        {
            features |= Img2ImgBit(request.Img2Img, supported);
        }
        if (request.ReferenceImages is { Count: > 0 })
        {
            features |= ImageFeatures.RefEdit;
        }
        if (request.Inpaint is not null)
        {
            features |= ImageFeatures.Inpaint;
        }
        if (request.Regional is not null)
        {
            features |= ImageFeatures.Regional;
        }
        if (request.VariationSeed is not null)
        {
            features |= ImageFeatures.VariationSeed;
        }
        if (!string.IsNullOrEmpty(request.SeamlessTiling) && request.SeamlessTiling != "false")
        {
            features |= ImageFeatures.SeamlessTiling;
        }
        return features;
    }

    /// <summary>Rewrites an <see cref="Img2ImgMode.Auto"/> init image as <see cref="Img2ImgMode.Reference"/> when reference editing is the
    /// family's only init-image path (the case where <see cref="Img2ImgBit"/> picks <see cref="ImageFeatures.RefEdit"/>). This way the feature check, the input
    /// limits and the pipeline all read the same mode. Without it, a pipeline that takes the init image only under Reference
    /// (<see cref="Recipes.Image.Flux2EditRecipePipeline"/>, which serves Open Vision Banana) drops the photo and runs text-to-image. Iris-Z, Boogu,
    /// MageFlow and OmniGen2 are rewritten too, but they read the init image in any mode, so their output does not change. A family
    /// that also offers classic img2img keeps Auto, and so does an explicit mode.</summary>
    internal static ImageRequest ResolveAutoInitMode(ImageRequest request, ImageFeatures supported) =>
        request.Img2Img is { Mode: Img2ImgMode.Auto } img2img && Img2ImgBit(img2img, supported) == ImageFeatures.RefEdit
            ? request with { Img2Img = img2img with { Mode = Img2ImgMode.Reference } }
            : request;

    /// <summary>Throws for a prompt tag the model refuses, then for features the family cannot apply, then for input images past its declared
    /// limits.</summary>
    private void RejectUnsupported(ModelSpec spec, ImageRequest request, ImageFeatures supported)
    {
        if ((supported & ImageFeatures.LayeredOutput) != 0 && LayeredImage.Violation(request) is { } layered)
        {
            throw new NotSupportedException($"Model family '{InferenceEngine.FamilyIdFor(spec)}' returns layers. {layered}");
        }
        if (_engine.PromptRefusalFor(spec, request.Prompt) is { } refusal)
        {
            throw new NotSupportedException(refusal);
        }
        ImageFeatures requested = RequestedFeatures(request, supported);
        if (requested == ImageFeatures.None)
        {
            return;
        }
        ImageFeatures missing = requested & ~supported;
        if (missing != ImageFeatures.None)
        {
            throw new NotSupportedException(
                $"Model family '{InferenceEngine.FamilyIdFor(spec)}' does not support: {missing}.");
        }
        // After the feature check, so a family with no reference path gets the "does not support" message instead.
        string? violation = _engine.ImageInputLimitsFor(spec).Violation(InferenceEngine.FamilyIdFor(spec), request);
        if (violation is not null)
        {
            throw new NotSupportedException(violation);
        }
    }

    /// <summary>A pipeline lease that can be given back before the generation block ends, once and safely twice.</summary>
    private sealed class ReleasableLease(IDisposable inner) : IDisposable
    {
        private int _released;

        public void Release()
        {
            if (Interlocked.Exchange(ref _released, 1) == 0)
                inner.Dispose();
        }

        public void Dispose() => Release();
    }
}
