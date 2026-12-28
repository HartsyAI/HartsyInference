using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Tokenizers;
using MergedLoraStack = HartsyInference.ModelAssets.Lora.LoraStack;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Runs AuraFlow and owns the pipeline, tokenizer, checkpoint resources and merged LoRA stack.</summary>
/// <remarks>The checkpoint owner includes Pile-T5-XL because the diffusion pipeline borrows it.</remarks>
public sealed class AuraFlowRecipePipeline(AuraFlowPipeline pipeline, T5Tokenizer tokenizer, IDisposable checkpoint,
    MergedLoraStack? loraStack = null) : IRecipePipeline
{
    private readonly AuraFlowPipeline _pipeline = pipeline;
    private readonly T5Tokenizer _tokenizer = tokenizer;
    private readonly CompositeDisposable _owned = new(pipeline, tokenizer, checkpoint, loraStack);

    /// <summary>Check the actual prepared weights, including casts, against the full cap. A warm
    /// device's free reading alone cannot enforce a smaller cap.</summary>
    internal static (bool BeforeText, bool BeforeVae)? RetentionPlan(MemoryEstimateRequest work, VramPolicy policy,
        (long Denoiser, long Text, long Vae) weights)
    {
        if (work.Memory?.VramLimitBytes is null) return null;
        if (work.Memory.Retention == "keep") policy = policy with { KeepResident = LeverState.On };
        MemoryEstimate estimate = CheckpointMemoryProfile.AuraFlowEstimate(work, policy, weights.Denoiser, weights.Text, weights.Vae);
        return RecipeMemoryAdmission.RetentionPlan(estimate, policy, work.Memory);
    }

    /// <summary>Called under the device gate immediately before each upload. A cached denoiser has already
    /// reduced free VRAM. Only count weights still missing, and never credit a release before observing it.</summary>
    internal static (IDisposable Claim, Action Uploaded) ReservePhase(IBackend backend, MemoryPolicy memory, long activation,
        IEnumerable<Tensor> weights, Action? releaseDenoiser, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        long required = activation;
        HashSet<Tensor> missing = new(ReferenceEqualityComparer.Instance);
        foreach (Tensor weight in LowRankAdjunct.ExpandWeights(weights))
            if (!backend.IsWeightResident(weight) && missing.Add(weight))
                required = checked(required + Tensor.ComputeByteSize(weight.Shape, weight.DType));
        string key = backend.DeviceKey;
        long Room() => RecipeMemoryAdmission.DeviceRoom(backend, memory, 0)
            ?? throw new NotSupportedException($"Cannot verify the AuraFlow VRAM budget on {key} without free memory telemetry.");
        long AfterRelease()
        {
            backend.Sync();
            backend.TrimMemoryPool();
            return Room();
        }
        long room = Room();
        if (MemoryReservation.Available(key, room) < required)
        {
            room = AfterRelease();
            if (releaseDenoiser is not null && MemoryReservation.Available(key, room) < required)
            {
                cancel.ThrowIfCancellationRequested();
                releaseDenoiser();
                room = AfterRelease();
            }
        }
        // A successful preload may still skip individual weights. Retire only new device copies
        // reflected in the cache. Hold activations and any outstanding copies until phase completion.
        MemoryReservation lease = MemoryReservation.Acquire([new MemoryClaim(key, required, room)], cancel);
        void Uploaded()
        {
            long uploaded = 0;
            missing.RemoveWhere(weight =>
            {
                if (!backend.IsWeightResident(weight)) return false;
                uploaded += Tensor.ComputeByteSize(weight.Shape, weight.DType);
                return true;
            });
            lease.Materialized(key, uploaded);
        }
        return (lease, Uploaded);
    }

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        string prompt = request.Prompt;
        string negative = request.NegativePrompt ?? "";

        // Declaring ComfyBlend is what stops ImagesService collapsing `(word:N)`, so the recipe owns the grammar
        // now. Pile-T5 pads to a fixed 256, so the empty baseline the blend subtracts is prompt-independent and
        // the pipeline encodes it once.
        (int[] promptTokens, float[]? promptWeights) = T5WeightedConditioning.Tokenize(_tokenizer, prompt);
        (int[] negTokens, float[]? negativeWeights) = T5WeightedConditioning.Tokenize(_tokenizer, negative);
        int[] promptMask = _tokenizer.AttentionMask(promptTokens);
        int[] negMask = _tokenizer.AttentionMask(negTokens);

        int[] emptyTokens = T5WeightedConditioning.EmptyTokens(_tokenizer);

        (int reqWidth, int reqHeight) = (settings.Width, settings.Height);
        using Img2ImgResolver.Img2ImgSpec? img2img = RecipeImg2ImgBinder.Resolve(request, reqWidth, reqHeight);
        TextToImageRequest inner = RecipeImg2ImgBinder.Apply(RecipeRequestMapper.ToTextToImage(request, settings, negative), img2img);

        Action<GenerationProgress> bridge = RecipeProgressAdapter.Create(progress, cancel);

        (bool BeforeText, bool BeforeVae)? release = null;
        AuraFlowPipeline.ReservePhase? reserve = null;
        IBackend backend = _pipeline.ComputeBackend;
        if (backend.Device.IsGpu && request.Memory is { ConstrainsVram: true } memory)
        {
            MemoryEstimateRequest work = new(reqWidth, reqHeight, Batch: request.Batch) { Memory = memory };
            VramPolicy policy = VramPolicyRegistry.Resolve(backend);
            (long Denoiser, long Text, long Vae) weights = _pipeline.PreparedBytes();
            release = RetentionPlan(work, policy, weights);
            MemoryEstimate estimate = CheckpointMemoryProfile.AuraFlowEstimate(work, policy, weights.Denoiser, weights.Text, weights.Vae);
            bool keep = memory.Retention == "keep" || policy.PhaseUnload == LeverState.Off || estimate.RetainDenoiser;
            reserve = (phase, tensors, evict) =>
            {
                MemoryComponent component = phase switch
                {
                    AuraFlowPipeline.Phase.Text => MemoryComponent.TextEncoder,
                    AuraFlowPipeline.Phase.Denoiser => MemoryComponent.Denoiser,
                    _ => MemoryComponent.Vae,
                };
                long activation = estimate.Phases.Single(p => p.Component == component).ActivationBytes;
                return ReservePhase(backend, memory, activation, tensors, keep ? null : evict, cancel);
            };
        }
        (byte[] rgb, int width, int height, int usedSeed) = _pipeline.GenerateWithRetention(
            release, promptTokens, negTokens, promptMask, negMask, inner, bridge,
            promptWeights, negativeWeights, emptyTokens, _tokenizer.AttentionMask(emptyTokens), reserve);

        return new ImageResult
        {
            Rgb = rgb,
            Width = width,
            Height = height,
            Seed = usedSeed,
            Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["arch"] = "auraflow",
                ["size"] = $"{width}x{height}",
                ["seed"] = usedSeed.ToString(CultureInfo.InvariantCulture),
                ["steps"] = (settings.Steps).ToString(CultureInfo.InvariantCulture),
            },
        };
    }

    /// <inheritdoc/>
    public void Dispose() => _owned.Dispose();
}
