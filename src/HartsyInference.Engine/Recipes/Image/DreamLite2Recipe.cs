using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>ByteDance DreamLite2 Base and distilled Mobile, from the official component layout.</summary>
public sealed class DreamLite2Recipe : IArchitectureRecipe
{
    private const string FileName = "diffusion_pytorch_model.safetensors";
    private static readonly ModelVariant Base = new()
    {
        Id = "base", DisplayName = "DreamLite2 Base", HintAliases = ["dreamlite2-base"],
    };
    private static readonly ModelVariant Mobile = new()
    {
        Id = "mobile", DisplayName = "DreamLite2 Mobile", HintAliases = ["dreamlite2-mobile"], FilenameTokenSets = [["mobile"]],
    };

    /// <inheritdoc/>
    public string Name => "dreamlite2";

    /// <inheritdoc/>
    public ModelVariantCatalog Variants { get; } = new("dreamlite2", Base, [Mobile, Base]);

    /// <inheritdoc/>
    public PromptProfile Prompt { get; } = new()
    {
        Kind = "image", Encoders = ["llm"], Format = "text", Negative = "separate", MaxTokens = 300,
    };

    /// <inheritdoc/>
    public PromptProfile PromptFor(ResolvedModelVariant? variant) =>
        variant?.Is(Mobile) == true ? Prompt with { Negative = "none" } : Prompt;

    /// <inheritdoc/>
    public ImageFeatures Supports => ImageFeatures.RefEdit;

    /// <inheritdoc/>
    public ImageInputLimits InputLimits => new(8, false, 8);

    /// <inheritdoc/>
    public ImageDefaults Defaults { get; } = new() { Width = 1024, Height = 1024, Steps = 20, CfgScale = 7.5f };

    /// <inheritdoc/>
    public ImageDefaults DefaultsFor(ResolvedModelVariant? variant) =>
        variant?.Is(Mobile) == true ? Defaults with { Steps = 4, CfgScale = 1 } : Defaults;

    /// <inheritdoc/>
    public bool Matches(string familyId) => familyId.Equals(Name, StringComparison.OrdinalIgnoreCase)
        || familyId.Equals("dreamlite2-base", StringComparison.OrdinalIgnoreCase)
        || familyId.Equals("dreamlite2-mobile", StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public IRecipePipeline Construct(RecipeContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        if ((context.Backend.Device != DeviceKind.Cpu && !context.Backend.Device.IsCuda) || context.Loras is not null)
            throw new NotSupportedException("DreamLite2 currently requires CPU or CUDA placement without LoRAs.");
        (string root, string path) = ResolvePaths(context.CheckpointPath);
        bool mobile = context.ResolveVariant(Variants).Is(Mobile);
        List<IDisposable> owned = [];
        try
        {
            CheckpointOpenOptions options = CheckpointOpenOptions.ForResidentNvfp4([context.Backend], DType.F32);
            CheckpointSource source = CheckpointSource.Open(path, options);
            owned.Add(source);
            Dictionary<string, Tensor> weights = new(source.Weights);
            bool half = context.Backend.Device.IsCuda && !EngineKnobs.HighPrecisionGemm.Value
                && !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                && weights.Values.All(t => (t.DType == DType.F32 || t.DType == DType.BF16) && t.QuantInfo is null);
            if (half) FuseSelfAttention(weights, owned);
            // The modulation tables are added directly. Only matrix projections may stay packed.
            HashSet<Tensor> tables = weights.Where(pair => pair.Key.EndsWith(".scale_shift_table", StringComparison.Ordinal))
                .Select(pair => pair.Value).ToHashSet();
            owned.Add(QuantizedWeightPolicy.PrepareFor(weights, weight => context.Backend.Device.IsCuda
                && !tables.Contains(weight) && context.Backend.SupportsResidentQuant(weight), Name, DType.F32));
            foreach ((string key, Tensor weight) in weights)
            {
                if (half && weight.DType == DType.F16) continue;
                if (weight.DType.IsQuantized || weight.QuantInfo is not null) continue;
                bool pointwise = weight.Shape.Rank == 4 && weight.Shape[2] == 1 && weight.Shape[3] == 1;
                bool narrow = half && (weight.Shape.Rank == 2 || pointwise) && !tables.Contains(weight);
                Tensor dense = narrow ? weight.CastTo(DType.F16) : TensorCasts.EnsureF32(weight, owned);
                if (narrow) owned.Add(dense);
                // Keep a stable weight-cache key for each pointwise convolution.
                if (pointwise)
                {
                    dense = dense.Reshape(new TensorShape(dense.Shape[0], dense.Shape[1]));
                    owned.Add(dense);
                }
                // Captured adds must read a stable table address instead of a fresh reshape per block.
                if (half && tables.Contains(weight))
                {
                    dense = dense.Reshape(new TensorShape(1, dense.ElementCount));
                    owned.Add(dense);
                }
                weights[key] = dense;
            }
            Tensor[] constants = weights.Values.Where(t => t.Shape.Rank == 1).ToArray();
            DreamLite2Transformer model = new(context.Backend, weights);
            using FileStream stream = File.OpenRead(Path.Combine(root, "tokenizer", "tokenizer.json"));
            ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
            TaesdDecoder decoder = TaesdDecoder.LoadFromSafetensors(LatentArchitecture.Flux2, Path.Combine(root, "vae", FileName),
                half && context.VaeBackendOrDefault.Device.IsCuda);
            owned.Add(decoder);
            Qwen35TextEncoder encoder = Qwen35TextEncoder.Load(Path.Combine(root, "text_encoder"), 300, Name, context.TextEncoderBackendOrDefault);
            owned.Add(encoder);
            if (encoder.HiddenSize != 1024) throw new InvalidDataException("DreamLite2 requires a 1024-wide Qwen3.5 encoder.");
            return new Pipeline(context.Backend, context.TextEncoderBackendOrDefault, context.VaeBackendOrDefault,
                model, constants, encoder, tokenizer, decoder, mobile, half, owned);
        }
        catch
        {
            Release(owned);
            throw;
        }
    }

    /// <summary>Resolve a component file or the original pipeline folder without loading adjacent quants as shards.</summary>
    internal static (string Root, string Path) ResolvePaths(string checkpoint)
    {
        string path = Path.TrimEndingDirectorySeparator(Path.GetFullPath(checkpoint));
        string folder = Directory.Exists(path) ? path : Path.GetDirectoryName(path)!;
        string root = Path.GetFileName(folder).Equals("transformer", StringComparison.OrdinalIgnoreCase)
            ? Path.GetDirectoryName(folder)! : folder;
        if (Directory.Exists(path)) path = Path.Combine(root, "transformer", FileName);
        return (root, path);
    }

    internal static void FuseSelfAttention(Dictionary<string, Tensor> weights, List<IDisposable> owned)
    {
        foreach (string key in weights.Keys.Where(k => k.EndsWith(".attn1.to_q.weight", StringComparison.Ordinal)).ToArray())
        {
            string prefix = key[..^"to_q.weight".Length];
            // QkvSplitNorm expects three bias-free projections in Q, K, V order.
            if (weights.ContainsKey(prefix + "to_q.bias") || weights.ContainsKey(prefix + "to_k.bias")
                || weights.ContainsKey(prefix + "to_v.bias")) continue;
            if (weights[key].DType != weights[prefix + "to_k.weight"].DType
                || weights[key].DType != weights[prefix + "to_v.weight"].DType) continue;
            using Tensor qk = CheckpointConvertUtils.ConcatRowsHost(weights[key], weights[prefix + "to_k.weight"]);
            using Tensor qkv = CheckpointConvertUtils.ConcatRowsHost(qk, weights[prefix + "to_v.weight"]);
            Tensor projection = qkv.CastTo(DType.F16);
            owned.Add(projection);
            weights.Add(prefix + "qkv.weight", projection);
            weights.Remove(key);
            weights.Remove(prefix + "to_k.weight");
            weights.Remove(prefix + "to_v.weight");
        }
    }

    private static void Release(List<IDisposable> owned)
    {
        for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
        owned.Clear();
    }

    private sealed class Pipeline(IBackend backend, IBackend textBackend, IBackend vaeBackend,
        DreamLite2Transformer model, Tensor[] constants, Qwen35TextEncoder encoder,
        ILlmTokenizer tokenizer, TaesdDecoder decoder, bool mobile, bool denseCuda, List<IDisposable> owned) : IRecipePipeline
    {
        private const string Prefix = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
            + "quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";

        private const string EditPrefix = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, "
            + "texture, objects, background), then explain how the user's text instruction should alter or modify the image. "
            + "Generate a new image that meets the user's requirements while maintaining consistency with the original input "
            + "where appropriate.<|im_end|>\n<|im_start|>user\n";

        public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel)
        {
            cancel.ThrowIfCancellationRequested();
            int w = settings.Width, h = settings.Height;
            ArgumentException.ThrowIfNullOrWhiteSpace(request.Prompt);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(settings.Steps);
            if (w <= 0 || h <= 0 || w % 32 != 0 || h % 32 != 0)
                throw new ArgumentException("DreamLite2 requires positive multiples of 32.");
            if (request.Img2Img?.Mode == Img2ImgMode.Denoise || request.Inpaint != null)
                throw new NotSupportedException("DreamLite2 accepts reference editing only.");
            if (!string.IsNullOrEmpty(request.Sampler) || !string.IsNullOrEmpty(request.Scheduler) || request.SigmaShift != null)
                throw new NotSupportedException("DreamLite2 owns its flow-matching Euler schedule.");
            if (mobile && (settings.Steps != 4 || settings.CfgScale != 1 || !string.IsNullOrEmpty(request.NegativePrompt)))
                throw new NotSupportedException("DreamLite2 Mobile uses four steps, CFG 1 and no negative prompt.");
            ReferenceImagePolicy policy = new() { MaxReferences = 8, LatentMultiple = 32 };
            IReadOnlyList<ImageData> images = ReferenceImageResolver.Collect(request.Img2Img?.InitImage,
                request.ReferenceImages, policy, "DreamLite2");
            List<Tensor> references = [];
            try
            {
                foreach (ImageData image in images)
                {
                    cancel.ThrowIfCancellationRequested();
                    ImageData resized = FeatureImaging.ResizeRgb24LanczosPil(image, w, h);
                    using Tensor pixels = FeatureImaging.RgbToTensorZeroOne(resized.Rgb, w, h);
                    Tensor encoded = decoder.EncodeFlux2(vaeBackend, pixels);
                    references.Add(encoded);
                    foreach (ref float x in encoded.AsSpan<float>()) x *= 1.137f;
                }
                // Biases and norm scales fall below the automatic residency threshold.
                backend.PreloadWeightGroups([constants]);
                return Sample(request, settings, references, progress, cancel);
            }
            finally
            {
                foreach (Tensor tensor in references) tensor.Dispose();
                backend.FreeWeights(constants);
            }
        }

        private ImageResult Sample(ImageRequest request, ImageEffectiveSettings settings, List<Tensor> references,
            IProgress<StepPreview>? progress, CancellationToken cancel)
        {
            int w = settings.Width, h = settings.Height;
            bool edit = references.Count > 0;
            int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? SeedGenerator.RandomSeed();
            TensorShape shape = new(1, 32, h / 8, w / 8);
            // Keep the seeded CPU draw in its original order while the GPU encodes the prompt.
            Task<Tensor>? noise = backend.Device.IsCuda ? Task.Run(() => SeedGenerator.CreateNoise(shape, seed), cancel) : null;
            Tensor encoded;
            try
            {
                encoded = Encode(request.Prompt.Trim(), edit);
            }
            catch
            {
                noise?.GetAwaiter().GetResult().Dispose();
                throw;
            }
            using Tensor positive = encoded;
            using Tensor latent = noise?.GetAwaiter().GetResult() ?? SeedGenerator.CreateNoise(shape, seed);
            using Tensor? negative = !mobile && (edit || settings.CfgScale > 1)
                ? Encode(request.NegativePrompt ?? "", edit) : null;
            double mu = FlowMatchEulerDiscreteScheduler.DynamicShiftMu(checked(w / 16 * (h / 16)));
            FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMu(mu);
            scheduler.SetTimesteps(settings.Steps);
            using (DreamLite2Transformer.StepGraph? graph = denseCuda && !edit
                ? model.CreateGraph(latent, positive, negative, settings.CfgScale, settings.Steps) : null)
            {
                for (int step = 0; step < settings.Steps; step++)
                {
                    cancel.ThrowIfCancellationRequested();
                    float t = scheduler.Timesteps[step];
                    using Tensor prediction = graph?.Predict(latent, t, cancel)
                        ?? model.Predict(latent, positive, t, cancel, references, negative, settings.CfgScale);
                    if (backend.Device.IsCuda)
                    {
                        // Round the product before the sum, matching the host scheduler without a fused multiply-add.
                        backend.Scale(prediction, prediction, scheduler.Dt(step));
                        backend.Add(latent, latent, prediction);
                    }
                    else scheduler.Step(latent, prediction, latent, step);
                    progress?.Report(new StepPreview { Step = step + 1, TotalSteps = settings.Steps });
                }
            }
            foreach (ref float x in latent.AsSpan<float>()) x /= 1.137f;
            byte[] rgb = decoder.DecodeRgb(vaeBackend, latent, out int width, out int height);
            return new ImageResult { Rgb = rgb, Width = width, Height = height, Seed = seed };
        }

        private Tensor Encode(string prompt, bool edit)
        {
            int drop = edit ? 64 : 34;
            int[] ids = tokenizer.Encode((edit ? EditPrefix : Prefix) + prompt + "<|im_end|>\n<|im_start|>assistant\n", addSpecial: true);
            if (ids.Length > 300) Array.Resize(ref ids, 300);
            if (ids.Length <= drop) throw new InvalidDataException("DreamLite2 requires the Qwen3.5 chat tokenizer.");
            using Tensor hidden = encoder.Encode(textBackend, ids);
            using Tensor states = new(new TensorShape(ids.Length - drop, 1024), DType.F32);
            hidden.AsSpan<float>()[(drop * 1024)..].CopyTo(states.AsSpan<float>());
            return model.Project(states);
        }

        public void Dispose() => Release(owned);
    }
}
