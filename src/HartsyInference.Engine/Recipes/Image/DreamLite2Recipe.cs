using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>ByteDance DreamLite2 Base and distilled Mobile, from the official component layout.</summary>
public sealed class DreamLite2Recipe : IArchitectureRecipe
{
    private const string FileName = "diffusion_pytorch_model.safetensors";
    private static readonly ModelVariant Base = new() { Id = "base", DisplayName = "DreamLite2 Base" };
    private static readonly ModelVariant Mobile = new()
    {
        Id = "mobile", DisplayName = "DreamLite2 Mobile", FilenameTokenSets = [["mobile"]],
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
        if (context.Backend.Device != DeviceKind.Cpu || context.TextEncoderBackendOrDefault.Device != DeviceKind.Cpu
            || context.VaeBackendOrDefault.Device != DeviceKind.Cpu || context.Loras is not null)
            throw new NotSupportedException("DreamLite2 currently requires CPU placement without LoRAs.");
        (string root, string path) = ResolvePaths(context.CheckpointPath);
        bool mobile = context.ResolveVariant(Variants).Is(Mobile);
        List<IDisposable> owned = [];
        try
        {
            CheckpointSource source = CheckpointSource.Open(path);
            owned.Add(source);
            Dictionary<string, Tensor> weights = new(source.Weights);
            owned.Add(QuantizedWeightPolicy.PrepareFor(weights, _ => false, Name, DType.F32));
            DreamLite2Transformer model = new(context.Backend, TensorCasts.EnsureF32(weights, owned));
            using FileStream stream = File.OpenRead(Path.Combine(root, "tokenizer", "tokenizer.json"));
            ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
            TaesdDecoder decoder = TaesdDecoder.LoadFromSafetensors(LatentArchitecture.Flux2, Path.Combine(root, "vae", FileName));
            owned.Add(decoder);
            Qwen35TextEncoder encoder = Qwen35TextEncoder.Load(Path.Combine(root, "text_encoder"), 300, Name, context.Backend);
            owned.Add(encoder);
            if (encoder.HiddenSize != 1024) throw new InvalidDataException("DreamLite2 requires a 1024-wide Qwen3.5 encoder.");
            return new Pipeline(context.Backend, model, encoder, tokenizer, decoder, mobile, owned);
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
        string path = Path.GetFullPath(checkpoint);
        string folder = Directory.Exists(path) ? path : Path.GetDirectoryName(path)!;
        string root = Path.GetFileName(folder).Equals("transformer", StringComparison.OrdinalIgnoreCase)
            ? Path.GetDirectoryName(folder)! : folder;
        if (Directory.Exists(path)) path = Path.Combine(root, "transformer", FileName);
        return (root, path);
    }

    private static void Release(List<IDisposable> owned)
    {
        for (int i = owned.Count - 1; i >= 0; i--) owned[i].Dispose();
        owned.Clear();
    }

    private sealed class Pipeline(IBackend backend, DreamLite2Transformer model, Qwen35TextEncoder encoder,
        ILlmTokenizer tokenizer, TaesdDecoder decoder, bool mobile, List<IDisposable> owned) : IRecipePipeline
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
                    Tensor encoded = decoder.EncodeFlux2(backend, pixels);
                    references.Add(encoded);
                    foreach (ref float x in encoded.AsSpan<float>()) x *= 1.137f;
                }
                return Sample(request, settings, references, progress, cancel);
            }
            finally
            {
                foreach (Tensor tensor in references) tensor.Dispose();
            }
        }

        private ImageResult Sample(ImageRequest request, ImageEffectiveSettings settings, List<Tensor> references,
            IProgress<StepPreview>? progress, CancellationToken cancel)
        {
            int w = settings.Width, h = settings.Height;
            bool edit = references.Count > 0;
            int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? SeedGenerator.RandomSeed();
            using Tensor positive = Encode(request.Prompt.Trim(), edit);
            using Tensor? negative = !mobile && (edit || settings.CfgScale > 1)
                ? Encode(request.NegativePrompt ?? "", edit) : null;
            using Tensor latent = SeedGenerator.CreateNoise(new TensorShape(1, 32, h / 8, w / 8), seed);
            double mu = FlowMatchEulerDiscreteScheduler.DynamicShiftMu(checked(w / 16 * (h / 16)));
            FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMu(mu);
            scheduler.SetTimesteps(settings.Steps);
            for (int step = 0; step < settings.Steps; step++)
            {
                cancel.ThrowIfCancellationRequested();
                float t = scheduler.Timesteps[step];
                using Tensor prediction = model.Predict(latent, positive, t, cancel, references);
                if (negative != null)
                {
                    using Tensor uncond = model.Predict(latent, negative, t, cancel, references, zeroReferences: edit);
                    Span<float> pos = prediction.AsSpan<float>(), neg = uncond.AsSpan<float>();
                    if (edit)
                    {
                        using Tensor imageOnly = model.Predict(latent, negative, t, cancel, references);
                        Span<float> image = imageOnly.AsSpan<float>();
                        for (int i = 0; i < pos.Length; i++)
                            pos[i] = neg[i] + 4 * (pos[i] - image[i]) + 1.5f * (image[i] - neg[i]);
                    }
                    else
                    {
                        for (int i = 0; i < pos.Length; i++) pos[i] = neg[i] + settings.CfgScale * (pos[i] - neg[i]);
                    }
                }
                scheduler.Step(latent, prediction, latent, step);
                progress?.Report(new StepPreview { Step = step + 1, TotalSteps = settings.Steps });
            }
            foreach (ref float x in latent.AsSpan<float>()) x /= 1.137f;
            using Tensor decoded = decoder.Forward(backend, latent);
            byte[] rgb = TaesdDecoder.ToHwcRgbBytes(decoded, out int width, out int height);
            return new ImageResult { Rgb = rgb, Width = width, Height = height, Seed = seed };
        }

        private Tensor Encode(string prompt, bool edit)
        {
            int drop = edit ? 64 : 34;
            int[] ids = tokenizer.Encode((edit ? EditPrefix : Prefix) + prompt + "<|im_end|>\n<|im_start|>assistant\n", addSpecial: true);
            if (ids.Length > 300) Array.Resize(ref ids, 300);
            if (ids.Length <= drop) throw new InvalidDataException("DreamLite2 requires the Qwen3.5 chat tokenizer.");
            using Tensor hidden = encoder.Encode(backend, ids);
            using Tensor states = new(new TensorShape(ids.Length - drop, 1024), DType.F32);
            hidden.AsSpan<float>()[(drop * 1024)..].CopyTo(states.AsSpan<float>());
            return model.Project(states);
        }

        public void Dispose() => Release(owned);
    }
}
