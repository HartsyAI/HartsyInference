using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A Ming-Image pipeline built from a resolved package. The prompt is encoded first, the text encoder is freed, and only
/// then is the DiT loaded; the DiT and VAE stay resident across requests. The text encoder is reloaded per request, which is the
/// cost of that ordering. Caching the encoded prompt is a later change (<c>EncodedPromptCache</c>).</summary>
public sealed unsafe class MingImageRecipePipeline : IRecipePipeline
{
    private readonly MingImagePackage _package;
    private readonly IBackend _backend;
    private readonly IBackend _textBackend;
    private readonly IBackend[] _transformerBackends;

    private MingImagePipeline? _pipeline;
    private ZImageTransformer? _transformer;
    private QwenImageVaeDecoder? _vae;
    private SafeTensorsLoader? _vaeLoader;
    private IDisposable? _ditResources;
    private int _disposed;

    /// <summary>Holds the resolved package and the backends. Nothing heavy loads until the first <see cref="Generate"/>.</summary>
    public MingImageRecipePipeline(MingImagePackage package, IBackend backend, IBackend textBackend, IBackend[] transformerBackends)
    {
        _package = package ?? throw new ArgumentNullException(nameof(package));
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _textBackend = textBackend ?? throw new ArgumentNullException(nameof(textBackend));
        _transformerBackends = transformerBackends ?? throw new ArgumentNullException(nameof(transformerBackends));
    }

    /// <inheritdoc/>
    public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
        CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(settings);
        cancel.ThrowIfCancellationRequested();
        MingImageRecipe.RefuseUnsupported(request);

        int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? Random.Shared.Next(int.MaxValue);

        // 1. Encode with the text encoder, then free it before the DiT is resident.
        (Tensor connector, Tensor directvlm) = EncodeThenFreeEncoder(request.Prompt);
        Tensor latent;
        try
        {
            // 2. Load the DiT and VAE on first use, then denoise.
            EnsureDenoiserLoaded();
            cancel.ThrowIfCancellationRequested();
            latent = _pipeline!.DenoiseEmbeddings(connector, directvlm, settings.Width, settings.Height, settings.Steps,
                settings.CfgScale, seed);
        }
        finally
        {
            connector.Dispose();
            directvlm.Dispose();
        }

        // 3. Decode through the 4-channel VAE and map to RGB and alpha.
        using Tensor latentOwned = latent;
        using Tensor decoded = _pipeline!.DecodeLatent(latentOwned);
        (byte[] rgb, byte[] alpha) = MingImagePipeline.ToPixelBytes(decoded);
        int width = (int)decoded.Shape[3];
        int height = (int)decoded.Shape[2];

        // Upstream returns the model's own alpha; an all-opaque alpha is the same as no alpha.
        bool opaque = true;
        foreach (byte a in alpha)
        {
            if (a != 255)
            {
                opaque = false;
                break;
            }
        }

        return new ImageResult
        {
            Rgb = rgb,
            Alpha = opaque ? null : alpha,
            Width = width,
            Height = height,
            Seed = seed,
            Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["arch"] = "ming-image",
                ["size"] = $"{width}x{height}",
                ["seed"] = seed.ToString(System.Globalization.CultureInfo.InvariantCulture),
                ["steps"] = settings.Steps.ToString(System.Globalization.CultureInfo.InvariantCulture),
                ["cfg"] = settings.CfgScale.ToString(System.Globalization.CultureInfo.InvariantCulture),
                ["alpha"] = opaque ? "opaque" : "rgba",
            },
        };
    }

    private (Tensor Connector, Tensor Directvlm) EncodeThenFreeEncoder(string prompt)
    {
        string encoderPath = _package.TextEncoder?.Path
            ?? throw new InvalidOperationException("The Ming-Image package has no text encoder.");
        using MingTextEncoder encoder = MingTextEncoder.Load(encoderPath);
        return MingImagePipeline.EncodePrompt(encoder, _textBackend, prompt);
    }

    private void EnsureDenoiserLoaded()
    {
        if (_pipeline is not null) return;

        string ditPath = _package.Transformer.Path;
        string vaePath = _package.Vae?.Path ?? throw new InvalidOperationException("The Ming-Image package has no VAE.");
        CheckpointSource? source = null;
        ZImageTransformer? transformer = null;
        SafeTensorsLoader? vaeLoader = null;
        QwenImageVaeDecoder? vae = null;
        CompositeDisposable? owned = null;
        try
        {
            source = CheckpointSource.Open(ditPath, CheckpointOpenOptions.ForResidentNvfp4(_transformerBackends));
            ZImageCheckpointConverter.ConvertedWeights converted = ZImageCheckpointConverter.Convert(source.Weights);
            if (converted.Transformer.Count == 0)
                throw new InvalidOperationException($"Ming-Image transformer '{ditPath}' has no transformer weights.");
            QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackends(converted.Transformer, _transformerBackends);
            owned = new CompositeDisposable(source, prepared);

            // Ming's DiT is the Z-Image DiT with zero-masked padding. Base policy (F32 attention) is the numerically safe choice
            // for a build whose attention precision is not yet validated.
            ZImageConfig config = ZImageConfig.FromWeights(converted.Transformer, isBase: true) with
            {
                PadStrategy = ZImagePadStrategy.ZeroMasked,
            };
            transformer = new ZImageTransformer(config);
            transformer.LoadWeights(converted.Transformer);

            vaeLoader = new SafeTensorsLoader();
            vaeLoader.Load(vaePath);
            vae = new QwenImageVaeDecoder(VaeConfig.MingImage);
            vae.LoadWeights(vaeLoader.GetAllTensors());

            _pipeline = new MingImagePipeline(_backend, transformer, vae, config);
            _transformer = transformer;
            _vae = vae;
            _vaeLoader = vaeLoader;
            _ditResources = owned;
            Logs.Info($"[MingImageRecipe] DiT and VAE loaded ({config.NumLayers} layers, hidden {config.HiddenSize}).");
        }
        catch
        {
            vae?.Dispose();
            vaeLoader?.Dispose();
            transformer?.Dispose();
            if (owned is not null) owned.Dispose();
            else source?.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _vae?.Dispose();
        _vaeLoader?.Dispose();
        _transformer?.Dispose();
        _ditResources?.Dispose();
        _pipeline = null;
    }
}
