using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A Ming-Image pipeline built from a resolved package. The text encoder is loaded once and kept, so its host mappings
/// are read once. Device residency is moved, never re-read: before the encoder runs, the DiT's device weights are freed when they
/// are resident; after encoding, the encoder's device weights are freed before the DiT is staged again. The last encoded prompt is
/// kept, so a repeated prompt skips the encoder entirely.</summary>
public sealed unsafe class MingImageRecipePipeline : IRecipePipeline
{
    private readonly MingImagePackage _package;
    private readonly IBackend _backend;
    private readonly IBackend _textBackend;
    private readonly IBackend[] _transformerBackends;

    private MingTextEncoder? _encoder;
    private MingImagePipeline? _pipeline;
    private ZImageTransformer? _transformer;
    private QwenImageVaeDecoder? _vae;
    private SafeTensorsLoader? _vaeLoader;
    private IDisposable? _ditResources;
    private bool _denoiserResident;
    private LastPrompt? _lastPrompt;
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

        // 1. Conditioning. A repeated prompt reuses the stored streams; otherwise the DiT's device weights make room first,
        //    the encoder's weights are staged, the prompt is encoded, and the encoder's device weights are freed again.
        LastPrompt conditioning = ConditioningFor(request.Prompt);

        // 2. Stage the DiT (loaded once; re-staged after an eviction) and denoise.
        EnsureDenoiserLoaded();
        if (!_denoiserResident)
        {
            _pipeline!.PreloadResidentWeights();
            _denoiserResident = true;
        }
        cancel.ThrowIfCancellationRequested();
        int steps = settings.Steps;
        Tensor latent = _pipeline!.DenoiseEmbeddings(conditioning.Connector, conditioning.Directvlm, settings.Width, settings.Height,
            steps, settings.CfgScale, seed, onStep: (step, total) =>
            {
                progress?.Report(new StepPreview { Step = step, TotalSteps = total });
                cancel.ThrowIfCancellationRequested();
            });

        // 3. Decode through the 4-channel VAE and map to RGB and alpha.
        using Tensor finalLatent = latent;
        using Tensor decoded = _pipeline!.DecodeLatent(finalLatent);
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
                ["seed"] = seed.ToString(CultureInfo.InvariantCulture),
                ["steps"] = steps.ToString(CultureInfo.InvariantCulture),
                ["cfg"] = settings.CfgScale.ToString(CultureInfo.InvariantCulture),
                ["alpha"] = opaque ? "opaque" : "rgba",
            },
        };
    }

    private LastPrompt ConditioningFor(string prompt)
    {
        if (_lastPrompt is { } cached && string.Equals(cached.Prompt, prompt, StringComparison.Ordinal))
            return cached;

        EnsureEncoderLoaded();
        if (_denoiserResident)
        {
            // The encoder needs the room the DiT occupies on the device.
            _pipeline?.EvictResidentWeights();
            _denoiserResident = false;
        }

        _textBackend.PreloadWeights(_encoder!.EnumerateWeights());
        (Tensor connector, Tensor directvlm) = MingImagePipeline.EncodePrompt(_encoder!, _textBackend, prompt);
        _textBackend.FreeWeights(_encoder!.EnumerateWeights());

        _lastPrompt?.Dispose();
        _lastPrompt = new LastPrompt(prompt, connector, directvlm);
        return _lastPrompt;
    }

    private void EnsureEncoderLoaded()
    {
        if (_encoder is not null) return;
        string encoderPath = _package.TextEncoder?.Path
            ?? throw new InvalidOperationException("The Ming-Image package has no text encoder.");
        _encoder = MingTextEncoder.Load(encoderPath);
        Logs.Info("[MingImageRecipe] Text encoder loaded; it stays resident on the host between requests.");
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
        _lastPrompt?.Dispose();
        _lastPrompt = null;
        _encoder?.Dispose();
        _encoder = null;
        _vae?.Dispose();
        _vaeLoader?.Dispose();
        _transformer?.Dispose();
        _ditResources?.Dispose();
        _pipeline = null;
    }

    /// <summary>The conditioning of the last prompt. Owns its two streams.</summary>
    private sealed class LastPrompt(string prompt, Tensor connector, Tensor directvlm) : IDisposable
    {
        public string Prompt { get; } = prompt;
        public Tensor Connector { get; } = connector;
        public Tensor Directvlm { get; } = directvlm;

        public void Dispose()
        {
            Connector.Dispose();
            Directvlm.Dispose();
        }
    }
}
