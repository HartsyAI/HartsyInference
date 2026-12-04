using System.Globalization;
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

/// <summary>A Ming-Image pipeline built from a resolved package. The text encoder is loaded once and kept, so its files are read
/// once. Device residency moves instead of being re-read: before the encoder stages, the DiT's and the VAE's device state is freed
/// when the encoder shares their backend; the encoder's device weights are freed after encoding; the DiT is staged again before it
/// denoises. A prompt the encoder already holds (<see cref="MingTextEncoder.IsCached"/>) skips all of that.</summary>
public sealed class MingImageRecipePipeline : IRecipePipeline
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
        MingImageRecipe.RefuseUnsupported(request, settings.Width, settings.Height);
        MingImageSizing.Plan plan = MingImageSizing.PlanFor(settings.Width, settings.Height);

        int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? Random.Shared.Next(int.MaxValue);
        (Tensor connector, Tensor directvlm) = ConditioningFor(request.Prompt);
        try
        {
            EnsureDenoiserLoaded();
            if (!_denoiserResident)
            {
                _pipeline!.PreloadResidentWeights();
                _denoiserResident = true;
            }
            cancel.ThrowIfCancellationRequested();
            int steps = settings.Steps;
            using Tensor latent = _pipeline!.DenoiseEmbeddings(connector, directvlm, plan.GenerationWidth, plan.GenerationHeight, steps,
                settings.CfgScale, seed, onStep: (step, total) =>
                {
                    progress?.Report(new StepPreview { Step = step, TotalSteps = total });
                    cancel.ThrowIfCancellationRequested();
                });

            using Tensor decoded = _pipeline!.DecodeLatent(latent);
            (byte[] rgb, byte[] alpha) = MingImagePipeline.ToPixelBytes(decoded);
            int generatedWidth = (int)decoded.Shape[3];
            int generatedHeight = (int)decoded.Shape[2];

            // Upstream LANCZOS-resizes the generated image to the requested size. The RGB and the alpha planes are resized
            // separately: Pillow's RGBA resize premultiplies first, so the two differ only at the edges of transparent areas.
            if (plan.NeedsResize)
            {
                rgb = MingImageSizing.ResizeLanczos(rgb, generatedWidth, generatedHeight, 3, plan.Width, plan.Height);
                alpha = MingImageSizing.ResizeLanczos(alpha, generatedWidth, generatedHeight, 1, plan.Width, plan.Height);
            }
            int width = plan.Width;
            int height = plan.Height;

            // Upstream returns the model's own alpha; an all-opaque alpha is the same as no alpha.
            bool opaque = Array.TrueForAll(alpha, a => a == 255);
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
                    ["generation"] = $"{generatedWidth}x{generatedHeight}",
                    ["bucket"] = plan.Bucket.ToString(CultureInfo.InvariantCulture),
                    ["seed"] = seed.ToString(CultureInfo.InvariantCulture),
                    ["steps"] = steps.ToString(CultureInfo.InvariantCulture),
                    ["cfg"] = settings.CfgScale.ToString(CultureInfo.InvariantCulture),
                    ["alpha"] = opaque ? "opaque" : "rgba",
                },
            };
        }
        finally
        {
            connector.Dispose();
            directvlm.Dispose();
        }
    }

    /// <summary>The two conditioning streams of <paramref name="prompt"/>, owned by the caller. A cached prompt skips the encoder and
    /// the device hand-off; a new one stages the encoder, encodes, and frees its device weights again, whatever happens in between.</summary>
    private (Tensor Connector, Tensor Directvlm) ConditioningFor(string prompt)
    {
        EnsureEncoderLoaded();
        MingTextEncoder encoder = _encoder!;
        if (encoder.IsCached(prompt))
            return MingImagePipeline.EncodePrompt(encoder, _textBackend, prompt);

        Exception? failure = null;
        try
        {
            StageEncoder();
            _textBackend.PreloadWeights(encoder.EnumerateWeights());
            return MingImagePipeline.EncodePrompt(encoder, _textBackend, prompt);
        }
        catch (Exception error)
        {
            failure = error;
            throw;
        }
        finally
        {
            ReleaseEncoder(failure);
        }
    }

    /// <summary>Makes room for the encoder on its device. Only when the encoder shares the DiT's backend does the DiT give up its device
    /// weights, and the VAE its device state, as Z-Image's phase boundary does. A separate encoder device leaves the DiT where it is.</summary>
    private void StageEncoder()
    {
        if (!ReferenceEquals(_textBackend, _backend)) return;
        if (_pipeline is null) return;

        if (_denoiserResident)
        {
            try
            {
                _pipeline.EvictResidentWeights();
            }
            catch
            {
                // A failed eviction leaves the device state unknown: the next staging re-preloads, and the encoder is not staged.
                _denoiserResident = false;
                throw;
            }
            _denoiserResident = false;
        }
        _pipeline.EvictVaeDeviceState();
    }

    /// <summary>Frees the encoder's device weights and trims the activation pool. When a failure is already in flight, a cleanup
    /// error is logged rather than replacing that failure; otherwise it is thrown.</summary>
    private void ReleaseEncoder(Exception? inFlight)
    {
        Exception? cleanupError = null;
        try
        {
            _textBackend.FreeWeights(_encoder!.EnumerateWeights());
        }
        catch (Exception error)
        {
            cleanupError ??= error;
        }
        try
        {
            _textBackend.FreeActivations(trimPool: true);
        }
        catch (Exception error)
        {
            cleanupError ??= error;
        }
        if (cleanupError is null) return;
        if (inFlight is not null)
        {
            Logs.Warning($"[MingImageRecipe] Could not free the text encoder's device weights after a failure: {cleanupError.Message}");
            return;
        }
        throw new InvalidOperationException("Ming-Image could not free its text encoder's device weights.", cleanupError);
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
        _encoder?.Dispose();
        _encoder = null;
        _vae?.Dispose();
        _vaeLoader?.Dispose();
        _transformer?.Dispose();
        _ditResources?.Dispose();
        _pipeline = null;
    }
}
