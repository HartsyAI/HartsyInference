using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>A Ming-Image pipeline. Side models are fetched on the first generation that passes the request refusals, not at
/// construction. The text encoder is loaded once and kept, so its files are read once. Device residency moves instead of being
/// re-read: before the encoder stages, the DiT's and the VAE's device state is freed when the encoder shares their backend; the
/// encoder's device weights are freed after encoding; the DiT is staged again before it denoises. A prompt the encoder already holds
/// (<see cref="MingTextEncoder.IsCached"/>) skips all of that.</summary>
public sealed class MingImageRecipePipeline : IRecipePipeline
{
    private readonly string _ditPath;
    private readonly string? _variantName;
    private readonly string? _textEncoderOverride;
    private readonly string? _vaeOverride;
    private readonly IBackend _backend;
    private readonly IBackend _textBackend;
    private readonly IBackend[] _transformerBackends;

    private MingImagePackage? _package;
    private MingTextEncoder? _encoder;
    private MingImagePipeline? _pipeline;
    private ZImageTransformer? _transformer;
    private QwenImageVaeDecoder? _vae;
    private SafeTensorsLoader? _vaeLoader;
    private IDisposable? _ditResources;
    private bool _denoiserResident;
    private int _disposed;

    internal Func<HostMemoryReading> HostMemoryProbe { get; init; } = HostMemoryReading.Read;

    /// <summary>Only a successfully loaded encoder can be credited on the next prompt.</summary>
    internal PartialHostAdmission? LoadedEncoderMemory => _encoder?.Admission;

    /// <summary>Holds the DiT path, the variant, the Ling and VAE overrides and the backends. Nothing is fetched or loaded here.</summary>
    /// <param name="vaeOverride">The caller's VAE file, refused on the first generation unless it is the pinned build; null takes the pinned VAE from the models root.</param>
    public MingImageRecipePipeline(string ditPath, string? variantName, string? textEncoderOverride, IBackend backend, IBackend textBackend,
        IBackend[] transformerBackends, string? vaeOverride = null)
    {
        _ditPath = ditPath ?? throw new ArgumentNullException(nameof(ditPath));
        _variantName = variantName;
        _textEncoderOverride = textEncoderOverride;
        _vaeOverride = vaeOverride;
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

        // Every refusal runs before anything is downloaded or loaded.
        string? acceptedVae = MingImageRecipe.RefuseUnsupported(request, cancel: cancel);
        MingImageSizing.Plan plan = MingImageSizing.PlanFor(settings.Width, settings.Height);
        MemoryPolicy budget = MingEncoderMemory.Budget(request.Memory ?? new(), _backend.Device.IsGpu || _textBackend.Device.IsGpu);
        MingImagePackage package = EnsurePackage(acceptedVae, cancel);

        int seed = RecipeRequestMapper.MapSeed(request.Seed) ?? Random.Shared.Next(int.MaxValue);
        (Tensor connector, Tensor directvlm) = ConditioningFor(request.Prompt, package, budget, cancel);
        try
        {
            cancel.ThrowIfCancellationRequested();
            EnsureDenoiserLoaded(package);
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
            int generatedWidth = (int)decoded.Shape[3];
            int generatedHeight = (int)decoded.Shape[2];
            byte[] rgba = MingImagePipeline.ToRgbaBytes(decoded);

            // Upstream LANCZOS-resizes the generated RGBA image to the requested size, in one RGBA resize (premultiplied, as Pillow does).
            if (plan.NeedsResize)
                rgba = PilRgba.ResizeLanczos(rgba, generatedWidth, generatedHeight, plan.Width, plan.Height);
            (byte[] rgb, byte[] alpha) = RgbaRecipeSupport.SplitRgba(rgba);

            // The model's own alpha; an all-opaque alpha is the same as no alpha.
            bool opaque = Array.TrueForAll(alpha, a => a == 255);
            return new ImageResult
            {
                Rgb = rgb,
                Alpha = opaque ? null : alpha,
                Width = plan.Width,
                Height = plan.Height,
                Seed = seed,
                Meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                {
                    ["arch"] = "ming-image",
                    ["size"] = $"{plan.Width}x{plan.Height}",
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

    /// <summary>Fetches the VAE and the Ling encoder (or the caller's overrides), then resolves the package with them. Runs once, from the
    /// first generation that passed every refusal.</summary>
    /// <param name="acceptedVae">The request's VAE, already checked to be the pinned build, so it is not checked again; null when the request names none.</param>
    private MingImagePackage EnsurePackage(string? acceptedVae, CancellationToken cancel)
    {
        if (_package is not null) return _package;
        // The VAE comes first: a wrong one is refused before the multi-gigabyte text encoder is fetched.
        string vaePath = acceptedVae ?? (_vaeOverride is null
            ? ModelFileLocator.RequireOrEnsure(null, SideModels.MingImageVae, "Ming-Image VAE", cancel, "VAE")
            : MingImageRecipe.PinnedVaeOverride(_vaeOverride, MingImageManifest.Vae, cancel));
        string textEncoderPath = _textEncoderOverride
            ?? ModelDownloader.EnsureSideModelAsync(SideModels.MingImageTextEncoder02Int8ConvRot, onProgress: null, cancel)
                .GetAwaiter().GetResult();
        MingImagePackage package = MingImagePackageResolver.ResolveAsync(
            new MingImageRequest(_ditPath, _variantName, textEncoderPath, vaePath), cancel).GetAwaiter().GetResult();
        MingImagePackageResolver.RequireSupported(package, MingImageTask.TextToImage);
        Logs.Info($"[MingImageRecipe] {package.Release} {package.Capability} package; text encoder and VAE from the resolver.");
        _package = package;
        return package;
    }

    /// <summary>The two conditioning streams of <paramref name="prompt"/>, owned by the caller. A cached prompt skips the encoder and
    /// the device hand-off; a new one stages the encoder, encodes, and frees its device weights again, whatever happens in between.</summary>
    private (Tensor Connector, Tensor Directvlm) ConditioningFor(string prompt, MingImagePackage package, MemoryPolicy memory,
        CancellationToken cancel)
    {
        EnsureEncoderLoaded(package, memory, cancel);
        cancel.ThrowIfCancellationRequested();
        MingTextEncoder encoder = _encoder!;
        if (encoder.IsCached(prompt))
            return MingImagePipeline.EncodePrompt(encoder, _textBackend, prompt);

        Tensor? connector = null;
        Tensor? directvlm = null;
        try
        {
            StageEncoder();
            _textBackend.PreloadWeights(encoder.EnumerateWeights());
            (connector, directvlm) = MingImagePipeline.EncodePrompt(encoder, _textBackend, prompt);
        }
        catch (Exception error)
        {
            connector?.Dispose();
            directvlm?.Dispose();
            ReleaseEncoder(error);
            throw;
        }

        try
        {
            ReleaseEncoder(inFlight: null);
        }
        catch
        {
            // The streams are returned to no one: release them before the failure surfaces.
            connector!.Dispose();
            directvlm!.Dispose();
            throw;
        }
        return (connector!, directvlm!);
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

    private void EnsureEncoderLoaded(MingImagePackage package, MemoryPolicy memory, CancellationToken cancel)
    {
        if (_encoder is not null)
        {
            // A different prompt still reuses the same host copies. Check stricter caps even on prompt-cache hits.
            using MemoryReservation? warm = MingTextEncoder.ReserveHost(_encoder.Admission, memory, HostMemoryProbe, cached: true, cancel);
            return;
        }
        string encoderPath = package.TextEncoder?.Path
            ?? throw new InvalidOperationException("The Ming-Image package has no text encoder.");
        _encoder = MingTextEncoder.LoadAdmitted(encoderPath, memory, HostMemoryProbe, cancel);
        Logs.Info("[MingImageRecipe] Text encoder loaded; it stays resident on the host between requests.");
    }

    private void EnsureDenoiserLoaded(MingImagePackage package)
    {
        if (_pipeline is not null) return;

        string ditPath = package.Transformer.Path;
        string vaePath = package.Vae?.Path ?? throw new InvalidOperationException("The Ming-Image package has no VAE.");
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
