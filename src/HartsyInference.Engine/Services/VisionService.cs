using HartsyInference.Core.Imaging;
using System.Linq;
using HartsyInference.Core.Backends;
using System.Threading.Channels;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.Engine.Vision;
using HartsyInference.Engine.Vision.OpenVisionBanana;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Annotators;
using HartsyInference.Vision.Clip;
using HartsyInference.Vision.Codec;
using HartsyInference.Vision.DepthAnything;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.DepthPro2;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;
using HartsyInference.Vision.Embeddings;
using HartsyInference.Vision.Matting.BiRefNet;
using HartsyInference.Vision.Rmbg;
using HartsyInference.Vision.Siglip;
using HartsyInference.Vision.Upscale;

namespace HartsyInference.Engine.Services;

/// <summary>Routes vision requests to detectors, segmenters and standalone CLIP, SigLIP, DINOv2 and DINOv3 image encoders. Loaded models are cached by checkpoint path.</summary>
public sealed class VisionService : IVisionService, IDisposable
{
    /// <summary>Aux key a caller may set on <see cref="ModelSpec"/> to point at a specific SAM 2 checkpoint.</summary>
    public const string Sam2AuxKey = "sam2-path";

    /// <summary>Catalog id of the BiRefNet matting checkpoint.</summary>
    public const string BiRefNetMattingId = BiRefNetCatalog.MattingId;

    /// <summary>Aux key a caller may set on <see cref="ModelSpec"/> to point at a specific Depth Pro 2 focal estimator checkpoint.</summary>
    public const string DepthPro2FocalAuxKey = "focal-path";

    /// <summary>Input-space tile edge for Real-ESRGAN. 256 px in → 1024 px out per tile on x4: the 64-channel
    /// activations of one tile stay near a quarter gigabyte, and a 1024² source is 25 tiles rather than the 121 the
    /// pipeline's 128 px default would cut.</summary>
    private const int UpscaleTileSize = 256;
    private const string Dinov3Id = "dinov3-vitl16";

    private readonly InferenceEngine _engine;
    private readonly RtDetrObjectDetector _rtDetr = new();
    private readonly YoloObjectDetector _yolo = new();
    private readonly GroundingDinoObjectDetector _dino = new();
    private readonly ClipSegSegmenter _clipSeg = new();
    private readonly Sam2MaskRefiner _sam2 = new();

    private readonly Dictionary<string, ClipModelLoader> _clipCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, SiglipVisionEncoder> _siglipCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Dinov2VisionEncoder> _dinov2Cache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Dinov3VisionEncoder> _dinov3Cache = new(StringComparer.Ordinal);
    private readonly object _dinov3Lock = new();
    // SigLIP/DINOv2 weights are mmap-backed non-owning views (F32(t) returns the source tensor unchanged when
    // it's already F32) — the loader must stay open for as long as the cached encoder is used, same lifecycle
    // ClipModelLoader keeps internally for its own mmap.
    private readonly List<SafeTensorsLoader> _embedLoaders = new();
    private readonly object _embedLock = new();

    private readonly Dictionary<string, DepthAnythingV2Model> _depthCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, HedModel> _hedCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, LineartGenerator> _lineartCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, NormalBaeModel> _normalBaeCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, UperNetSegModel> _upernetCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, BriaRmbg> _rmbgCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, BiRefNetMatter> _birefnetCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, UpscalePipeline> _upscaleCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, DepthPro2Model> _depthPro2Cache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Da3Model> _da3Cache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Da3SingleViewModel> _da3SingleViewCache = new(StringComparer.Ordinal);
    private readonly Dictionary<string, DepthPro2FocalEstimator> _depthPro2FocalCache = new(StringComparer.Ordinal);
    // All five load via PytorchPickleLoader (raw .pth/.pt), whose Dispose() also disposes its tensors — the
    // loader must stay open for as long as the cached model is used, same as _embedLoaders above.
    private readonly List<PytorchPickleLoader> _annotatorLoaders = new();

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal VisionService(InferenceEngine engine) => _engine = engine;

    /// <inheritdoc/>
    public Task<VisionResult> RunAsync(ModelSpec spec, VisionRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        VisionRequestValidator.Validate(request);
        cancel.ThrowIfCancellationRequested();
        if (OvbPerception.Handles(spec))
            return OpenVisionBanana(spec, request, cancel);
        if (Rmbg3Matte.Handles(spec))
        {
            if (request.Mode is not (VisionMode.BackgroundRemoval or VisionMode.Matting))
                throw new NotSupportedException($"RMBG 3.0 ('{spec.Requested}') only does background removal and matting, not {request.Mode}.");
            return Rmbg3(spec, request, cancel);
        }
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory);
        if (request.Mode != VisionMode.Embed && string.Equals(spec.Catalog?.Id ?? spec.Requested, Dinov3Id, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("DINOv3 embeds images only. Select Embed mode.");
        return Task.Run(
            () =>
            {
                cancel.ThrowIfCancellationRequested();
                return request.Mode switch
                {
                    VisionMode.Embed => Embed(spec, request, cancel),
                    VisionMode.Detect => Detect(spec, request, cancel),
                    VisionMode.Segment => Segment(spec, request, cancel),
                    VisionMode.Depth => Depth(spec, request, cancel),
                    VisionMode.Edge => Edge(spec, request),
                    VisionMode.Lineart => LineartMode(spec, request),
                    VisionMode.Normal => Normal(spec, request),
                    VisionMode.SegMap => SegMap(spec, request),
                    VisionMode.BackgroundRemoval => BackgroundRemoval(spec, request),
                    VisionMode.Matting => Matting(spec, request),
                    VisionMode.Upscale => Upscale(spec, request, cancel),
                    VisionMode.MetricDepth when IsDepthPro2(spec) => MetricDepth(spec, request, cancel),
                    VisionMode.MetricDepth when IsDepthAnything3SingleView(spec) => DepthAnything3Metric(spec, request, cancel),
                    _ => throw NoModelFor(request.Mode, spec),
                };
            },
            cancel);
    }

    /// <inheritdoc/>
    /// <remarks>Depth Pro 2 (MetricDepth) and Depth Anything 3 (Depth) are the multi-view models. Depth Pro 2 runs the views as one unordered set through its cross-frame
    /// attention and shares one focal length; Depth Anything 3 attends over all views' tokens and predicts each view's own camera. Each view keeps its own result. Any other
    /// model or mode is refused by name.</remarks>
    public Task<VisionResult> RunViewsAsync(ModelSpec spec, VisionBatchRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        CheckBatch(request, VisionSequenceKind.Views);
        cancel.ThrowIfCancellationRequested();
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory);
        if (IsDepthAnything3SingleView(spec))
        {
            throw new NotSupportedException($"Depth Anything 3 mono/metric large ('{spec.Requested}') runs one image at a time and has no camera or cross-view attention; send the images as separate requests, "
                + "or use da3-s / da3-b for views of one scene.");
        }
        if (request.Mode == VisionMode.Depth && IsDepthAnything3(spec))
        {
            if (request.Images.Count > Da3Model.MaxViews)
            {
                throw new ArgumentException($"Depth Anything 3 attends at most {Da3Model.MaxViews} views together; got {request.Images.Count}. "
                    + "Every view's patches attend to every other view's, so the cost grows with the square of the views.");
            }
            return Task.Run(() => new VisionResult { Views = RunDepthAnything3(spec, request.Images, cancel) }, cancel);
        }
        if (request.Mode != VisionMode.MetricDepth || !IsDepthPro2(spec))
            throw NoModelFor(request.Mode, spec, "multi-view ");
        if (request.Images.Count > DepthPro2Model.MaxJointFrames)
        {
            throw new ArgumentException($"Depth Pro 2 attends at most {DepthPro2Model.MaxJointFrames} views together; got {request.Images.Count}. "
                + "Send fewer views, or the frames of a video with an fps.");
        }
        return Task.Run(() => MetricDepthViews(spec, request, cancel), cancel);
    }

    /// <inheritdoc/>
    /// <remarks>Depth Pro 2 MetricDepth is the one frame model in this build (no tracking or interpolation model yet). A model's stream runs
    /// through <see cref="VisionFrameStream"/> so its buffering, cancellation and cleanup follow one contract. Refusals of the request (mode, model,
    /// options, a missing depth checkpoint or focal estimator) throw here, before the stream starts; a file that fails to load ends the stream with
    /// its error.</remarks>
    public IAsyncEnumerable<VisionFrameResult> RunFramesAsync(ModelSpec spec, VisionBatchRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        CheckBatch(request, VisionSequenceKind.Frames);
        cancel.ThrowIfCancellationRequested();
        if (request.Memory is not null) request = request with { Memory = request.Memory.Snapshot() };
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory, deferBackend: true);
        if (request.Mode != VisionMode.MetricDepth || !IsDepthPro2(spec))
            throw NoModelFor(request.Mode, spec);
        DepthPro2VideoMode mode = request.FrameBuffering == VisionFrameBuffering.Unbuffered
            ? DepthPro2VideoMode.Unbuffered : DepthPro2VideoMode.Buffered;
        int window = request.FrameWindow ?? DepthPro2VideoStream.DefaultWindow;
        int overlap = mode == DepthPro2VideoMode.Unbuffered ? 0
            : request.FrameOverlap ?? Math.Min(DepthPro2VideoStream.DefaultOverlap, window - 1);
        if (window > DepthPro2Model.MaxJointFrames)
            throw new ArgumentException($"Depth Pro 2 attends at most {DepthPro2Model.MaxJointFrames} frames together; got a window of {window}.");
        if (overlap >= window)
            throw new ArgumentException($"FrameOverlap {overlap} must be below the frame window of {window}.");
        DepthPro2Model.CheckSize(request.Images[0].Width, request.Images[0].Height);
        string path = RequirePath(spec, spec.Catalog?.Id ?? DepthPro2Variants.Small.Id);
        if (request.FocalLengthPx is null)
            DepthPro2FocalPath(spec, path);
        // A buffered clip finishes up to a window of frames at once; this capacity hands them all off without blocking the producer.
        return VisionFrameStream.Run(
            (writer, ct) => MetricDepthFramesAsync(spec, path, request, window, overlap, mode, writer, ct), state: null,
            capacity: Math.Max(VisionFrameStream.DefaultCapacity, window), cancel);
    }

    private static void CheckBatch(VisionBatchRequest request, VisionSequenceKind expected)
    {
        VisionRequestValidator.Validate(request);
        if (request.Kind != expected)
        {
            throw new ArgumentException(
                $"This call runs {expected.ToString().ToLowerInvariant()}; the request's Kind is {request.Kind}.");
        }
    }

    private static NotSupportedException NoModelFor(VisionMode mode, ModelSpec spec, string qualifier = "") =>
        new NotSupportedException($"No {qualifier}{mode} model is implemented for '{spec.Requested}' in this build.");

    /// <summary>A path supplied without a model id keeps the CLI's CLIP default. Recognize the standalone HF DINOv3
    /// tower by its own keys, which exclude the prefixed backbones used by depth and matting models.</summary>
    internal static bool IsDinov3Embedding(ModelSpec spec)
    {
        string id = spec.Catalog?.Id ?? spec.Requested;
        if (string.Equals(id, Dinov3Id, StringComparison.OrdinalIgnoreCase)) return true;
        if (spec.Catalog is not null && !string.Equals(id, "clip", StringComparison.OrdinalIgnoreCase)) return false;
        string? path = spec.LocalPath;
        return File.Exists(path) && string.Equals(Path.GetExtension(path), ".safetensors", StringComparison.OrdinalIgnoreCase)
            && CheckpointProbe.Read(path).HasAllKeys(["embeddings.cls_token", "embeddings.register_tokens",
                "embeddings.patch_embeddings.weight", "layer.0.mlp.up_proj.weight"]);
    }

    private VisionResult Embed(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        string id = (spec.Catalog?.Id ?? spec.Requested ?? "").ToLowerInvariant();
        bool dinov3 = IsDinov3Embedding(spec);
        if (dinov3 && !string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException("DINOv3 embeds images only. Omit the text prompt.");
        string path = spec.LocalPath
            ?? throw new FileNotFoundException(
                $"No checkpoint found for model '{id}'. Supply its local path, or select a catalog id with "
                + "auto-download assets.");
        if (dinov3) return new VisionResult { Embedding = EmbedDinov3(path, request.Image, cancel) };
        return id switch
        {
            "siglip" => new VisionResult { Embedding = EmbedSiglip(path, request) },
            "dinov2" => new VisionResult { Embedding = EmbedDinov2(path, request) },
            _ => new VisionResult { Embedding = EmbedClip(path, request) },
        };
    }

    /// <summary>CLIP ViT-L/14 embed via the standalone <see cref="ClipModelLoader"/> (not the diffusion-package's hardcoded ViT-H/14 IP-Adapter tower — this is the family with a real-weight parity test).</summary>
    private float[] EmbedClip(string path, VisionRequest request)
    {
        ClipModelLoader loader = GetOrLoad(_clipCache, path, () =>
        {
            ClipModelLoader l = new ClipModelLoader(ClipPreset.OpenAiClipLarge);
            l.LoadFromSingleFile(path);
            return l;
        });
        ClipImagePreprocessor preprocessor = new ClipImagePreprocessor(loader.ImageEncoder.Config.ImageSize);
        Tensor pixels = preprocessor.Preprocess(request.Image.Rgb, request.Image.Width, request.Image.Height);
        try
        {
            using ImageEmbedding embedding = loader.ImageEncoder.Encode(Backend, pixels);
            return embedding.AsSpan().ToArray();
        }
        finally
        {
            pixels.Dispose();
        }
    }

    /// <summary>SigLIP embed (attention-pooled, then L2-normalized here — <see cref="SiglipVisionEncoder.Encode"/> returns the raw projection).</summary>
    private float[] EmbedSiglip(string path, VisionRequest request)
    {
        SiglipVisionEncoder encoder = GetOrLoad(_siglipCache, path, () =>
        {
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(path);
            _embedLoaders.Add(loader);
            SiglipVisionEncoder e = new SiglipVisionEncoder(SiglipPreset.Base16_224);
            e.LoadWeights(loader.GetAllTensors());
            return e;
        });
        SiglipImagePreprocessor preprocessor = new SiglipImagePreprocessor(encoder.Preset.ImageSize);
        Tensor pixels = preprocessor.Preprocess(request.Image.Rgb, request.Image.Width, request.Image.Height);
        try
        {
            Tensor raw = encoder.Encode(Backend, pixels);
            try
            {
                return L2Normalize(raw);
            }
            finally
            {
                raw.Dispose();
            }
        }
        finally
        {
            pixels.Dispose();
        }
    }

    /// <summary>DINOv2 embed: the CLS token (index 0 of the sequence) — DINOv2 has no contrastive projection head, so the CLS token is the natural pooled representation for downstream cosine comparison.</summary>
    private float[] EmbedDinov2(string path, VisionRequest request)
    {
        Dinov2VisionEncoder encoder = GetOrLoad(_dinov2Cache, path, () =>
        {
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(path);
            _embedLoaders.Add(loader);
            IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
            Dinov2VisionEncoder e = new Dinov2VisionEncoder(Dinov2Preset.FromWeights(weights));
            e.LoadWeights(weights);
            return e;
        });
        Dinov2ImagePreprocessor preprocessor = new Dinov2ImagePreprocessor(encoder.Preset.ImageSize);
        Tensor pixels = preprocessor.Preprocess(request.Image.Rgb, request.Image.Width, request.Image.Height);
        try
        {
            Tensor hidden = encoder.Encode(Backend, pixels);
            try
            {
                return PoolImageCls(hidden);
            }
            finally
            {
                hidden.Dispose();
            }
        }
        finally
        {
            pixels.Dispose();
        }
    }

    /// <summary>The standalone ViT-L/16 uses its released 224 px grid and final normalized CLS token.
    /// Register and patch tokens belong to the spatial features, not the pooled image vector.</summary>
    private float[] EmbedDinov3(string path, ImageData image, CancellationToken cancel)
    {
        // Retain the mapping through the forward pass, without holding the shared vision cache lock at the device gate.
        lock (_dinov3Lock)
        {
            cancel.ThrowIfCancellationRequested();
            Dinov3VisionEncoder encoder = GetOrLoad(_dinov3Cache, path, () => LoadDinov3(path));
            cancel.ThrowIfCancellationRequested();
            IBackend backend = Backend;
            using IDisposable gate = DeviceGate.Acquire(backend, cancel);
            Dinov2ImagePreprocessor preprocessor = new(encoder.Preset.ImageSize);
            using Tensor pixels = preprocessor.Preprocess(image.Rgb, image.Width, image.Height);
            using Tensor hidden = encoder.Encode(backend, pixels);
            backend.Sync();
            cancel.ThrowIfCancellationRequested();
            return PoolImageCls(hidden);
        }
    }

    private Dinov3VisionEncoder LoadDinov3(string path)
    {
        SafeTensorsLoader loader = new();
        Dinov3VisionEncoder? encoder = null;
        try
        {
            loader.Load(path);
            IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
            Dinov2Preset expected = Dinov2Preset.V3Large16;
            Dinov2Preset preset = Dinov2Preset.FromDinov3Weights(weights, expected.ImageSize);
            if (preset != expected)
                throw new NotSupportedException($"{Dinov3Id} requires DINOv3 ViT-L/16. This checkpoint is {preset.Name}.");
            encoder = new Dinov3VisionEncoder(preset);
            encoder.LoadWeights(weights);
            _embedLoaders.Add(loader);
            return encoder;
        }
        catch
        {
            encoder?.Dispose();
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Depth-Anything-V2: relative-depth grayscale map, min-max normalized to [0,1].</summary>
    private VisionResult Depth(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        if (IsDepthAnything3(spec)) return RunDepthAnything3(spec, [request.Image], cancel)[0];
        if (IsDepthAnything3SingleView(spec))
        {
            // The metric row's depth is canonical until a focal length makes it metres, and a focal length only travels with MetricDepth: Depth is the mono model's mode.
            if (spec.Catalog?.Id == Da3Catalog.MetricLargeId)
                throw new NotSupportedException("Depth Anything 3 metric large (da3-metric-l) gives metres: ask for MetricDepth with the image's focal length (FocalLengthPx), or use da3-mono-l for relative depth.");
            return RunDepthAnything3SingleView(spec, request.Image, focalLengthPx: null, cancel);
        }
        string path = RequirePath(spec, "depth-anything");
        DepthAnythingV2Model model = GetOrLoad(_depthCache, path, () =>
        {
            Dictionary<string, Tensor> weights = LoadPickle(path);
            DepthAnythingV2Model m = new DepthAnythingV2Model(DepthAnythingPreset.FromWeights(weights));
            m.LoadWeights(weights);
            return m;
        });
        DepthAnythingPreprocessor preprocessor = new DepthAnythingPreprocessor();
        ImageData image = request.Image;
        Tensor pixels = preprocessor.Preprocess(image.Rgb, image.Width, image.Height);
        try
        {
            Tensor depth = model.Forward(Backend, pixels);
            try
            {
                float[] unit = DepthAnythingPreprocessor.PostprocessToUnit(depth, image.Width, image.Height);
                return new VisionResult { Image = GrayscaleResult(unit, image.Width, image.Height) };
            }
            finally
            {
                depth.Dispose();
            }
        }
        finally
        {
            pixels.Dispose();
        }
    }

    /// <summary>Depth Anything 3 over one image or the views of one scene (all attended together): one result per view with the relative depth (<see cref="VisionDepthKind.Relative"/>,
    /// larger is farther, one scale for all the views), the camera (intrinsics for the source size, world-to-camera in the model's own units) and a grayscale preview with
    /// near bright, as <see cref="VisionMode.Depth"/> returns for the other depth models. Views must share one size.</summary>
    private IReadOnlyList<VisionResult> RunDepthAnything3(ModelSpec spec, IReadOnlyList<ImageData> images, CancellationToken cancel)
    {
        ImageData first = images[0];
        if (images.Any(image => image.Width != first.Width || image.Height != first.Height))
            throw new ArgumentException("Depth Anything 3 views must share one size; resize them to the same width and height first.");
        string path = RequirePath(spec, spec.Catalog?.Id ?? Da3Catalog.SmallId);
        Da3Model model = GetOrLoad(_da3Cache, path, () => LoadDepthAnything3(path));
        cancel.ThrowIfCancellationRequested();
        using Tensor pixels = new Da3Preprocessor().Preprocess([.. images.Select(image => (image.Rgb, image.Width, image.Height))]);
        Da3Prediction prediction = model.Forward(Backend, pixels);
        cancel.ThrowIfCancellationRequested();
        return [.. Enumerable.Range(0, prediction.Views).Select(view => DepthAnything3Result(prediction, view, first.Width, first.Height))];
    }

    private Da3Model LoadDepthAnything3(string path)
    {
        SafeTensorsLoader loader = new SafeTensorsLoader();
        loader.Load(path);
        _embedLoaders.Add(loader);
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        Da3Preset preset = Da3Preset.FromWeights(weights);
        Da3Model model = new Da3Model(preset);
        model.LoadWeights(weights);
        Logs.Info($"[Vision] Depth Anything 3 {preset.Name} loaded from {path}");
        return model;
    }

    // One view of a prediction at the source size: depth and camera in source pixels (the network runs at about 504 px on the long side), a near-bright preview.
    private static VisionResult DepthAnything3Result(Da3Prediction prediction, int view, int width, int height)
    {
        int processedWidth = prediction.Width, processedHeight = prediction.Height;
        float[] depth = new float[width * height];
        ReadOnlySpan<float> plane = prediction.Depth.AsSpan(view * processedWidth * processedHeight, processedWidth * processedHeight);
        if (processedWidth == width && processedHeight == height) plane.CopyTo(depth);
        else Resample.BilinearPlaneF32(plane, processedWidth, processedHeight, depth, width, height);

        Da3Camera camera = prediction.Cameras[view];
        double scaleX = (double)width / processedWidth, scaleY = (double)height / processedHeight;
        return new VisionResult
        {
            Image = GrayscaleResult(NearBrightPreview(depth), width, height),
            DepthMap = new VisionDepthMap { Values = new VisionArray(depth, height, width), Kind = VisionDepthKind.Relative },
            Camera = new VisionCamera
            {
                Fx = camera.Fx * scaleX, Fy = camera.Fy * scaleY, Cx = camera.Cx * scaleX, Cy = camera.Cy * scaleY,
                Width = width, Height = height, WorldToCamera = camera.WorldToCamera,
            },
        };
    }

    /// <summary>Depth Anything 3 mono or metric large on one image: the network's depth at the source size with the sky filled in as far (<see cref="Da3SkyFill"/>), the sky as
    /// <see cref="VisionDepthMap.ValidMask"/> (0 where the sky logit is at least 0.5, upstream's exported threshold), a near-bright preview, and no camera (the model predicts none).
    /// With <paramref name="focalLengthPx"/> (the source image's focal length in pixels) the depth is metric: upstream's <c>focal·depth/300</c> at the processed size.</summary>
    private VisionResult RunDepthAnything3SingleView(ModelSpec spec, ImageData image, double? focalLengthPx, CancellationToken cancel)
    {
        string path = RequirePath(spec, spec.Catalog?.Id ?? Da3Catalog.MonoLargeId);
        Da3SingleViewModel model = GetOrLoad(_da3SingleViewCache, path, () => LoadDepthAnything3SingleView(path));
        cancel.ThrowIfCancellationRequested();
        using Tensor pixels = new Da3Preprocessor().Preprocess([(image.Rgb, image.Width, image.Height)]);
        Da3SingleViewPrediction prediction = model.Forward(Backend, pixels);
        cancel.ThrowIfCancellationRequested();
        return DepthAnything3SingleViewResult(prediction, image.Width, image.Height, focalLengthPx);
    }

    /// <summary>MetricDepth with Depth Anything 3 metric large: canonical depth needs the focal length to become metres, and the model predicts none, so the caller must give it (a missing, zero or non-finite one is refused).</summary>
    private VisionResult DepthAnything3Metric(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        if (spec.Catalog?.Id != Da3Catalog.MetricLargeId)
        {
            throw new NotSupportedException($"Metric depth needs the da3-metric-l row; '{spec.Requested}' is the mono model (relative depth only), or a file whose tensors do not say which model it is.");
        }
        if (request.FocalLengthPx is not { } focal || !(focal > 0) || !double.IsFinite(focal))
        {
            throw new ArgumentException("Depth Anything 3 metric large predicts no camera, so its depth needs the image's focal length in pixels (FocalLengthPx, for the image as given) to become metres; "
                + "use da3-mono-l for depth without one.");
        }
        return RunDepthAnything3SingleView(spec, request.Image, focal, cancel);
    }

    private Da3SingleViewModel LoadDepthAnything3SingleView(string path)
    {
        SafeTensorsLoader loader = new SafeTensorsLoader();
        loader.Load(path);
        _embedLoaders.Add(loader);
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        Da3Preset preset = Da3Preset.FromWeights(weights);
        Da3SingleViewModel model = new Da3SingleViewModel(preset);
        model.LoadWeights(weights);
        Logs.Info($"[Vision] Depth Anything 3 single-view large loaded from {path}");
        return model;
    }

    // One image of a single-view prediction at the source size.
    internal static VisionResult DepthAnything3SingleViewResult(Da3SingleViewPrediction prediction, int width, int height, double? focalLengthPx)
    {
        int processedWidth = prediction.Width, processedHeight = prediction.Height;
        float[] canonical = Da3SkyFill.Fill(prediction.DepthOf(0), prediction.SkyOf(0));
        float[] depth = new float[width * height], sky = new float[width * height];
        if (processedWidth == width && processedHeight == height)
        {
            canonical.CopyTo(depth, 0);
            prediction.SkyOf(0).CopyTo(sky);
        }
        else
        {
            Resample.BilinearPlaneF32(canonical, processedWidth, processedHeight, depth, width, height);
            Resample.BilinearPlaneF32(prediction.SkyOf(0), processedWidth, processedHeight, sky, width, height);
        }

        VisionCamera? camera = null;
        VisionDepthKind kind = VisionDepthKind.Relative;
        if (focalLengthPx is { } focal)
        {
            // Metres = focal · depth / 300 with the focal length at the size the network ran at (the image was resized, so its focal length scales with it).
            double processedFocal = focal * ((double)processedWidth / width + (double)processedHeight / height) / 2;
            float scale = (float)(processedFocal / 300.0);
            for (int i = 0; i < depth.Length; i++) depth[i] *= scale;
            kind = VisionDepthKind.MetricMeters;
            camera = new VisionCamera { Fx = focal, Fy = focal, Cx = width / 2.0, Cy = height / 2.0, Width = width, Height = height };
        }

        float[] valid = new float[sky.Length];
        for (int i = 0; i < valid.Length; i++) valid[i] = sky[i] < Da3SkyFill.ExportedSkyAt ? 1f : 0f;
        return new VisionResult
        {
            Image = GrayscaleResult(NearBrightPreview(depth), width, height),
            DepthMap = new VisionDepthMap { Values = new VisionArray(depth, height, width), Kind = kind, ValidMask = new VisionArray(valid, height, width) },
            Camera = camera,
        };
    }

    // Preview: inverse depth min-max normalised over the image, so the nearest surface is white.
    private static float[] NearBrightPreview(float[] depth)
    {
        float[] unit = new float[depth.Length];
        float low = float.MaxValue, high = float.MinValue;
        for (int i = 0; i < depth.Length; i++)
        {
            unit[i] = 1f / Math.Max(depth[i], 1e-6f);
            low = Math.Min(low, unit[i]);
            high = Math.Max(high, unit[i]);
        }
        float range = Math.Max(high - low, 1e-12f);
        for (int i = 0; i < unit.Length; i++) unit[i] = (unit[i] - low) / range;
        return unit;
    }

    /// <summary>True when <paramref name="spec"/> names a Depth Anything 3 single-view row (mono or metric large) or, with no catalog row, a checkpoint whose tensors are one (it runs as
    /// the mono model; a file cannot say it is the metric one).</summary>
    private static bool IsDepthAnything3SingleView(ModelSpec spec) =>
        spec.Catalog?.Id is { } id && Da3Catalog.SingleViewIds.Contains(id, StringComparer.Ordinal)
        || spec.Catalog is null && spec.LocalPath is { } path && File.Exists(path) && Da3Checkpoints.IsSingleViewDepthAnything3(CheckpointProbe.Read(path));

    /// <summary>True when <paramref name="spec"/> names a Depth Anything 3 catalog row or, with no catalog row, a checkpoint whose tensors are one. A file under another model's row is
    /// that model's request and is not re-routed by its structure.</summary>
    private static bool IsDepthAnything3(ModelSpec spec) =>
        spec.Catalog?.Id is { } id && Da3Catalog.Ids.Contains(id, StringComparer.Ordinal)
        || spec.Catalog is null && spec.LocalPath is { } path && File.Exists(path) && Da3Checkpoints.IsAnyViewDepthAnything3(CheckpointProbe.Read(path));

    /// <summary>Depth Pro 2: metric depth in metres with its validity mask and the camera whose focal length it used (the caller's, else the estimate).</summary>
    private VisionResult MetricDepth(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        ImageData image = request.Image;
        DepthPro2Prediction prediction = PredictDepthPro2(spec, [image.Rgb], image.Width, image.Height, request.FocalLengthPx, cancel);
        return MetricDepthResult(prediction, prediction.Maps[0]);
    }

    /// <summary>Depth Pro 2 over the views of one scene, run jointly as one unordered set: one result per view, all with one focal length.</summary>
    private VisionResult MetricDepthViews(ModelSpec spec, VisionBatchRequest request, CancellationToken cancel)
    {
        ImageData first = request.Images[0];
        DepthPro2Prediction prediction = PredictDepthPro2(
            spec, [.. request.Images.Select(view => view.Rgb)], first.Width, first.Height, request.FocalLengthPx, cancel);
        return new VisionResult { Views = [.. prediction.Maps.Select(map => MetricDepthResult(prediction, map))] };
    }

    /// <summary>Depth Pro 2 over the frames of a video (upstream <c>infer_video</c>): one result per frame in order, written as each is
    /// finished. Without a given focal length, the estimate over the first window is kept for every frame.</summary>
    private async Task MetricDepthFramesAsync(ModelSpec spec, string path, VisionBatchRequest request, int window, int overlap,
        DepthPro2VideoMode mode, ChannelWriter<VisionFrameResult> writer, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory);
        DepthPro2Model model = GetOrLoad(_depthPro2Cache, path, () => LoadDepthPro2(spec, path));
        int width = request.Images[0].Width, height = request.Images[0].Height;
        byte[][] frames = [.. request.Images.Select(frame => frame.Rgb)];
        double focal = request.FocalLengthPx
            ?? DepthPro2Model.EstimateFocal(Backend, frames, window, width, height, DepthPro2Focal(spec, path), cancel);
        Logs.Info($"[Vision] Depth Pro 2: {frames.Length} frames, {mode.ToString().ToLowerInvariant()}, window {window}, overlap {overlap}, "
            + $"focal {focal:0.##} px ({(request.FocalLengthPx is null ? "estimated" : "given")}).");
        using DepthPro2VideoStream stream = new(model.Network, Backend, width, height, focal, window, overlap, mode);
        int index = 0;
        foreach (byte[] frame in frames)
        {
            cancel.ThrowIfCancellationRequested();
            foreach (DepthPro2Map map in stream.Step(frame))
                await writer.WriteAsync(FrameResult(request, index++, map, focal, width, height), cancel).ConfigureAwait(false);
        }

        foreach (DepthPro2Map map in stream.Flush())
            await writer.WriteAsync(FrameResult(request, index++, map, focal, width, height), cancel).ConfigureAwait(false);
    }

    private static VisionFrameResult FrameResult(VisionBatchRequest request, int index, DepthPro2Map map, double focal, int width,
        int height) => new()
    {
        Index = index, TimestampSeconds = request.TimeOf(index) ?? 0, SourceIndex = index, Result = MetricDepthResult(map, focal, width, height),
    };

    private DepthPro2Prediction PredictDepthPro2(ModelSpec spec, IReadOnlyList<byte[]> images, int width, int height, double? focalLengthPx,
        CancellationToken cancel)
    {
        DepthPro2Model.CheckSize(width, height);
        string path = RequirePath(spec, spec.Catalog?.Id ?? DepthPro2Variants.Small.Id);
        DepthPro2Model model = GetOrLoad(_depthPro2Cache, path, () => LoadDepthPro2(spec, path));
        DepthPro2FocalEstimator? estimator = focalLengthPx is null ? DepthPro2Focal(spec, path) : null;
        return model.Predict(Backend, images, width, height, focalLengthPx, estimator, cancel, keepInverseDepth: false);
    }

    /// <summary>Loads a Depth Pro 2 depth checkpoint with the preset its own backbone width names.</summary>
    private DepthPro2Model LoadDepthPro2(ModelSpec spec, string path)
    {
        ResolvedModelVariant variant = ModelVariantResolver.Resolve(
            DepthPro2Variants.Catalog, new ModelVariantEvidence(path, [spec.Variant, spec.Catalog?.Id, spec.Requested]));
        if (variant.Source != ModelVariantSource.Structure)
        {
            throw new InvalidDataException(
                $"'{path}' is not a Depth Pro 2 depth checkpoint (no encoder.blocks.0.attn.qkv.weight of a known width and head.4.weight).");
        }
        SafeTensorsLoader loader = new SafeTensorsLoader();
        loader.Load(path);
        _embedLoaders.Add(loader);
        Logs.Info($"[Vision] Depth Pro 2 {variant.Id} loaded from {path}");
        return new DepthPro2Model(new DepthPro2Network(DepthPro2Variants.PresetFor(variant), loader.GetAllTensors()));
    }

    /// <summary>The focal estimator: the caller's <see cref="DepthPro2FocalAuxKey"/> path, else the catalog location, else a
    /// <c>DepthPro2-focal</c> folder beside the depth checkpoint's.</summary>
    private DepthPro2FocalEstimator DepthPro2Focal(ModelSpec spec, string depthPath)
    {
        string path = DepthPro2FocalPath(spec, depthPath);
        return GetOrLoad(_depthPro2FocalCache, path, () =>
        {
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(path);
            _embedLoaders.Add(loader);
            return new DepthPro2FocalEstimator(loader.GetAllTensors());
        });
    }

    /// <summary>Where <see cref="DepthPro2Focal"/> loads the estimator from; throws when it is nowhere.</summary>
    private static string DepthPro2FocalPath(ModelSpec spec, string depthPath)
    {
        ModelAsset asset = DepthPro2Catalog.Focal();
        string? path;
        if (spec.Aux.TryGetValue(DepthPro2FocalAuxKey, out string? aux))
        {
            path = File.Exists(aux) ? aux
                : throw new FileNotFoundException($"The Depth Pro 2 focal estimator named by '{DepthPro2FocalAuxKey}' does not exist: {aux}");
        }
        else
        {
            string modelsFolder = Path.GetDirectoryName(Path.GetDirectoryName(Path.GetFullPath(depthPath))) ?? ".";
            string sibling = Path.Combine(modelsFolder, "DepthPro2-focal", asset.FileName);
            path = ModelDownloader.FindExisting(asset, ignoreCase: false) ?? ModelDownloader.FindExisting(asset, ignoreCase: true)
                ?? (File.Exists(sibling) ? sibling : null);
        }
        if (path is null)
        {
            throw new FileNotFoundException(
                $"Depth Pro 2 needs its focal estimator ({asset.Repo}/{asset.RepoPath}) when no focal length is given. Fetch it with "
                + "`hartsy pull depthpro2-s`, place it in a 'DepthPro2-focal' folder beside the depth model's folder, "
                + "or give a focal length in pixels.");
        }
        return path;
    }

    /// <summary>True when <paramref name="spec"/> names a Depth Pro 2 catalog row or, with no catalog row, a checkpoint whose tensors are one. A
    /// file under another model's row is that model's request and is not re-routed by its structure.</summary>
    private static bool IsDepthPro2(ModelSpec spec) =>
        spec.Catalog?.Id is { } id && DepthPro2Variants.Catalog.Find(id) is not null
        || spec.Catalog is null && spec.LocalPath is { } path && File.Exists(path) && DepthPro2Variants.IsDepthPro2(CheckpointProbe.Read(path));

    private static VisionResult MetricDepthResult(DepthPro2Prediction prediction, DepthPro2Map map) =>
        MetricDepthResult(map, prediction.FocalLengthPx, prediction.Width, prediction.Height);

    private static VisionResult MetricDepthResult(DepthPro2Map map, double focalLengthPx, int width, int height)
    {
        return new VisionResult
        {
            DepthMap = new VisionDepthMap
            {
                Values = new VisionArray(map.DepthMeters, height, width),
                Kind = VisionDepthKind.MetricMeters,
                ValidMask = Array.IndexOf(map.ValidMask, 0f) < 0 ? null : new VisionArray(map.ValidMask, height, width),
            },
            Camera = new VisionCamera
            {
                Fx = focalLengthPx, Fy = focalLengthPx, Cx = width / 2.0, Cy = height / 2.0, Width = width, Height = height,
            },
        };
    }

    /// <summary>HED: ControlNet-style soft-edge map (black background, white edges). No resize constraint.</summary>
    private VisionResult Edge(ModelSpec spec, VisionRequest request)
    {
        string path = RequirePath(spec, "hed");
        HedModel model = GetOrLoad(_hedCache, path, () =>
        {
            HedModel m = new HedModel();
            m.LoadWeights(LoadPickle(path));
            return m;
        });
        ImageData image = request.Image;
        HedPreprocessor preprocessor = new HedPreprocessor(model);
        float[] unit = preprocessor.Process(Backend, image.Rgb, image.Width, image.Height);
        return new VisionResult { Image = GrayscaleResult(unit, image.Width, image.Height) };
    }

    /// <summary>Lineart: ControlNet-style line map (white lines on black), realistic by default — pass <c>-p coarse</c> for the sk_model2 variant.</summary>
    private VisionResult LineartMode(ModelSpec spec, VisionRequest request)
    {
        string path = RequirePath(spec, "lineart");
        bool coarse = string.Equals(request.Prompt?.Trim(), "coarse", StringComparison.OrdinalIgnoreCase);
        string cacheKey = path + (coarse ? "|coarse" : "|realistic");
        LineartGenerator model = GetOrLoad(_lineartCache, cacheKey, () =>
        {
            LineartGenerator m = new LineartGenerator(coarse ? LineartPreset.Coarse : LineartPreset.Realistic);
            m.LoadWeights(LoadPickle(coarse ? SiblingPath(path, "sk_model2.pth") : path));
            return m;
        });
        ImageData image = request.Image;
        (int w, int h) = RoundDownToMultiple(image.Width, image.Height, 4);
        byte[] resized = ResizeRgb(image, w, h);
        Tensor pixels = LineartPreprocessor.Preprocess(resized, w, h);
        try
        {
            Tensor line = model.Forward(Backend, pixels);
            try
            {
                float[] unit = LineartPreprocessor.PostprocessToUnit(line);
                return new VisionResult { Image = GrayscaleResult(unit, w, h) };
            }
            finally
            {
                line.Dispose();
            }
        }
        finally
        {
            pixels.Dispose();
        }
    }

    /// <summary>NormalBAE: ControlNet-style surface-normal RGB map.</summary>
    private VisionResult Normal(ModelSpec spec, VisionRequest request)
    {
        string path = RequirePath(spec, "normalbae");
        NormalBaeModel model = GetOrLoad(_normalBaeCache, path, () =>
        {
            NormalBaeModel m = new NormalBaeModel(NormalBaePreset.Default);
            m.LoadWeights(LoadPickle(path));
            return m;
        });
        ImageData image = request.Image;
        (int w, int h) = RoundDownToMultiple(image.Width, image.Height, 32);
        byte[] resized = ResizeRgb(image, w, h);
        Tensor pixels = NormalBaePreprocessor.Preprocess(resized, w, h);
        try
        {
            bool probe = EngineKnobs.VisionProbe.Value;
            Tensor normals = model.Forward(Backend, pixels, probe ? ProbeStats : null);
            try
            {
                byte[] rgb = NormalBaePreprocessor.PostprocessToRgb24(normals);
                return new VisionResult { Image = new ImageData { Rgb = rgb, Width = w, Height = h } };
            }
            finally
            {
                normals.Dispose();
            }
        }
        finally
        {
            pixels.Dispose();
        }
    }

    /// <summary>Open Vision Banana: segmentation (the prompt names the classes, comma-separated), instances of one noun phrase, depth or normals, each one
    /// task prompt through the image service with the photo as the reference (<see cref="OvbPerception"/>). Other modes are refused
    /// by name: the model answers only these tasks.</summary>
    private async Task<VisionResult> OpenVisionBanana(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        Func<ImageRequest, CancellationToken, Task<ImageResult>> generate = OvbPerception.Generator(_engine, spec, request);
        switch (request.Mode)
        {
            case VisionMode.Segment:
                string[] classes = (request.Prompt ?? "").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
                if (classes.Length == 0)
                    throw new ArgumentException("Open Vision Banana segments the classes its prompt names: pass them comma-separated, e.g. -p \"car,person,road\".", nameof(request));
                return OvbPerception.ToVisionResult(await OvbPerception.SegmentAsync(generate, request.Image, classes, 1,
                    OvbPerception.Seed, OvbSemsegStyle.Quickstart, cancel).ConfigureAwait(false));
            case VisionMode.Instance:
                string phrase = (request.Prompt ?? "").Trim();
                if (phrase.Length == 0 || phrase.Contains(','))
                {
                    throw new ArgumentException(
                        "Open Vision Banana segments the instances of one noun phrase: pass it as the prompt, e.g. -p \"car\".", nameof(request));
                }
                OvbInstanceSegmentation instances = await OvbPerception.InstancesAsync(generate, request.Image, phrase, OvbPerception.Seed, cancel)
                    .ConfigureAwait(false);
                return OvbPerception.ToVisionResult(instances);
            case VisionMode.Depth:
                return OvbPerception.ToVisionResult(await OvbPerception.DepthAsync(generate, request.Image, OvbPerception.Seed, cancel).ConfigureAwait(false));
            case VisionMode.Normal:
                return OvbPerception.ToVisionResult(await OvbPerception.NormalsAsync(generate, request.Image, OvbPerception.Seed, cancel).ConfigureAwait(false));
            default:
                throw new NotSupportedException(
                    $"Open Vision Banana ('{spec.Requested}') answers segment, instance, depth and normal tasks, not {request.Mode}.");
        }
    }

    /// <summary>RMBG 3.0 (background removal or matting): the Fibo 2.0 edit path draws the matte (<see cref="Rmbg3Matte"/>), which
    /// then takes the same two forms as RMBG-1.4's and BiRefNet's results. It runs through the image service, so the 8 B transformer
    /// is cached and released with the image pipelines, not with this service's vision caches.</summary>
    private async Task<VisionResult> Rmbg3(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        ImageData image = request.Image;
        byte[] alpha = await Rmbg3Matte.AlphaAsync(_engine, spec, image, cancel, request.Seed ?? Rmbg3Matte.Seed, request).ConfigureAwait(false);
        float[] coverage = new float[alpha.Length];
        for (int i = 0; i < coverage.Length; i++)
            coverage[i] = alpha[i] / 255f;
        if (request.Mode == VisionMode.Matting)
        {
            return new VisionResult
            {
                Image = new ImageData { Rgb = image.Rgb, Width = image.Width, Height = image.Height, Alpha = alpha },
                Matte = new VisionArray(coverage, image.Height, image.Width),
            };
        }
        return new VisionResult
        {
            Image = new ImageData
            {
                Rgb = RmbgBackgroundRemover.CompositeOnGray(coverage, image.Rgb, image.Width, image.Height),
                Width = image.Width,
                Height = image.Height,
                Alpha = alpha,
            },
        };
    }

    /// <summary>RMBG-1.4, or BiRefNet when its row is named: foreground cutout composited onto neutral gray-0.5 in <see cref="ImageData.Rgb"/> (what the
    /// image→3D pipelines — TripoSR / Hunyuan3D — expect from their background-removal step) plus the same matte as an
    /// 8-bit <see cref="ImageData.Alpha"/> plane, so a caller that wants a real cutout composites it against whatever
    /// it likes. One forward pass feeds both.</summary>
    private VisionResult BackgroundRemoval(ModelSpec spec, VisionRequest request)
    {
        ImageData image = request.Image;
        float[] alpha = IsBiRefNet(spec) ? BiRefNetAlpha(spec, image) : RmbgAlpha(spec, image);
        byte[] cutout = RmbgBackgroundRemover.CompositeOnGray(alpha, image.Rgb, image.Width, image.Height);
        return new VisionResult
        {
            Image = new ImageData
            {
                Rgb = cutout,
                Width = image.Width,
                Height = image.Height,
                Alpha = RmbgBackgroundRemover.AlphaToBytes(alpha),
            },
        };
    }

    /// <summary>The RMBG-1.4 matte alone, quantized to 8-bit straight coverage — what an image post step needs when it
    /// keeps the generated RGB and only wants an alpha channel, rather than the gray composite
    /// <see cref="VisionMode.BackgroundRemoval"/> returns. Shares this service's weight cache, so a generation that
    /// cuts out its result does not load a second copy of the net.</summary>
    internal byte[] Matte(ModelSpec spec, ImageData image)
    {
        ArgumentNullException.ThrowIfNull(image);
        return RmbgBackgroundRemover.AlphaToBytes(RmbgAlpha(spec, image));
    }

    /// <summary>Loads (or reuses) the RMBG net for <paramref name="spec"/> and runs it, yielding the [0,1] foreground matte at the image's own resolution.</summary>
    private float[] RmbgAlpha(ModelSpec spec, ImageData image)
    {
        string path = RequirePath(spec, "rmbg");
        BriaRmbg model = GetOrLoad(_rmbgCache, path, () =>
        {
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(path);
            _embedLoaders.Add(loader);
            BriaRmbg m = new BriaRmbg();
            m.LoadWeights(loader.GetAllTensors());
            return m;
        });
        return new RmbgBackgroundRemover(model).Alpha(Backend, image.Rgb, image.Width, image.Height);
    }

    /// <summary>BiRefNet: the foreground in <see cref="VisionResult.Image"/> with straight alpha (the source RGB untouched) and the
    /// soft matte as a float map in <see cref="VisionResult.Matte"/>. Any model outside <see cref="BiRefNetCatalog"/> is refused by name.</summary>
    private VisionResult Matting(ModelSpec spec, VisionRequest request)
    {
        if (!IsBiRefNet(spec))
            throw NoModelFor(request.Mode, spec);
        ImageData image = request.Image;
        float[] matte = BiRefNetAlpha(spec, image);
        return new VisionResult
        {
            Image = new ImageData
            {
                Rgb = image.Rgb,
                Width = image.Width,
                Height = image.Height,
                Alpha = RmbgBackgroundRemover.AlphaToBytes(matte),
            },
            Matte = new VisionArray(matte, image.Height, image.Width),
        };
    }

    /// <summary>True when <paramref name="spec"/> names a BiRefNet catalog row.</summary>
    private static bool IsBiRefNet(ModelSpec spec) =>
        spec.Catalog?.Id is { } id && BiRefNetCatalog.Ids.Contains(id, StringComparer.Ordinal);

    /// <summary>Loads (or reuses) the BiRefNet checkpoint of <paramref name="spec"/> and runs it: the [0,1] foreground matte at the image's own resolution.</summary>
    private float[] BiRefNetAlpha(ModelSpec spec, ImageData image)
    {
        string path = RequirePath(spec, spec.Catalog?.Id ?? BiRefNetMattingId);
        BiRefNetMatter matter = GetOrLoad(_birefnetCache, path, () =>
        {
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(path);
            _embedLoaders.Add(loader);
            BiRefNetMatter m = new BiRefNetMatter(BiRefNetCatalog.InputSizeOf(spec.Catalog!.Id));
            m.LoadWeights(BiRefNetCheckpointConverter.Convert(loader.GetAllTensors()));
            return m;
        });
        return matter.Matte(Backend, image.Rgb, image.Width, image.Height);
    }

    /// <summary>Real-ESRGAN: pixel-space super-resolution by the checkpoint's own factor (4 for x4plus / anime6b,
    /// 2 for x2plus). A target size runs as many passes as <see cref="UpscalePlan"/> asks for and then resizes down
    /// (bicubic, antialiased) — never a stretch past the last pass. Tiled at <see cref="UpscaleTileSize"/> input
    /// pixels so a 4 K request stays inside a fixed activation budget.</summary>
    private VisionResult Upscale(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        string path = RequirePath(spec, "real-esrgan-x4plus");
        UpscalePipeline pipeline = GetOrLoad(_upscaleCache, path, () => LoadRealEsrgan(path));
        ImageData image = request.Image;
        UpscalePlan plan = UpscalePlan.Create(
            image.Width, image.Height, pipeline.ScaleFactor, request.TargetWidth, request.TargetHeight);
        byte[] rgb = image.Rgb;
        int width = image.Width, height = image.Height;
        for (int pass = 0; pass < plan.Passes; pass++)
        {
            cancel.ThrowIfCancellationRequested();
            (rgb, width, height) = pipeline.Upscale(rgb, width, height);
        }
        if (width != plan.Width || height != plan.Height)
        {
            rgb = ResizeRgb(new ImageData { Rgb = rgb, Width = width, Height = height }, plan.Width, plan.Height);
        }
        return new VisionResult { Image = new ImageData { Rgb = rgb, Width = plan.Width, Height = plan.Height } };
    }

    /// <summary>Loads a Real-ESRGAN checkpoint — the official BasicSR <c>.pth</c> (a <c>params_ema</c> envelope the
    /// pickle loader unwraps) or a flat safetensors export — and infers the RRDBNet geometry from its keys.</summary>
    private UpscalePipeline LoadRealEsrgan(string path)
    {
        Dictionary<string, Tensor> raw;
        if (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(path);
            _embedLoaders.Add(loader);
            raw = loader.GetAllTensors();
        }
        else
        {
            raw = LoadPickle(path);
        }
        Dictionary<string, Tensor> weights = RealEsrganConverter.Convert(raw);
        RealEsrganConfig config = RealEsrganConverter.InferConfig(weights);
        RrdbNet net = new RrdbNet(config);
        net.LoadWeights(weights);
        Logs.Info($"[Vision] Real-ESRGAN x{config.Scale} loaded ({config.NumBlock} RRDB blocks) from {path}");
        return new UpscalePipeline(Backend, net, inputTileSize: UpscaleTileSize);
    }

    /// <summary>UperNet-Seg: ADE20K semantic-segmentation palette map. The reference pipeline stretch-resizes to a fixed 512×512 detect resolution.</summary>
    private VisionResult SegMap(ModelSpec spec, VisionRequest request)
    {
        string path = RequirePath(spec, "upernet-seg");
        UperNetSegModel model = GetOrLoad(_upernetCache, path, () =>
        {
            UperNetSegModel m = new UperNetSegModel();
            m.LoadWeights(LoadPickle(path));
            return m;
        });
        ImageData image = request.Image;
        const int size = UperNetSegPreprocessor.ReferenceSize;
        byte[] resized = ResizeRgb(image, size, size);
        Tensor pixels = UperNetSegPreprocessor.Preprocess(resized, size, size);
        try
        {
            bool probe = EngineKnobs.VisionProbe.Value;
            Tensor logits = model.Forward(Backend, pixels, probe ? ProbeStats : null);
            try
            {
                byte[] classMap = UperNetSegPreprocessor.Argmax(logits);
                byte[] palette = Ade20kPalette.Colorize(classMap);
                return new VisionResult { Image = new ImageData { Rgb = palette, Width = size, Height = size } };
            }
            finally
            {
                logits.Dispose();
            }
        }
        finally
        {
            pixels.Dispose();
        }
    }

    /// <summary>Resolves the checkpoint path for a single-asset catalog model, or throws naming BOTH the caller's
    /// own selection and the family it resolved to — <paramref name="label"/> alone is a literal the caller may
    /// never have typed.</summary>
    private static string RequirePath(ModelSpec spec, string label) =>
        spec.LocalPath
        ?? throw new FileNotFoundException(
            $"No checkpoint found for model '{spec.Catalog?.Id ?? spec.Requested}' (resolved to the '{label}' "
            + $"family). Supply its local path, or select '{label}' to auto-download it.");

    /// <summary>Loads a raw <c>.pt</c>/<c>.pth</c> checkpoint and tracks its loader for the service's lifetime (its tensors are only valid while the loader is alive — see <see cref="_annotatorLoaders"/>).</summary>
    private Dictionary<string, Tensor> LoadPickle(string path)
    {
        lock (_embedLock)
        {
            PytorchPickleLoader loader = new PytorchPickleLoader();
            loader.Load(path);
            _annotatorLoaders.Add(loader);
            return loader.GetAllTensors();
        }
    }

    /// <summary>A sibling file in the same directory as <paramref name="path"/> — used to switch the Lineart checkpoint between its two co-located variants without re-resolving the catalog spec.</summary>
    private static string SiblingPath(string path, string fileName) =>
        Path.Combine(Path.GetDirectoryName(path) ?? ".", fileName);

    /// <summary>Diagnostic: when <c>diagnostics.visionProbe=true</c>, logs min/max/mean/NaN/Inf for a named intermediate tensor. Used to bisect where a CUDA-backend forward pass first diverges.</summary>
    private static unsafe void ProbeStats(string label, Tensor t)
    {
        Tensor f32 = t.DType == DType.F32 ? t : t.CastTo(DType.F32);
        float* p = (float*)f32.DataPointer;
        long n = f32.ElementCount;
        float mn = float.MaxValue, mx = float.MinValue; double sum = 0; long nanCount = 0, infCount = 0;
        for (long e = 0; e < n; e++)
        {
            float v = p[e];
            if (float.IsNaN(v)) { nanCount++; continue; }
            if (float.IsInfinity(v)) { infCount++; continue; }
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += v;
        }
        Logs.Warning(
            $"[vision-probe] {label}: shape=[{string.Join(",", Enumerable.Range(0, t.Shape.Rank).Select(i => t.Shape[i]))}] min={mn:F4} max={mx:F4} mean={sum / n:F4} nan={nanCount} inf={infCount}");
        if (!ReferenceEquals(f32, t)) f32.Dispose();
    }

    /// <summary>Rounds an image's dimensions down to the nearest multiple, with a floor of one multiple.</summary>
    private static (int Width, int Height) RoundDownToMultiple(int width, int height, int multiple) =>
        (Math.Max(multiple, width / multiple * multiple), Math.Max(multiple, height / multiple * multiple));

    /// <summary>Bicubic-resizes an RGB24 image to new dimensions (no-op copy when the size already matches).</summary>
    private static byte[] ResizeRgb(ImageData image, int width, int height)
    {
        if (image.Width == width && image.Height == height)
        {
            return image.Rgb;
        }
        float[] resizedF = new float[(long)width * height * 3];
        Resample.BicubicHwc8(image.Rgb, image.Width, image.Height, 3, resizedF, width, height, -0.5f, antialias: true);
        byte[] result = new byte[resizedF.Length];
        for (int i = 0; i < resizedF.Length; i++)
        {
            result[i] = (byte)Math.Clamp((int)MathF.Round(resizedF[i]), 0, 255);
        }
        return result;
    }

    /// <summary>Wraps a [0,1] grayscale buffer as a replicated-RGB <see cref="ImageData"/>.</summary>
    private static ImageData GrayscaleResult(float[] unit, int width, int height) =>
        new ImageData { Rgb = ImageTensor.UnitGrayscaleToRgb24(unit), Width = width, Height = height };

    /// <summary>Normalizes the CLS token (sequence position 0) of a single <c>[1, seqLen, hidden]</c> image.</summary>
    internal static float[] PoolImageCls(Tensor hidden)
    {
        if (hidden.Shape.Rank != 3 || hidden.Shape[0] != 1 || hidden.Shape[1] < 1 || hidden.Shape[2] < 1)
            throw new ArgumentException("Expected one image with at least one non-empty CLS token.", nameof(hidden));
        int hiddenSize = checked((int)hidden.Shape[2]);
        Tensor f32 = hidden.DType == DType.F32 ? hidden : hidden.CastTo(DType.F32);
        try
        {
            return L2Normalize(f32.AsReadOnlySpan<float>()[..hiddenSize]);
        }
        finally
        {
            if (!ReferenceEquals(f32, hidden)) f32.Dispose();
        }
    }

    /// <summary>L2-normalizes a <c>[1, dim]</c> (or flat <c>[dim]</c>) tensor into a unit-vector array.</summary>
    private static unsafe float[] L2Normalize(Tensor t)
    {
        Tensor f32 = t.DType == DType.F32 ? t : t.CastTo(DType.F32);
        try
        {
            int n = (int)f32.ElementCount;
            float* p = (float*)f32.DataPointer;
            return L2Normalize(new ReadOnlySpan<float>(p, n));
        }
        finally
        {
            if (!ReferenceEquals(f32, t)) f32.Dispose();
        }
    }

    /// <summary>L2-normalizes a flat vector into a unit-vector array.</summary>
    private static float[] L2Normalize(ReadOnlySpan<float> v)
    {
        double sumSq = 0;
        for (int i = 0; i < v.Length; i++) sumSq += (double)v[i] * v[i];
        float invNorm = sumSq < 1e-24 ? 1f : (float)(1.0 / Math.Sqrt(sumSq));
        float[] result = new float[v.Length];
        for (int i = 0; i < v.Length; i++) result[i] = v[i] * invNorm;
        return result;
    }

    /// <summary>Cache-or-load under a lock, keyed by checkpoint path — models stay resident for the service's life.</summary>
    private T GetOrLoad<T>(Dictionary<string, T> cache, string path, Func<T> load) where T : class
    {
        lock (_embedLock)
        {
            if (cache.TryGetValue(path, out T? cached))
            {
                return cached;
            }
            T created = load();
            cache[path] = created;
            return created;
        }
    }

    /// <summary>Detect: RT-DETR / YOLO for the closed-vocabulary targets, Grounding DINO for a free-text prompt.</summary>
    private VisionResult Detect(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        VisionTarget target = VisionTargetRouter.Parse(request.Prompt, VisionMode.Detect);
        IReadOnlyList<Detection> detections = RunDetector(spec, request, target);
        cancel.ThrowIfCancellationRequested();
        return new VisionResult { Detections = Select(detections, target) };
    }

    /// <summary>Segment: CLIPSeg for a free-text prompt, otherwise a detector's boxes refined by SAM 2 (falling back to box rasterization). Masks come back at source resolution as grayscale replicated into RGB.</summary>
    private VisionResult Segment(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        VisionTarget target = VisionTargetRouter.Parse(request.Prompt, VisionMode.Segment);
        ImageData image = request.Image;
        if (target.Kind == VisionTargetKind.ClipSeg)
        {
            string dir = VisionModelPaths.FindClipSegDirectory(spec.LocalPath)
                ?? throw new FileNotFoundException(
                    "CLIPSeg model not found. Place the 'clipseg-rd64-refined' folder (with model.safetensors) inside "
                    + $"a '{VisionModelPaths.ClipSegFolder}' folder under '{RepoPaths.ModelsRoot()}'.");
            byte[]? mask = _clipSeg.Segment(Backend, dir, image, target.Query, MaskThreshold(request));
            return new VisionResult
            {
                Masks = mask is null ? [] : [VisionMasks.ToImageData(mask, image.Width, image.Height)],
            };
        }
        // "-m sam" selects SAM 2 itself as the model: spec.LocalPath is the SAM 2 refiner checkpoint, not a
        // detector — the box source falls back to whatever detector is conventionally staged (RT-DETR by
        // default, same as an empty prompt with no model selected at all).
        bool isSamPrimary = string.Equals(spec.Catalog?.Id, "sam", StringComparison.OrdinalIgnoreCase);
        ModelSpec detectorSpec = isSamPrimary ? spec with { LocalPath = null } : spec;
        IReadOnlyList<Detection> detections = Select(RunDetector(detectorSpec, request, target), target);
        string? sam2 = isSamPrimary ? spec.LocalPath : ResolveSam2(spec);
        if (sam2 is null)
        {
            Logs.Info("[Vision] SAM 2 checkpoint not installed — returning bounding-box masks. Place a converted "
                + $"sam2_hiera_*.safetensors in a '{VisionModelPaths.Sam2Folder}' folder for pixel-accurate masks.");
        }
        List<ImageData> masks = new List<ImageData>(detections.Count);
        foreach (Detection d in detections)
        {
            cancel.ThrowIfCancellationRequested();
            byte[] mask = _sam2.TryRefine(Backend, sam2, image, d.X, d.Y, d.X + d.Width, d.Y + d.Height)
                ?? VisionMasks.RasterizeBox(d.X, d.Y, d.X + d.Width, d.Y + d.Height, image.Width, image.Height);
            masks.Add(VisionMasks.ToImageData(mask, image.Width, image.Height));
        }
        return new VisionResult { Masks = masks };
    }

    /// <summary>Runs the detector the parsed target routes to and returns its raw pixel-space boxes.</summary>
    private IReadOnlyList<Detection> RunDetector(ModelSpec spec, VisionRequest request, VisionTarget target)
    {
        float threshold = MaskThreshold(request);
        switch (target.Kind)
        {
            case VisionTargetKind.Yolo:
            {
                string path = VisionModelPaths.FindYolo(target.ModelName, spec.LocalPath)
                    ?? throw new FileNotFoundException(
                        $"YOLO model '{target.ModelName}' not found. Place a .safetensors YOLO model in a "
                        + $"'{VisionModelPaths.YoloFolder}' folder under '{RepoPaths.ModelsRoot()}' (the engine loads "
                        + "safetensors, not Ultralytics .pt files).");
                return _yolo.Detect(Backend, path, request.Image, threshold);
            }
            case VisionTargetKind.GroundingDino:
            {
                (string? checkpoint, string? vocab) = VisionModelPaths.FindGroundingDino(spec.LocalPath);
                if (checkpoint is null || vocab is null)
                {
                    throw new FileNotFoundException(
                        "Grounding DINO model not found. Place 'model.safetensors' and 'vocab.txt' (from "
                        + $"IDEA-Research/grounding-dino-tiny) in a '{VisionModelPaths.GroundingDinoFolder}' folder "
                        + $"under '{RepoPaths.ModelsRoot()}'.");
                }
                return _dino.Detect(Backend, checkpoint, vocab, request.Image, target.Query, threshold);
            }
            case VisionTargetKind.RtDetr:
            {
                string path = VisionModelPaths.FindCheckpoint(spec.LocalPath, VisionModelPaths.RtDetrFolder)
                    ?? throw new FileNotFoundException(
                        "RT-DETR model not found. Place a converted rtdetr_r18vd .safetensors in a "
                        + $"'{VisionModelPaths.RtDetrFolder}' folder under '{RepoPaths.ModelsRoot()}'.");
                return _rtDetr.Detect(Backend, path, request.Image, threshold);
            }
            default:
                throw new NotSupportedException($"Vision target '{target.Kind}' produces no bounding boxes.");
        }
    }

    /// <summary>Clamps the request threshold into the open interval detectors expect; out-of-range falls back to 0.25.</summary>
    private static float MaskThreshold(VisionRequest request)
    {
        float threshold = (float)request.Threshold;
        return threshold > 0f && threshold < 1f ? threshold : 0.25f;
    }

    /// <summary>Applies the target's class filter, sorts left-to-right, and narrows to a single detection when the target carried an explicit index.</summary>
    private static IReadOnlyList<Detection> Select(IReadOnlyList<Detection> detections, VisionTarget target)
    {
        IEnumerable<Detection> query = detections;
        if (target.ClassFilter.Length > 0)
        {
            query = query.Where(d => d.Label.Contains(target.ClassFilter, StringComparison.OrdinalIgnoreCase));
        }
        List<Detection> sorted = query.OrderBy(d => d.X).ToList();
        if (target.Index < 0 || sorted.Count == 0)
        {
            return sorted;
        }
        int index = target.Index < sorted.Count ? target.Index : 0;
        return [sorted[index]];
    }

    /// <summary>SAM 2 checkpoint: an explicit <see cref="Sam2AuxKey"/> aux path wins, else the conventional folder.</summary>
    private static string? ResolveSam2(ModelSpec spec)
    {
        spec.Aux.TryGetValue(Sam2AuxKey, out string? aux);
        return VisionModelPaths.FindSam2(aux);
    }

    /// <summary>The engine's compute backend, created on first use.</summary>
    private IBackend Backend => _engine.Backend;

    /// <summary>Releases every loaded model. The engine's free memory calls this on the live service and keeps using it, so the caches are emptied
    /// too: a model whose weights mapping is closed must not be handed out again (the next RMBG cutout after a free used to fail with
    /// "Cannot access a disposed object: MmapHandle"). The next request loads afresh.</summary>
    public void Dispose()
    {
        _rtDetr.Dispose();
        _yolo.Dispose();
        _dino.Dispose();
        _clipSeg.Dispose();
        _sam2.Dispose();
        lock (_dinov3Lock)
        lock (_embedLock)
        {
            foreach (Dinov3VisionEncoder encoder in _dinov3Cache.Values) encoder.Dispose();
            foreach (BiRefNetMatter matter in _birefnetCache.Values) matter.Dispose();
            foreach (DepthPro2Model model in _depthPro2Cache.Values) model.Dispose();
            foreach (Da3Model model in _da3Cache.Values) model.Dispose();
            foreach (DepthPro2FocalEstimator estimator in _depthPro2FocalCache.Values) estimator.Dispose();
            foreach (ClipModelLoader loader in _clipCache.Values) loader.Dispose();
            foreach (SafeTensorsLoader loader in _embedLoaders) loader.Dispose();
            foreach (PytorchPickleLoader loader in _annotatorLoaders) loader.Dispose();
            _clipCache.Clear();
            _siglipCache.Clear();
            _dinov2Cache.Clear();
            _dinov3Cache.Clear();
            _depthCache.Clear();
            _hedCache.Clear();
            _lineartCache.Clear();
            _normalBaeCache.Clear();
            _upernetCache.Clear();
            _rmbgCache.Clear();
            _birefnetCache.Clear();
            _upscaleCache.Clear();
            _depthPro2Cache.Clear();
            _depthPro2FocalCache.Clear();
            _embedLoaders.Clear();
            _annotatorLoaders.Clear();
        }
    }

    /// <summary>How many models of all kinds the service holds (a test hook for the release above).</summary>
    internal int CachedModelCount
    {
        get
        {
            lock (_embedLock)
            {
                return _clipCache.Count + _siglipCache.Count + _dinov2Cache.Count + _dinov3Cache.Count + _depthCache.Count + _hedCache.Count + _lineartCache.Count + _normalBaeCache.Count
                    + _upernetCache.Count + _rmbgCache.Count + _birefnetCache.Count + _upscaleCache.Count + _depthPro2Cache.Count + _depthPro2FocalCache.Count
                    + _embedLoaders.Count + _annotatorLoaders.Count;
            }
        }
    }
}
