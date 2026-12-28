using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>What <see cref="Da3Model"/> predicts for <see cref="Views"/> views of <see cref="Height"/>×<see cref="Width"/> pixels, in the order the views were given. Depth is
/// relative (a scale shared by the views, not metres); confidences are at least 1.</summary>
public sealed record Da3Prediction(Da3HeadOutput Head, float[] PoseEncoding, Da3Camera[] Cameras, int ReferenceView)
{
    public int Views => Head.Views;
    public int Height => Head.Height;
    public int Width => Head.Width;

    /// <summary>Depth, <c>[views, H, W]</c> row-major.</summary>
    public float[] Depth => Head.Depth;

    /// <summary>Depth confidence, <c>[views, H, W]</c>.</summary>
    public float[] DepthConfidence => Head.DepthConfidence;
}

/// <summary>Depth Anything 3 any-view model (<c>DA3-SMALL</c>, <c>DA3-BASE</c>): <see cref="Da3Backbone"/>, <see cref="Da3DualHead"/> and the camera decoder. Views of one scene are
/// attended together, so one view is single-image depth and several are multi-view depth with poses.</summary>
public sealed class Da3Model : IDisposable
{
    private readonly Da3Backbone _backbone;
    private readonly Da3DualHead _head;
    private readonly Da3CameraDecoder _camera = new();
    private bool _loaded;

    /// <summary>The most views one request attends together. Every view's patch tokens attend to every other view's in the all-view blocks, so the cost grows with the
    /// square of the views (8 views at the default 504 px long side are about 10,000 tokens).</summary>
    public const int MaxViews = 8;

    public Da3Preset Preset { get; }
    internal (int Width, int Height)? CachedPositionGrid => _backbone.CachedPositionGrid;

    public Da3Model(Da3Preset preset)
    {
        ArgumentNullException.ThrowIfNull(preset);
        if (preset.IsSingleView) throw new ArgumentException("This is a single-view preset; use Da3SingleViewModel.", nameof(preset));
        Preset = preset;
        _backbone = new Da3Backbone(preset);
        _head = new Da3DualHead(preset);
    }

    /// <summary>Loads an official (<c>model.backbone.pretrained.*</c>) or Comfy-Org repack (<c>model.backbone.embeddings.*</c>) checkpoint's tensors; the preset must be the one
    /// <see cref="Da3Preset.FromWeights"/> reads from them.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        // Only F32 is read in place: another dtype would be widened into copies nothing frees, and the official releases are F32.
        foreach ((string key, Tensor tensor) in weights)
            if (tensor.DType != DType.F32) throw new NotSupportedException($"Depth Anything 3 takes F32 weights; '{key}' is {tensor.DType}.");
        Da3Layout layout = Da3Layout.Detect(weights);
        try
        {
            _backbone.LoadWeights(weights, layout);
            _head.LoadWeights(weights, layout.Root + "head");
            _camera.LoadWeights(weights, layout.Root + "cam_dec");
            _loaded = true;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _backbone.EnumerateWeights()) yield return t;
        foreach (Tensor t in _head.EnumerateWeights()) yield return t;
        foreach (Tensor t in _camera.EnumerateWeights()) yield return t;
    }

    /// <summary>Predicts for <paramref name="pixels"/> <c>[views, 3, H, W]</c> (H and W multiples of 14, ImageNet-normalized, see <see cref="Da3Preprocessor"/>).
    /// <paramref name="tap"/> receives named intermediates for the parity harness.</summary>
    public Da3Prediction Forward(IBackend backend, Tensor pixels, Da3ReferenceStrategy strategy = Da3ReferenceStrategy.SaddleBalanced,
        Action<string, Tensor>? tap = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (!_loaded) throw new InvalidOperationException("Call LoadWeights first.");
        int height = (int)pixels.Shape[2], width = (int)pixels.Shape[3], patch = Preset.Backbone.PatchSize;

        using Da3BackboneOutput features = _backbone.Encode(backend, pixels, strategy, tap);
        Da3HeadOutput head = _head.Forward(backend, features.Features, height / patch, width / patch, height, width, tap);
        float[] pose = _camera.Forward(backend, features.CameraToken);
        Da3Camera[] cameras = new Da3Camera[head.Views];
        for (int v = 0; v < cameras.Length; v++) cameras[v] = Da3Camera.FromPoseEncoding(pose.AsSpan(v * 9, 9), height, width);
        return new Da3Prediction(head, pose, cameras, features.ReferenceView);
    }

    /// <summary>Frees the permuted Q/K copies and position caches. The other weights are borrowed from the loader. Free device weights first.</summary>
    public void Dispose()
    {
        _loaded = false;
        _backbone.Dispose();
        _head.ReleasePositionCache();
    }
}
