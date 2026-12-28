using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>What the backbone hands the head: the four taps' patch features <c>[views, patches, 2C]</c> and the last tap's camera token <c>[views, 2C]</c>, both in the
/// order the views were given, and the view that was the reference. The caller owns the tensors.</summary>
public sealed class Da3BackboneOutput : IDisposable
{
    internal Da3BackboneOutput(Tensor[] features, Tensor cameraToken, int referenceView)
    {
        Features = features;
        CameraToken = cameraToken;
        ReferenceView = referenceView;
    }

    /// <summary>One tensor per tap.</summary>
    public Tensor[] Features { get; }

    /// <summary>The camera token of the last tap before its norm, the input of the camera decoder.</summary>
    public Tensor CameraToken { get; }

    /// <summary>The view moved to the front for the alternating blocks (0 when fewer than three views, or the strategy is <see cref="Da3ReferenceStrategy.First"/>).</summary>
    public int ReferenceView { get; }

    public void Dispose()
    {
        foreach (Tensor feature in Features) feature.Dispose();
        CameraToken.Dispose();
    }
}

/// <summary>The Depth Anything 3 backbone: <see cref="Dinov2VisionEncoder"/>'s patch embedding, position embedding, blocks and final norm, run in the model's order.
/// Blocks before <see cref="Da3Preset.AltStart"/> and every even block after it run each view on its own; every odd block after it runs all views as one sequence. At
/// <c>AltStart</c> the CLS token of each view becomes a learned camera token (the reference view's own, the others' shared one). From <c>AltStart - 1</c> a reference view
/// is moved to the front when three or more views are given. A tap concatenates the last per-view block's output and the normed current output.</summary>
public sealed class Da3Backbone : IDisposable
{
    private readonly Da3Preset _preset;
    private readonly Dinov2VisionEncoder _encoder;
    private Tensor? _cameraToken;   // [1, 2, C]
    private readonly List<Tensor> _owned = [];   // the permuted Q/K copies made at load
    private int _headDim;

    internal (int Width, int Height)? CachedPositionGrid => _encoder.CachedPositionGrid;

    public Da3Backbone(Da3Preset preset)
    {
        ArgumentNullException.ThrowIfNull(preset);
        _preset = preset;
        _encoder = new Dinov2VisionEncoder(preset.Backbone);
        _headDim = preset.Backbone.HiddenSize / preset.Backbone.NumHeads;
    }

    /// <summary>Loads the backbone from an official or Comfy-Org checkpoint's tensors.</summary>
    internal void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, Da3Layout layout)
    {
        ReleaseOwned();
        _encoder.LoadWeights(layout.BackboneWeights(weights, _preset, _owned));
        _cameraToken = Dinov2VisionEncoder.F32(weights[layout.BackboneKey(layout.CameraTokenName)]);
    }

    /// <summary>Frees the permuted copies made at load; the other tensors are the loader's. Free the weights from a device first.</summary>
    public void Dispose() => ReleaseOwned();

    private void ReleaseOwned()
    {
        _encoder.ReleasePositionCache();
        foreach (Tensor copy in _owned) copy.Dispose();
        _owned.Clear();
        _cameraToken = null;
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _encoder.EnumerateWeights()) yield return t;
        if (_cameraToken is not null) yield return _cameraToken;
    }

    /// <summary>Encodes <paramref name="pixels"/> <c>[views, 3, H, W]</c> (H and W multiples of 14, ImageNet-normalized) as one scene.
    /// <paramref name="tap"/> receives named intermediates for the parity harness (<c>embed</c>, <c>blk{i}</c>).</summary>
    public Da3BackboneOutput Encode(IBackend backend, Tensor pixels, Da3ReferenceStrategy strategy = Da3ReferenceStrategy.SaddleBalanced,
        Action<string, Tensor>? tap = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (_cameraToken is null) throw new InvalidOperationException("Call LoadWeights first.");
        int patch = _preset.Backbone.PatchSize;
        if (pixels.Shape.Rank != 4 || pixels.Shape[1] != 3 || pixels.Shape[2] % patch != 0 || pixels.Shape[3] % patch != 0)
            throw new ArgumentException($"pixels must be [views,3,H,W] with H and W multiples of {patch}; got {pixels.Shape}.", nameof(pixels));

        int views = (int)pixels.Shape[0], gridH = (int)pixels.Shape[2] / patch, gridW = (int)pixels.Shape[3] / patch;
        int hidden = _preset.Backbone.HiddenSize, tokens = 1 + gridH * gridW;
        int alt = _preset.AltStart, last = _preset.OutLayers.Max();
        (Tensor localCos, Tensor localSin) = Da3RopeTables.PerView(views, gridH, gridW, _headDim);
        (Tensor globalCos, Tensor globalSin) = Da3RopeTables.AllViews(views, gridH, gridW, _headDim);

        Tensor x = _encoder.Embed(backend, pixels);
        Tensor localX = x;   // the last per-view block's output (shared with x until a global block runs)
        Tensor[] features = new Tensor[_preset.OutLayers.Length];
        Tensor? cameraToken = null;
        int reference = 0;
        int[]? order = null;
        try
        {
            tap?.Invoke("embed", x);
            for (int i = 0; i <= last; i++)
            {
                if (i == alt - 1 && views >= Da3ReferenceView.MinViews)
                {
                    reference = Da3ReferenceView.Select(ClsTokens(backend, x), views, hidden, strategy);
                    order = Da3ReferenceView.Order(views, reference);
                    Tensor reordered = Gather(backend, x, order);
                    if (!ReferenceEquals(x, localX)) localX.Dispose();
                    x.Dispose();
                    x = localX = reordered;
                }

                if (i == alt)
                {
                    Tensor replaced = ReplaceCameraTokens(backend, x, views, tokens, hidden);
                    if (!ReferenceEquals(x, localX)) localX.Dispose();
                    x.Dispose();
                    x = localX = replaced;
                }

                Dinov2Layer layer = _encoder.Layer(i);
                bool rotate = i >= alt;
                if (rotate && i % 2 == 1)
                {
                    using Tensor joint = x.Reshape(new TensorShape(1, (long)views * tokens, hidden));
                    Tensor output = layer.Forward(backend, joint, globalCos, globalSin).IntoShape(new TensorShape(views, tokens, hidden));
                    if (!ReferenceEquals(x, localX)) x.Dispose();
                    x = output;
                }
                else
                {
                    Tensor output = rotate ? layer.Forward(backend, x, localCos, localSin) : layer.Forward(backend, x);
                    if (!ReferenceEquals(x, localX)) x.Dispose();
                    localX.Dispose();
                    x = localX = output;
                }
                tap?.Invoke($"blk{i}", x);

                int slot = Array.IndexOf(_preset.OutLayers, i);
                if (slot < 0) continue;
                features[slot] = TapFeatures(backend, localX, x, views, tokens, hidden);
                if (i == last) cameraToken = TapCameraToken(backend, localX, x, views, hidden);
            }

            if (order is not null)
            {
                int[] restore = Da3ReferenceView.Restore(views, reference);
                for (int s = 0; s < features.Length; s++)
                {
                    Tensor restored = Gather(backend, features[s], restore);
                    features[s].Dispose();
                    features[s] = restored;
                }
                Tensor restoredCamera = Gather(backend, cameraToken!, restore);
                cameraToken!.Dispose();
                cameraToken = restoredCamera;
            }

            Da3BackboneOutput result = new(features, cameraToken!, reference);
            features = [];
            cameraToken = null;
            return result;
        }
        finally
        {
            if (!ReferenceEquals(x, localX)) localX.Dispose();
            x.Dispose();
            foreach (Tensor? feature in features) feature?.Dispose();
            cameraToken?.Dispose();
            localCos.Dispose();
            localSin.Dispose();
            globalCos.Dispose();
            globalSin.Dispose();
        }
    }

    // [views, patches, 2C]: the patch rows of [last per-view output | final-normed current output].
    private Tensor TapFeatures(IBackend backend, Tensor localX, Tensor x, int views, int tokens, int hidden)
    {
        using Tensor normed = _encoder.FinalNorm(backend, x);
        using Tensor joined = new(new TensorShape(views, tokens, 2 * hidden), DType.F32);
        backend.Concat(joined, [localX, normed], 2);
        Tensor patches = new(new TensorShape(views, tokens - 1, 2 * hidden), DType.F32);
        StridedCopies.SliceAxis(backend, patches, joined, 1, 1, tokens - 1);
        return patches;
    }

    // [views, 2C]: the CLS-slot (camera token) rows of [last per-view output | current output], before the norm.
    private static Tensor TapCameraToken(IBackend backend, Tensor localX, Tensor x, int views, int hidden)
    {
        using Tensor first = new(new TensorShape(views, 1, hidden), DType.F32);
        using Tensor second = new(first.Shape, DType.F32);
        StridedCopies.SliceAxis(backend, first, localX, 1, 0, 1);
        StridedCopies.SliceAxis(backend, second, x, 1, 0, 1);
        Tensor joined = new(new TensorShape(views, 1, 2 * hidden), DType.F32);
        backend.Concat(joined, [first, second], 2);
        return joined.IntoShape(new TensorShape(views, 2 * hidden));
    }

    // The views' CLS rows as a flat host array [views, C].
    private static float[] ClsTokens(IBackend backend, Tensor x)
    {
        using Tensor cls = new(new TensorShape(x.Shape[0], 1, x.Shape[2]), DType.F32);
        StridedCopies.SliceAxis(backend, cls, x, 1, 0, 1);
        return cls.AsSpan<float>().ToArray();
    }

    // x with the CLS row of every view replaced by the learned camera token: the first view's by token 0, the others' by token 1.
    private Tensor ReplaceCameraTokens(IBackend backend, Tensor x, int views, int tokens, int hidden)
    {
        Tensor rows = new(new TensorShape(views, 1, hidden), DType.F32);
        ReadOnlySpan<float> camera = _cameraToken!.AsReadOnlySpan<float>();
        Span<float> dst = rows.AsSpan<float>();
        for (int v = 0; v < views; v++) camera.Slice(v == 0 ? 0 : hidden, hidden).CopyTo(dst.Slice(v * hidden, hidden));
        using (rows)
        {
            using Tensor patches = new(new TensorShape(views, tokens - 1, hidden), DType.F32);
            StridedCopies.SliceAxis(backend, patches, x, 1, 1, tokens - 1);
            Tensor replaced = new(x.Shape, DType.F32);
            backend.Concat(replaced, [rows, patches], 1);
            return replaced;
        }
    }

    // The views of x [views, ...] in the given order, as a new tensor.
    private static Tensor Gather(IBackend backend, Tensor x, int[] order)
    {
        List<Tensor> slices = [];
        try
        {
            foreach (int view in order)
            {
                TensorShape shape = x.Shape.Rank == 3 ? new TensorShape(1, x.Shape[1], x.Shape[2]) : new TensorShape(1, x.Shape[1]);
                Tensor slice = new(shape, DType.F32);
                slices.Add(slice);
                StridedCopies.SliceAxis(backend, slice, x, 0, view, 1);
            }
            Tensor result = new(x.Shape, DType.F32);
            backend.Concat(result, [.. slices], 0);
            return result;
        }
        finally
        {
            foreach (Tensor slice in slices) slice.Dispose();
        }
    }
}
