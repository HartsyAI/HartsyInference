using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.DepthAnything;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>What <see cref="Da3SingleViewModel"/> predicts for <see cref="Images"/> images of <see cref="Height"/>×<see cref="Width"/> pixels, each on its own. Depth is the
/// network's own positive depth (larger is farther); sky is the sky decoder's ReLU logit, not a probability (see <see cref="Da3SkyFill"/>).</summary>
public sealed record Da3SingleViewPrediction(float[] Depth, float[] Sky, int Images, int Height, int Width)
{
    /// <summary>Pixels of one image.</summary>
    public int Plane => Height * Width;

    /// <summary>The depth of <paramref name="image"/>, <c>[H, W]</c> row-major.</summary>
    public ReadOnlySpan<float> DepthOf(int image) => Depth.AsSpan(image * Plane, Plane);

    /// <summary>The sky logit of <paramref name="image"/>, <c>[H, W]</c> row-major.</summary>
    public ReadOnlySpan<float> SkyOf(int image) => Sky.AsSpan(image * Plane, Plane);
}

/// <summary>Depth Anything 3's single-view models (<c>DA3MONO-LARGE</c>, <c>DA3METRIC-LARGE</c>): the plain DINOv2 ViT-L of <see cref="DepthAnythingV2Model"/> (four final-normed taps, no
/// camera token, RoPE or all-view attention) into a <see cref="DptHead"/> with <c>exp</c> depth and a sky decoder. The images of one call are independent of each other.</summary>
public sealed class Da3SingleViewModel : IDisposable
{
    private readonly Dinov2VisionEncoder _backbone;
    private readonly DptHead _head;
    private bool _loaded;

    /// <summary>Images per forward pass. They share no attention, so this only bounds the activation memory of one call.</summary>
    public const int MaxImages = 4;

    public Da3Preset Preset { get; }
    internal (int Width, int Height)? CachedPositionGrid => _backbone.CachedPositionGrid;

    public Da3SingleViewModel(Da3Preset preset)
    {
        ArgumentNullException.ThrowIfNull(preset);
        if (!preset.IsSingleView) throw new ArgumentException("An any-view preset; use Da3Model.", nameof(preset));
        Preset = preset;
        _backbone = new Dinov2VisionEncoder(preset.Backbone);
        _head = new DptHead(preset.Backbone.HiddenSize, preset.Features, preset.OutChannels);
    }

    /// <summary>Loads an official (<c>model.backbone.pretrained.*</c>) or Comfy-Org repack (<c>model.backbone.embeddings.*</c>) checkpoint's tensors. The tensors stay the
    /// loader's: they are read in place, so they must be F32 (the official releases are).</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        foreach ((string key, Tensor tensor) in weights)
            if (tensor.DType != DType.F32) throw new NotSupportedException($"Depth Anything 3 takes F32 weights; '{key}' is {tensor.DType}.");
        Da3Layout layout = Da3Layout.Detect(weights);
        _loaded = false;
        _backbone.ReleasePositionCache();
        List<Tensor> owned = [];
        _backbone.LoadWeights(layout.BackboneWeights(weights, Preset, owned));   // a single-view model permutes nothing, so nothing is owned
        _head.LoadWeights(weights, layout.Root + "head", coarsestHasSkipUnit: false, skyHead: true);
        _loaded = true;
    }

    /// <summary>Discards the interpolated position cache. All loaded weights remain the caller's.</summary>
    public void Dispose()
    {
        _loaded = false;
        _backbone.ReleasePositionCache();
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _backbone.EnumerateWeights()) yield return t;
        foreach (Tensor t in _head.EnumerateWeights()) yield return t;
    }

    /// <summary>Predicts for <paramref name="pixels"/> <c>[images, 3, H, W]</c> (H and W multiples of 14, ImageNet-normalized, see <see cref="Da3Preprocessor"/>).
    /// <paramref name="tap"/> receives named intermediates for the parity harness.</summary>
    public Da3SingleViewPrediction Forward(IBackend backend, Tensor pixels, Action<string, Tensor>? tap = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (!_loaded) throw new InvalidOperationException("Call LoadWeights first.");
        int patch = Preset.Backbone.PatchSize;
        if (pixels.Shape.Rank != 4 || pixels.Shape[1] != 3 || pixels.Shape[2] % patch != 0 || pixels.Shape[3] % patch != 0)
            throw new ArgumentException($"pixels must be [images,3,H,W] with H and W multiples of {patch}; got {pixels.Shape}.", nameof(pixels));
        int images = (int)pixels.Shape[0], height = (int)pixels.Shape[2], width = (int)pixels.Shape[3];

        // Replace each tap with its owned patch copy so cleanup also covers any unprocessed taps.
        Tensor[] features = _backbone.EncodeIntermediates(backend, pixels, Preset.OutLayers);
        Tensor depth, sky;
        try
        {
            for (int i = 0; i < features.Length; i++)
            {
                Tensor sequence = features[i];
                features[i] = DepthAnythingV2Model.SlicePatchTokens(sequence, 1 + Preset.Backbone.NumRegisterTokens);
                sequence.Dispose();
                tap?.Invoke($"feat_{i}", features[i]);
            }
            (depth, sky) = _head.ForwardWithSky(backend, features, height / patch, width / patch, tap);
        }
        finally
        {
            foreach (Tensor feature in features) feature.Dispose();
        }
        using (depth) using (sky)
        {
            return new Da3SingleViewPrediction(depth.AsReadOnlySpan<float>().ToArray(), sky.AsReadOnlySpan<float>().ToArray(), images, height, width);
        }
    }
}

/// <summary>Depth Anything 3's sky handling for the single-view models (upstream <c>_process_mono_sky_estimation</c>): a pixel is sky when the sky logit is at least
/// <see cref="NonSkyBelow"/>; when more than 10 pixels are sky and more than 10 are not, the sky pixels' depth becomes the 99th percentile of the non-sky depth, so sky reads as
/// far rather than as noise.</summary>
public static class Da3SkyFill
{
    /// <summary>A pixel below this sky logit is non-sky (upstream's <c>compute_sky_mask</c> threshold, used for the fill).</summary>
    public const float NonSkyBelow = 0.3f;

    /// <summary>The sky logit at or above which the exported sky mask is set (upstream's <c>Prediction.sky</c> threshold).</summary>
    public const float ExportedSkyAt = 0.5f;

    private const int MinPixels = 10;

    /// <summary>Returns <paramref name="depth"/> with the sky pixels filled, or an unchanged copy when too few pixels are sky or non-sky. One image: the percentile is over this image
    /// only. Upstream samples 100,000 of the non-sky depths at random above that count and takes the percentile of the sample; this takes it over all of them, so a larger image's
    /// fill differs from upstream's by the sampling noise.</summary>
    public static float[] Fill(ReadOnlySpan<float> depth, ReadOnlySpan<float> sky)
    {
        if (depth.Length != sky.Length) throw new ArgumentException("Depth and sky must have the same length.");
        float[] filled = depth.ToArray();
        float[] nonSky = new float[depth.Length];
        int count = 0;
        for (int i = 0; i < depth.Length; i++)
            if (sky[i] < NonSkyBelow) nonSky[count++] = depth[i];
        if (count <= MinPixels || depth.Length - count <= MinPixels) return filled;

        float far = Quantile99(nonSky.AsSpan(0, count));
        for (int i = 0; i < filled.Length; i++)
            if (sky[i] >= NonSkyBelow) filled[i] = far;
        return filled;
    }

    /// <summary>The 0.99 quantile with linear interpolation between the two nearest ranks (<c>torch.quantile</c>'s default). Sorts <paramref name="values"/> in place.</summary>
    internal static float Quantile99(Span<float> values)
    {
        values.Sort();
        double position = 0.99 * (values.Length - 1);
        int low = (int)Math.Floor(position), high = Math.Min(low + 1, values.Length - 1);
        return (float)(values[low] + (values[high] - values[low]) * (position - low));
    }
}
