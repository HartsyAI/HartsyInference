using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.DepthPro2;

/// <summary>
/// Depth Pro 2 metric depth (upstream <c>DepthPro2.infer</c>) for one image or several views of one scene taken with one camera: the images are
/// normalised at their native size (<see cref="DepthPro2Preprocessor"/>) and run through <see cref="DepthPro2Network"/> as one clip, so the views
/// attend to each other in the cross-frame blocks (an unordered set: the result does not depend on their order), and the depth in metres is
/// <c>f_px / (W · inverseDepth)</c>. The focal length is the caller's when given, else the lower median of
/// <see cref="DepthPro2FocalEstimator"/>'s angles over the images, so every view shares one focal length as upstream's clips do. Video runs
/// through <see cref="DepthPro2VideoStream"/>.
/// </summary>
public sealed class DepthPro2Model : IDisposable
{
    /// <summary>The most patch tokens (16 × 16 pixels each, after padding to 32) one image may have: 2048 × 2048. The network runs at the image's own size
    /// with global attention over every token, so a larger image is refused rather than left to exhaust memory deep inside attention.</summary>
    /// <summary>The label prefix of the stage timer's rows (<c>diagnostics.stageProfile</c>).</summary>
    public const string StagePrefix = "depthpro2";

    public const int MaxPatchTokens = 16384;

    /// <summary>The most frames or views run as one joint set: upstream's training clip length. Cross-frame attention cost grows with the
    /// square of the joint token count, so longer sets are refused rather than run.</summary>
    public const int MaxJointFrames = 16;

    private readonly DepthPro2Network _network;

    public DepthPro2Model(DepthPro2Network network)
    {
        ArgumentNullException.ThrowIfNull(network);
        _network = network;
    }

    public DepthPro2Network Network => _network;

    /// <summary>Disposes the network, which the model owns from construction.</summary>
    public void Dispose() => _network.Dispose();

    /// <summary>The maps of <paramref name="images"/> (RGB24, all <paramref name="width"/> × <paramref name="height"/>), in order.</summary>
    /// <param name="focalLengthPx">The focal length in pixels, or null to estimate it with <paramref name="focalEstimator"/>.</param>
    /// <param name="focalEstimator">Required when <paramref name="focalLengthPx"/> is null; unused otherwise.</param>
    /// <param name="keepInverseDepth">False converts each inverse-depth buffer to metres in place and leaves <see cref="DepthPro2Map.InverseDepth"/> null,
    /// saving one H×W buffer per image.</param>
    /// <exception cref="ArgumentException">The image is over <see cref="MaxPatchTokens"/>.</exception>
    public DepthPro2Prediction Predict(IBackend backend, IReadOnlyList<byte[]> images, int width, int height, double? focalLengthPx,
        DepthPro2FocalEstimator? focalEstimator, CancellationToken cancel = default, bool keepInverseDepth = true)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(images);
        if (images.Count == 0) throw new ArgumentException("Name at least one image.", nameof(images));
        if (images.Count > MaxJointFrames)
            throw new ArgumentException($"At most {MaxJointFrames} views run together; got {images.Count}.", nameof(images));
        CheckSize(width, height);
        CheckFocal(focalLengthPx, focalEstimator);

        // Every weight stays on the device between calls. Only a tensor of 1 MiB or more is promoted by itself (and only on its second upload), so the ~470 smaller ones
        // (biases, norm and layer-scale vectors) were uploaded again on every image; an explicit preload is a no-op for what is already resident.
        backend.PreloadWeights(_network.EnumerateWeights());
        if (focalLengthPx is null) backend.PreloadWeights(focalEstimator!.EnumerateWeights());

        cancel.ThrowIfCancellationRequested();
        float[][] inverse;
        // Stage scopes (diagnostics.stageProfile) read the device time of each stage; with the knob off they do nothing.
        Tensor frames;
        using (StageProfiler.Begin(backend, StagePrefix, "normalize")) frames = DepthPro2Preprocessor.NormalizeFrames(images, width, height);
        double focal;
        using (frames)
        {
            using (Tensor maps = _network.PredictInverseDepthFrames(backend, frames))
            using (StageProfiler.Begin(backend, StagePrefix, "readback"))
                inverse = SplitFrames(maps, images.Count);

            // The estimator reads the frames already normalised for the network; normalising them again from the bytes gave the same values.
            using (StageProfiler.Begin(backend, StagePrefix, "focal"))
                focal = focalLengthPx ?? EstimateFocal(backend, frames, images.Count, focalEstimator!, cancel);
        }

        DepthPro2Map[] result = new DepthPro2Map[images.Count];
        using (StageProfiler.Begin(backend, StagePrefix, "metres"))
            for (int i = 0; i < images.Count; i++) result[i] = ToMap(inverse[i], width, focal, keepInverseDepth);
        return new DepthPro2Prediction(result, focal, focalLengthPx is null, width, height);
    }

    /// <summary>Throws when a <paramref name="width"/> × <paramref name="height"/> image is over <see cref="MaxPatchTokens"/> once padded to 32.</summary>
    public static void CheckSize(int width, int height)
    {
        long tokens = PatchTokens(width, height);
        if (tokens > MaxPatchTokens)
        {
            throw new ArgumentException(
                $"A {width}x{height} image is {tokens} patch tokens; Depth Pro 2 runs at the image's own size with global attention and this build takes at "
                + $"most {MaxPatchTokens} (2048x2048 or an equal area). Downscale the image first.");
        }
    }

    // One frame's patch tokens (16 x 16 pixels each) once padded to the network's input multiple.
    internal static long PatchTokens(int width, int height)
    {
        long padH = (height + DepthPro2Preset.InputMultiple - 1L) / DepthPro2Preset.InputMultiple * DepthPro2Preset.InputMultiple;
        long padW = (width + DepthPro2Preset.InputMultiple - 1L) / DepthPro2Preset.InputMultiple * DepthPro2Preset.InputMultiple;
        return padH / 16 * (padW / 16);
    }

    /// <summary>
    /// The focal length a video gets when none is given (upstream <c>infer_video</c>): the lower median of the estimator's angles over the first
    /// <paramref name="window"/> frames (all of them when fewer), kept for every frame.
    /// </summary>
    public static double EstimateFocal(IBackend backend, IReadOnlyList<byte[]> frames, int window, int width, int height,
        DepthPro2FocalEstimator focalEstimator, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentNullException.ThrowIfNull(focalEstimator);
        int count = Math.Min(window, frames.Count);
        if (count < 1) throw new ArgumentException("Name at least one frame.", nameof(frames));
        DepthPro2FieldOfView[] angles = new DepthPro2FieldOfView[count];
        for (int i = 0; i < count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            using Tensor pixels = DepthPro2Preprocessor.Normalize(frames[i], width, height);
            angles[i] = focalEstimator.Estimate(backend, pixels);
        }

        return DepthPro2FocalEstimator.FocalLengthPx(angles, height, width);
    }

    /// <summary><see cref="EstimateFocal(IBackend, IReadOnlyList{byte[]}, int, int, int, DepthPro2FocalEstimator, CancellationToken)"/> over frames already normalised into
    /// <paramref name="frames"/> <c>[T, 3, H, W]</c> (<see cref="DepthPro2Preprocessor.NormalizeFrames"/>), so the pixels are not normalised twice.</summary>
    public static double EstimateFocal(IBackend backend, Tensor frames, int window, DepthPro2FocalEstimator focalEstimator, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentNullException.ThrowIfNull(focalEstimator);
        if (frames.DType != DType.F32 || frames.Shape.Rank != 4 || frames.Shape[1] != 3)
            throw new ArgumentException($"frames must be F32 [T, 3, H, W]; got {frames.DType} {frames.Shape}.", nameof(frames));
        int count = (int)Math.Min(window, frames.Shape[0]);
        if (count < 1) throw new ArgumentException("Name at least one frame.", nameof(frames));
        int height = (int)frames.Shape[2], width = (int)frames.Shape[3], size = 3 * height * width;
        DepthPro2FieldOfView[] angles = new DepthPro2FieldOfView[count];
        for (int i = 0; i < count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            using Tensor pixels = new(new TensorShape(1, 3, height, width), DType.F32);
            frames.AsReadOnlySpan<float>().Slice(i * size, size).CopyTo(pixels.AsSpan<float>());
            angles[i] = focalEstimator.Estimate(backend, pixels);
        }

        return DepthPro2FocalEstimator.FocalLengthPx(angles, height, width);
    }

    /// <summary>The metric map of one frame's inverse depth (taken over) at <paramref name="focalLengthPx"/>; without
    /// <paramref name="keepInverseDepth"/> the buffer is converted to metres in place.</summary>
    public static DepthPro2Map ToMap(float[] inverseDepth, int width, double focalLengthPx, bool keepInverseDepth = true)
    {
        ArgumentNullException.ThrowIfNull(inverseDepth);
        float[] depth = keepInverseDepth ? new float[inverseDepth.Length] : inverseDepth, valid = new float[inverseDepth.Length];
        DepthPro2Preprocessor.ToMetric(inverseDepth, width, focalLengthPx, depth, valid);
        return new DepthPro2Map(keepInverseDepth ? inverseDepth : null, depth, valid);
    }

    /// <summary>Each frame of <c>[T, 1, H, W]</c> as its own array.</summary>
    internal static float[][] SplitFrames(Tensor maps, int count)
    {
        int plane = (int)(maps.ElementCount / count);
        ReadOnlySpan<float> all = maps.AsReadOnlySpan<float>();
        float[][] frames = new float[count][];
        for (int i = 0; i < count; i++) frames[i] = all.Slice(i * plane, plane).ToArray();
        return frames;
    }

    private static void CheckFocal(double? focalLengthPx, DepthPro2FocalEstimator? focalEstimator)
    {
        if (focalLengthPx is { } given && (!double.IsFinite(given) || given <= 0))
            throw new ArgumentOutOfRangeException(nameof(focalLengthPx), $"The focal length must be a positive number of pixels; got {given}.");
        if (focalLengthPx is null && focalEstimator is null)
            throw new ArgumentException("Give a focal length or a focal estimator.", nameof(focalEstimator));
    }
}
