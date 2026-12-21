using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>Preprocesses RGB images for the Qwen3-VL vision tower, mirroring the HF <c>Qwen2VLImageProcessor</c> /
/// <c>Qwen3VLProcessor</c> path: smart-resize the image so both sides are multiples of <c>patch · merge</c> and the
/// pixel count sits in <c>[minPixels, maxPixels]</c>, normalize with the CLIP mean/std, duplicate the still image
/// across the temporal patch, and flatten patches into <b>merge-block order</b> (consecutive groups of
/// <c>spatial_merge²</c> patches form a 2×2 spatial block — the layout the merger and the vision RoPE/pos-embed assume).
/// <para>Output: <c>pixelValues [numPatches, inChannels·temporal·patch²]</c> (= <c>[N, 1536]</c>) and the grid
/// <c>(t, h, w)</c> in <i>patch</i> units (t = 1 for a still image).</para></summary>
public sealed unsafe class Qwen3VlImageProcessor
{
    // OpenAI CLIP normalization (Qwen-VL default image_mean / image_std).
    private static readonly float[] ClipMean = [0.48145466f, 0.4578275f, 0.40821073f];
    private static readonly float[] ClipStd = [0.26862954f, 0.26130258f, 0.27577711f];

    private readonly Qwen3VlVisionConfig _config;
    private readonly int _minPixels;
    private readonly int _maxPixels;
    private readonly int _maxSideLength;
    private readonly float[] _mean;
    private readonly float[] _std;
    private readonly VisionResample _resample;

    /// <summary>Creates an image processor. <paramref name="minPixels"/>/<paramref name="maxPixels"/> bound the resized
    /// pixel count (defaults pick a ~256–1024 token budget at patch 16 / merge 2); <paramref name="maxSideLength"/>
    /// optionally caps the longer side (0 = uncapped). Boogu-Image's reference pipeline feeds the VLM at most
    /// 384·384 pixels with side ≤ 768 (its training-data budget) — callers replicating it pass those here.</summary>
    /// <param name="imageMean">Per-channel normalization mean; null keeps CLIP's. MiniMax-H3 / upstream Qwen3-VL use <c>[0.5, 0.5, 0.5]</c>.</param>
    /// <param name="imageStd">Per-channel normalization std; null keeps CLIP's.</param>
    /// <param name="resample">The resize filter; <see cref="VisionResample.Bilinear"/> is what every caller has always got, Dexter-1's own
    /// processor uses <see cref="VisionResample.BilinearAntialias"/>, and a checkpoint whose <c>preprocessor_config.json</c> says <c>resample: 3</c>
    /// wants <see cref="VisionResample.BicubicPil8"/>.</param>
    public Qwen3VlImageProcessor(Qwen3VlVisionConfig config, int minPixels = 0, int maxPixels = 0, int maxSideLength = 0,
        IReadOnlyList<float>? imageMean = null, IReadOnlyList<float>? imageStd = null,
        VisionResample resample = VisionResample.Bilinear)
    {
        _config = config;
        _resample = resample;
        int factor = config.PatchSize * config.SpatialMergeSize;
        _minPixels = minPixels > 0 ? minPixels : factor * factor * 4;
        _maxPixels = maxPixels > 0 ? maxPixels : factor * factor * 1024;
        _maxSideLength = maxSideLength;
        _mean = ToChannelTriple(imageMean, ClipMean, nameof(imageMean));
        _std = ToChannelTriple(imageStd, ClipStd, nameof(imageStd));
    }

    private static float[] ToChannelTriple(IReadOnlyList<float>? values, float[] fallback, string name)
    {
        if (values is null) return fallback;
        if (values.Count != 3) throw new ArgumentException($"Expected 3 channel values, got {values.Count}.", name);
        return [values[0], values[1], values[2]];
    }

    /// <summary>Smart-resizes (h, w) to multiples of <c>patch·merge</c> within the pixel budget (and the optional
    /// side-length cap), preserving aspect.</summary>
    public (int height, int width) SmartResize(int height, int width) =>
        SmartResize(height, width, _config.PatchSize * _config.SpatialMergeSize, _minPixels, _maxPixels, _maxSideLength);

    /// <summary>Qwen2-VL's <c>smart_resize</c> with explicit sides factor and pixel bounds: sides snapped to
    /// <paramref name="factor"/>, the area kept within [<paramref name="minPixels"/>, <paramref name="maxPixels"/>], aspect
    /// preserved, and the longer side capped at <paramref name="maxSideLength"/> when it is positive.</summary>
    public static (int height, int width) SmartResize(int height, int width, int factor, long minPixels, long maxPixels,
        int maxSideLength = 0) =>
        Core.Imaging.SmartResize.Compute(height, width, factor, minPixels, maxPixels, maxSideLength);

    private VisionPatchSpec Spec => new(_config.PatchSize, _config.SpatialMergeSize, _config.TemporalPatchSize, _config.InChannels);

    /// <summary>Preprocesses one RGB image tensor <c>[3, H, W]</c> (values in <c>[0, 1]</c>).</summary>
    /// <returns><c>pixelValues [numPatches, patchEmbedInDim]</c> and grid <c>(t, h, w)</c> in patch units.</returns>
    public (Tensor pixelValues, int gridT, int gridH, int gridW) Preprocess(Tensor rgb)
    {
        if (rgb.Shape.Rank != 3 || rgb.Shape[0] != 3)
            throw new ArgumentException($"Expected RGB [3, H, W], got {rgb.Shape}.", nameof(rgb));
        int srcH = (int)rgb.Shape[1];
        int srcW = (int)rgb.Shape[2];
        (int dstH, int dstW) = SmartResize(srcH, srcW);

        // Bilinear resize + normalize into a [3, dstH, dstW] buffer; a still image repeats across the temporal patch.
        float[] img = ResizeAndNormalize(rgb, srcH, srcW, dstH, dstW, _mean, _std, _resample);
        float[][] temporal = new float[_config.TemporalPatchSize][];
        Array.Fill(temporal, img);
        Tensor pixelValues = VisionPatchPreprocessor.Patchify(temporal, dstH, dstW, Spec);
        return (pixelValues, 1, dstH / _config.PatchSize, dstW / _config.PatchSize);
    }

    /// <summary>Preprocesses one temporal patch of RGB frames (<c>[3, H, W]</c> each, values in <c>[0, 1]</c>) as a
    /// single vision block. The frames fill the temporal patch instead of a still image repeating itself, so the grid
    /// is still <c>t = 1</c> and the block costs exactly what a still image of the same resolution costs.</summary>
    /// <param name="frames">Exactly <see cref="Qwen3VlVisionConfig.TemporalPatchSize"/> same-sized F32 frames.</param>
    /// <returns><c>pixelValues [numPatches, patchEmbedInDim]</c> and grid <c>(t, h, w)</c> in patch units.</returns>
    public (Tensor pixelValues, int gridT, int gridH, int gridW) Preprocess(IReadOnlyList<Tensor> frames)
    {
        ArgumentNullException.ThrowIfNull(frames);
        int temporal = _config.TemporalPatchSize;
        if (frames.Count != temporal)
            throw new ArgumentException($"A vision block takes exactly {temporal} frames, got {frames.Count}.", nameof(frames));
        if (frames[0].Shape.Rank != 3 || frames[0].Shape[0] != 3)
            throw new ArgumentException($"Expected RGB [3, H, W], got {frames[0].Shape}.", nameof(frames));
        (int dstH, int dstW) = SmartResize((int)frames[0].Shape[1], (int)frames[0].Shape[2]);
        return Preprocess(frames, dstH, dstW);
    }

    /// <summary>As <see cref="Preprocess(IReadOnlyList{Tensor})"/>, resized to a size the caller chose (a video's frames share one size,
    /// picked for the whole clip by <see cref="VideoSmartResize"/>).</summary>
    /// <param name="height">The output height, a multiple of <c>patch · merge</c>.</param>
    /// <param name="width">The output width, a multiple of <c>patch · merge</c>.</param>
    public (Tensor pixelValues, int gridT, int gridH, int gridW) Preprocess(IReadOnlyList<Tensor> frames, int height, int width)
    {
        ArgumentNullException.ThrowIfNull(frames);
        int block = _config.PatchSize * _config.SpatialMergeSize;
        if (height <= 0 || width <= 0 || height % block != 0 || width % block != 0)
            throw new ArgumentException($"{height}x{width} is not a whole number of {block}-pixel merged patches.", nameof(height));
        int temporal = _config.TemporalPatchSize;
        if (frames.Count != temporal)
            throw new ArgumentException($"A vision block takes exactly {temporal} frames, got {frames.Count}.", nameof(frames));

        Tensor first = frames[0];
        if (first.Shape.Rank != 3 || first.Shape[0] != 3)
            throw new ArgumentException($"Expected RGB [3, H, W], got {first.Shape}.", nameof(frames));
        for (int i = 0; i < frames.Count; i++)
        {
            // One SmartResize covers the whole block, so a mismatched frame would read out of bounds instead of failing.
            if (frames[i].Shape != first.Shape)
                throw new ArgumentException($"Frame {i} is {frames[i].Shape}, expected {first.Shape}.", nameof(frames));
            if (frames[i].DType != DType.F32)
                throw new ArgumentException($"Frame {i} is {frames[i].DType}, expected F32.", nameof(frames));
        }

        int srcH = (int)first.Shape[1];
        int srcW = (int)first.Shape[2];
        float[][] imgs = new float[temporal][];
        for (int i = 0; i < temporal; i++)
            imgs[i] = ResizeAndNormalize(frames[i], srcH, srcW, height, width, _mean, _std, _resample);
        Tensor pixelValues = VisionPatchPreprocessor.Patchify(imgs, height, width, Spec);
        return (pixelValues, 1, height / _config.PatchSize, width / _config.PatchSize);
    }

    /// <summary>transformers' Qwen3-VL video <c>smart_resize</c>: one size for every frame of a clip, sides snapped to
    /// <paramref name="factor"/>, with the pixel budget counted over all <paramref name="numFrames"/> frames (rounded to whole temporal
    /// patches) rather than per frame.</summary>
    public static (int Height, int Width) VideoSmartResize(int numFrames, int height, int width, int temporalFactor, int factor,
        long minPixels, long maxPixels)
    {
        if (numFrames < temporalFactor)
            throw new ArgumentException($"{numFrames} frames is fewer than one {temporalFactor}-frame temporal patch.", nameof(numFrames));
        if (height < factor || width < factor)
            throw new ArgumentException($"{height}x{width} is smaller than one {factor}-pixel merged patch.", nameof(height));
        if (Math.Max(height, width) / (double)Math.Min(height, width) > 200)
            throw new ArgumentException($"{height}x{width} has an aspect ratio above 200.", nameof(height));
        int hBar = (int)Math.Round(height / (double)factor, MidpointRounding.ToEven) * factor;
        int wBar = (int)Math.Round(width / (double)factor, MidpointRounding.ToEven) * factor;
        long tBar = (long)Math.Round(numFrames / (double)temporalFactor, MidpointRounding.ToEven) * temporalFactor;
        if (tBar * hBar * wBar > maxPixels)
        {
            double beta = Math.Sqrt((double)numFrames * height * width / maxPixels);
            hBar = Math.Max(factor, (int)Math.Floor(height / beta / factor) * factor);
            wBar = Math.Max(factor, (int)Math.Floor(width / beta / factor) * factor);
        }
        else if (tBar * hBar * wBar < minPixels)
        {
            double beta = Math.Sqrt(minPixels / ((double)numFrames * height * width));
            hBar = (int)Math.Ceiling(height * beta / factor) * factor;
            wBar = (int)Math.Ceiling(width * beta / factor) * factor;
        }
        return (hBar, wBar);
    }

    private static float[] BicubicPilNormalized(float* src, int srcH, int srcW, int dstH, int dstW, float[] meanPerChannel, float[] stdPerChannel)
    {
        long plane = (long)srcH * srcW;
        byte[] bytes = new byte[plane * 3];
        for (long i = 0; i < plane; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                bytes[(i * 3) + c] = (byte)Math.Clamp((int)MathF.Round(src[(c * plane) + i] * 255f, MidpointRounding.ToEven), 0, 255);
            }
        }
        byte[] resized = new byte[(long)dstH * dstW * 3];
        Resample.BicubicPil8(bytes, srcW, srcH, 3, resized, dstW, dstH);
        float[] outImg = new float[3 * dstH * dstW];
        int dstPlane = dstH * dstW;
        for (int i = 0; i < dstPlane; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                outImg[(c * dstPlane) + i] = ((resized[(i * 3) + c] / 255f) - meanPerChannel[c]) / stdPerChannel[c];
            }
        }
        return outImg;
    }

    private static float[] ResizeAndNormalize(Tensor rgb, int srcH, int srcW, int dstH, int dstW,
        float[] meanPerChannel, float[] stdPerChannel, VisionResample resample)
    {
        float* src = (float*)rgb.DataPointer;
        float[] outImg = new float[3 * dstH * dstW];
        if (resample == VisionResample.BicubicPil8)
        {
            return BicubicPilNormalized(src, srcH, srcW, dstH, dstW, meanPerChannel, stdPerChannel);
        }
        if (resample == VisionResample.BilinearAntialias)
        {
            for (int c = 0; c < 3; c++)
            {
                Span<float> plane = outImg.AsSpan(c * dstH * dstW, dstH * dstW);
                Resample.BilinearPlaneAntialias(new ReadOnlySpan<float>(src + ((long)c * srcH * srcW), srcH * srcW), srcW, srcH, plane, dstW, dstH);
                for (int i = 0; i < plane.Length; i++)
                {
                    plane[i] = (plane[i] - meanPerChannel[c]) / stdPerChannel[c];
                }
            }
            return outImg;
        }
        // Align-corners=false bilinear: torch F.interpolate(mode="bilinear"); no antialiasing, so a large picture made smaller skips pixels.
        double scaleH = (double)srcH / dstH;
        double scaleW = (double)srcW / dstW;
        for (int c = 0; c < 3; c++)
        {
            float mean = meanPerChannel[c], std = stdPerChannel[c];
            long srcPlane = (long)c * srcH * srcW;
            long dstPlane = (long)c * dstH * dstW;
            for (int y = 0; y < dstH; y++)
            {
                double sy = (y + 0.5) * scaleH - 0.5;
                int y0 = (int)Math.Floor(sy);
                double fy = sy - y0;
                int y0c = Math.Clamp(y0, 0, srcH - 1);
                int y1c = Math.Clamp(y0 + 1, 0, srcH - 1);
                for (int x = 0; x < dstW; x++)
                {
                    double sx = (x + 0.5) * scaleW - 0.5;
                    int x0 = (int)Math.Floor(sx);
                    double fx = sx - x0;
                    int x0c = Math.Clamp(x0, 0, srcW - 1);
                    int x1c = Math.Clamp(x0 + 1, 0, srcW - 1);

                    float v00 = src[srcPlane + (long)y0c * srcW + x0c];
                    float v01 = src[srcPlane + (long)y0c * srcW + x1c];
                    float v10 = src[srcPlane + (long)y1c * srcW + x0c];
                    float v11 = src[srcPlane + (long)y1c * srcW + x1c];
                    double top = v00 + (v01 - v00) * fx;
                    double bot = v10 + (v11 - v10) * fx;
                    float val = (float)(top + (bot - top) * fy);
                    outImg[dstPlane + (long)y * dstW + x] = (val - mean) / std;
                }
            }
        }
        return outImg;
    }
}
