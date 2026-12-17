using HartsyInference.Core.Imaging;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Video;

/// <summary>Shared frame extraction for the video pipelines: one frame of a decoded RGB clip tensor
/// <c>[1, C, F, H, W]</c> in [-1, 1] → interleaved RGB24 bytes. Hoisted from the per-pipeline copies
/// (Lance/LTX/Wan/Matrix-Game all decode to the same layout).</summary>
public static unsafe class VideoRgbFrames
{
    /// <summary>Every frame of the clip. Identical output to calling <see cref="ExtractFrame"/> per frame — the
    /// frames are independent, and at LTX-2.5's 145×1280×736 the scalar loop is ~410 M iterations of pure host
    /// work sitting in the generation's wall clock.</summary>
    /// <remarks><paramref name="rgb"/> is materialized to host BEFORE the workers start: the first
    /// <c>DataPointer</c> read fires the lazy device sync, which several threads must not race.</remarks>
    public static byte[][] ExtractAllFrames(Tensor rgb)
    {
        _ = rgb.DataPointer;
        byte[][] frames = new byte[(int)rgb.Shape[2]][];
        long work = (long)frames.Length * rgb.Shape[3] * rgb.Shape[4] * 3 * 4;
        CpuParallel.For(frames.Length, work, i => frames[i] = ExtractFrame(rgb, i));
        return frames;
    }

    /// <summary>Every frame of a clip in a model's normalized OKLab, <c>[1, 3, F, H, W]</c>, as interleaved RGB24: denormalized, converted to encoded
    /// sRGB, clipped to 0..1, times 255 and rounded half to even. The clip is read to the host before the workers start, as in <see cref="ExtractAllFrames"/>.</summary>
    public static byte[][] FromOkLab(Tensor clip, in OkLabNormalization normalization)
    {
        ArgumentNullException.ThrowIfNull(clip);
        if (clip.DType != DType.F32 || clip.Shape.Rank != 5 || clip.Shape[0] != 1 || clip.Shape[1] != 3)
            throw new ArgumentException($"An OKLab clip is F32 [1, 3, F, H, W]; got {clip.DType} {clip.Shape}.", nameof(clip));
        _ = clip.DataPointer;
        int pixels = checked((int)(clip.Shape[3] * clip.Shape[4]));
        byte[][] frames = new byte[(int)clip.Shape[2]][];
        OkLabNormalization colours = normalization;
        // Three cube powers and three transfer functions a pixel: about 50 simple operations.
        CpuParallel.For(frames.Length, 50L * frames.Length * pixels, f => frames[f] = OkLabFrame(clip, f, pixels, colours));
        return frames;
    }

    private static byte[] OkLabFrame(Tensor clip, int frame, int pixels, in OkLabNormalization normalization)
    {
        ReadOnlySpan<float> source = clip.AsReadOnlySpan<float>();
        long frameCount = clip.Shape[2];
        float[] planes = new float[3 * pixels];
        for (int c = 0; c < 3; c++) source.Slice(checked((int)((c * frameCount + frame) * pixels)), pixels).CopyTo(planes.AsSpan(c * pixels, pixels));
        normalization.Denormalize(planes, pixels);
        OkLab.ToSrgbPlanar(planes, planes, pixels);
        byte[] rgb = new byte[3 * pixels];
        for (int i = 0; i < pixels; i++)
            for (int c = 0; c < 3; c++) rgb[3 * i + c] = (byte)MathF.Round(planes[c * pixels + i] * 255f);
        return rgb;
    }

    /// <summary>Extracts frame <paramref name="frameIndex"/> as interleaved RGB bytes (channels beyond the tensor's C fill 0).</summary>
    public static byte[] ExtractFrame(Tensor rgb, int frameIndex)
    {
        int c = (int)rgb.Shape[1], f = (int)rgb.Shape[2], h = (int)rgb.Shape[3], w = (int)rgb.Shape[4];
        long frame = (long)h * w;
        byte[] outB = new byte[h * w * 3];
        float* p = (float*)rgb.DataPointer;
        for (long pix = 0; pix < frame; pix++)
            for (int ci = 0; ci < 3; ci++)
            {
                float v = ci < c ? p[((long)ci * f + frameIndex) * frame + pix] : 0f;
                int b = (int)MathF.Round((v + 1.0f) * 127.5f);
                outB[pix * 3 + ci] = (byte)Math.Clamp(b, 0, 255);
            }
        return outB;
    }
}
