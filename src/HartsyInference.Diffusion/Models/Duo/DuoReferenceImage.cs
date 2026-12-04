using HartsyInference.Core.Backends;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;

namespace HartsyInference.Diffusion.Models.Duo;

/// <summary>The assistant portrait as the Duo realization takes it, following upstream (inclusionAI/Duo @068e357): the image is fitted to the
/// output size (<c>media_features.read_image</c>: <c>ImageOps.fit</c> with LANCZOS, centred), encoded by the H3 video VAE encoder as one frame
/// (<c>StreamingVideoCodec.encode_reference</c>: pixels / 255, ImageNet normalisation, the tiled encoder, posterior mean, per-channel latent
/// normalisation), rounded to bfloat16 (the codec's feature dtype, which the realization then reads as float32), and packed into the
/// <c>(t, h/2, w/2)</c> rows of <c>(channel, 2, 2)</c> values that <c>sequence.video_rows</c> builds. Decoding the file and its EXIF orientation is
/// the caller's part.</summary>
public static class DuoReferenceImage
{
    /// <summary>PIL's <c>ImageOps.fit(image, (width, height), LANCZOS)</c> for RGB24: the centred crop of the source's aspect ratio to the output's,
    /// as a fractional box, resampled straight to the output size.</summary>
    public static byte[] Fit(ReadOnlySpan<byte> rgb24, int sourceWidth, int sourceHeight, int width, int height)
    {
        if (sourceWidth <= 0 || sourceHeight <= 0 || width <= 0 || height <= 0)
        {
            throw new ArgumentException($"Sizes must be positive; got {sourceWidth}x{sourceHeight} to {width}x{height}.");
        }
        byte[] fitted = new byte[(long)width * height * 3];
        Resample.LanczosPil8(rgb24, sourceWidth, sourceHeight, 3, fitted, width, height, FitBox(sourceWidth, sourceHeight, width, height));
        return fitted;
    }

    /// <summary>The crop box <c>ImageOps.fit</c> computes (no bleed, centring 0.5), in double precision and then narrowed to single precision as
    /// Pillow's C resize reads it.</summary>
    internal static (float Left, float Top, float Right, float Bottom) FitBox(int sourceWidth, int sourceHeight, int width, int height)
    {
        double liveRatio = (double)sourceWidth / sourceHeight, outputRatio = (double)width / height;
        double cropWidth, cropHeight;
        if (liveRatio == outputRatio)
        {
            (cropWidth, cropHeight) = (sourceWidth, sourceHeight);
        }
        else if (liveRatio >= outputRatio)
        {
            (cropWidth, cropHeight) = (outputRatio * sourceHeight, sourceHeight);
        }
        else
        {
            (cropWidth, cropHeight) = (sourceWidth, sourceWidth / outputRatio);
        }
        double left = (sourceWidth - cropWidth) * 0.5, top = (sourceHeight - cropHeight) * 0.5;
        return ((float)left, (float)top, (float)(left + cropWidth), (float)(top + cropHeight));
    }

    /// <summary>The normalised posterior-mean latent <c>[1, 24, 1, height/16, width/16]</c> of a fitted RGB24 portrait, in float32 and not yet
    /// rounded. The encode runs with exact F32 GEMMs (<see cref="ExactGemmScope"/>, no TF32), as upstream encodes in float32: the reference
    /// conditions every block of the clip. The caller owns the result.</summary>
    public static Tensor EncodeLatent(IBackend backend, MiniMaxH3VideoVaeEncoder encoder, ReadOnlySpan<byte> fitted, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(encoder);
        int ratio = encoder.Config.VaeRatio;
        if (width % ratio != 0 || height % ratio != 0)
        {
            throw new ArgumentException($"The reference must be a multiple of {ratio} pixels on each side; got {width}x{height}.");
        }
        Tensor latent;
        using (new ExactGemmScope(backend))
        {
            latent = encoder.EncodeUnitRgbFrame(backend, fitted, width, height);
        }
        if (latent.Shape[2] != 1 || latent.Shape[3] != height / ratio || latent.Shape[4] != width / ratio)
        {
            latent.Dispose();
            throw new InvalidOperationException($"The encoder returned {latent.Shape} for a {width}x{height} reference.");
        }
        return latent;
    }

    /// <summary>The reference rows the realization reads (see <see cref="DuoRun.ReferenceVideo"/>): the latent of <see cref="EncodeLatent"/> rounded
    /// to bfloat16 and packed with the transformer's patch.</summary>
    public static float[] EncodeRows(IBackend backend, MiniMaxH3VideoVaeEncoder encoder, ReadOnlySpan<byte> fitted, int width, int height,
        MiniMaxH3Config config)
    {
        using Tensor latent = EncodeLatent(backend, encoder, fitted, width, height);
        RoundToBf16(latent.AsSpan<float>());
        using Tensor rows = MiniMaxH3Latents.PackVideo(latent, config);
        return rows.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Rounds each value to the nearest bfloat16 (ties to even) in place, as <c>tensor.to(torch.bfloat16)</c> does.</summary>
    internal static void RoundToBf16(Span<float> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(values[i]));
        }
    }
}
