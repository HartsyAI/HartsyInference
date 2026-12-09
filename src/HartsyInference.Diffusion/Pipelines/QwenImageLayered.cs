using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>How a Qwen-Image-Layered generation is laid out (diffusers <c>QwenImageLayeredPipeline</c>): the latent carries
/// <c>Layers + 1</c> frames (frame 0 is the composite the model also produces and the pipeline discards, frames 1…L are the layers,
/// bottom first), and the RGBA condition image's latent follows them as extra tokens. The condition image is passed to
/// <see cref="QwenImagePipeline.GenerateFromTokens"/> as its one edit reference.</summary>
/// <param name="Layers">Number of layers to decompose into; at least 1.</param>
public sealed record QwenImageLayeredOptions(int Layers)
{
    /// <summary>Latent frames: the composite frame plus the layers.</summary>
    public int Frames => Layers + 1;

    /// <summary>Filled by the <see cref="QwenImagePipeline.GenerateFromTokens"/> call these options were passed to: the decoded layers, bottom first, each
    /// <c>H × W × 4</c> RGBA bytes. Per call, so concurrent or repeated calls on one pipeline never share it; empty until the call returns.</summary>
    public List<byte[]> Result { get; } = [];
}

/// <summary>The geometry rules of Qwen-Image-Layered that sit outside the DiT: output size, the schedule's shift, the reference grids the
/// DiT is told about, and slicing the stacked latent back into frames. Stacking the frames along the latent's height makes the packed token
/// order frame-major, exactly diffusers' <c>_pack_latents</c> over <c>(layers + 1, h/2, w/2)</c>, so noise creation, packing and
/// unpacking reuse the single-frame code on a tall latent.</summary>
public static class QwenImageLayered
{
    /// <summary>The resolution buckets upstream accepts (<c>assert resolution in [640, 1024]</c>).</summary>
    public static readonly int[] ResolutionBuckets = [640, 1024];

    /// <summary>The bucket the model card recommends for this version.</summary>
    public const int DefaultResolution = 640;

    /// <summary>The layer count of the model card's example.</summary>
    public const int DefaultLayers = 4;

    /// <summary>Output size for a source of <paramref name="sourceWidth"/> × <paramref name="sourceHeight"/>: diffusers'
    /// <c>calculate_dimensions(resolution², w / h)</c>, each side rounded to a multiple of 32 (Python's <c>round</c>, half to even), then floored
    /// to the VAE-times-patch multiple of 16, which a multiple of 32 already is.</summary>
    public static (int Width, int Height) Dimensions(int resolution, int sourceWidth, int sourceHeight)
    {
        if (Array.IndexOf(ResolutionBuckets, resolution) < 0)
            throw new ArgumentOutOfRangeException(nameof(resolution), resolution, "Qwen-Image-Layered's resolution bucket must be 640 or 1024.");
        if (sourceWidth <= 0 || sourceHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(sourceWidth), "The source image must have a positive size.");
        double area = (double)resolution * resolution;
        double ratio = (double)sourceWidth / sourceHeight;
        double width = Math.Sqrt(area * ratio);
        double height = width / ratio;
        return (RoundTo32(width), RoundTo32(height));
    }

    private static int RoundTo32(double value) => (int)Math.Round(value / 32.0, MidpointRounding.ToEven) * 32;

    /// <summary>The dynamic shift of the schedule: <c>mu = sqrt(conditionTokens / 256)</c> (upstream: <c>(image_latents.shape[1] / base_seqlen) ** 0.5</c>
    /// with <c>base_seqlen = 256·256/16/16</c>), used as a static linear shift <c>mu·t / (1 + (mu − 1)·t)</c> over the sigmas
    /// <c>linspace(1, 0, steps + 1)[:-1]</c> (the scheduler's <c>time_shift_type: linear</c>, no terminal stretch).</summary>
    public static double ConditionMu(int conditionTokens)
    {
        if (conditionTokens <= 0) throw new ArgumentOutOfRangeException(nameof(conditionTokens), conditionTokens, "The condition image must have tokens.");
        return Math.Sqrt(conditionTokens / 256.0);
    }

    /// <summary>The reference grids the DiT is given: one main-sized grid per layer (frames 1…L), then the condition image's grid. The DiT's
    /// own main grid is frame 0.</summary>
    public static (int H, int W)[] ForwardRefGrids(int layers, int hPacked, int wPacked, IReadOnlyList<(int H, int W)> conditionGrids)
    {
        if (layers < 1) throw new ArgumentOutOfRangeException(nameof(layers), layers, "At least one layer is required.");
        if (conditionGrids.Count != 1)
            throw new ArgumentException($"Qwen-Image-Layered has exactly one condition image; got {conditionGrids.Count}.", nameof(conditionGrids));
        (int H, int W)[] grids = new (int, int)[layers + 1];
        for (int i = 0; i < layers; i++)
            grids[i] = (hPacked, wPacked);
        grids[layers] = conditionGrids[0];
        return grids;
    }

    /// <summary>Frame <paramref name="frame"/> of a stacked latent <c>[1, C, frames·latentH, latentW]</c> as its own <c>[1, C, latentH, latentW]</c> tensor.</summary>
    public static unsafe Tensor SliceFrame(Tensor stacked, int frame, int latentH)
    {
        if (stacked.Shape.Rank != 4 || stacked.Shape[0] != 1)
            throw new ArgumentException($"Expected a stacked latent [1, C, F·H, W]; got {stacked.Shape}.", nameof(stacked));
        int channels = (int)stacked.Shape[1];
        int stackedH = (int)stacked.Shape[2];
        int width = (int)stacked.Shape[3];
        if (latentH <= 0 || stackedH % latentH != 0 || frame < 0 || frame >= stackedH / latentH)
            throw new ArgumentOutOfRangeException(nameof(frame), frame, $"Latent of height {stackedH} holds {(latentH > 0 ? stackedH / latentH : 0)} frames of {latentH}.");
        Tensor slice = new Tensor(new TensorShape(1, channels, latentH, width), DType.F32);
        float* source = (float*)stacked.DataPointer;
        float* target = (float*)slice.DataPointer;
        long frameValues = (long)latentH * width;
        for (int c = 0; c < channels; c++)
        {
            float* from = source + ((long)c * stackedH + (long)frame * latentH) * width;
            Buffer.MemoryCopy(from, target + c * frameValues, frameValues * sizeof(float), frameValues * sizeof(float));
        }
        return slice;
    }
}
