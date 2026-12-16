using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Vit;

/// <summary>Resizes a learned square grid of position embeddings to another square grid, the way SAM and DeepEncoder do for an input larger
/// than the one they trained on: <c>F.interpolate(mode="bicubic", antialias=True, align_corners=False)</c> on each channel plane, which
/// uses the cubic kernel with <c>a = −0.5</c>.</summary>
public static class VitPositionEmbedding
{
    /// <summary>Cubic kernel coefficient PyTorch uses when <c>antialias=True</c>.</summary>
    public const float AntialiasCubicA = -0.5f;

    /// <summary>Resizes <paramref name="grid"/>, <c>[source·source, channels]</c> row-major, to <c>[target·target, channels]</c>. The input is
    /// returned unchanged (borrowed) when the two sizes match.</summary>
    /// <param name="grid">F32 token-major embeddings, one row per grid cell.</param>
    /// <param name="source">Edge of the stored grid.</param>
    /// <param name="target">Edge of the wanted grid.</param>
    /// <param name="channels">Embedding width.</param>
    /// <param name="owned">True when the result is a new tensor the caller must dispose.</param>
    public static Tensor Resize(Tensor grid, int source, int target, int channels, out bool owned)
    {
        ArgumentNullException.ThrowIfNull(grid);
        if (grid.DType != DType.F32 || grid.ElementCount != (long)source * source * channels)
            throw new ArgumentException($"Position grid must be F32 with {source}x{source}x{channels} values; got {grid.DType} {grid.Shape}.", nameof(grid));
        if (source == target)
        {
            owned = false;
            return grid;
        }

        ReadOnlySpan<float> src = grid.AsSpan<float>();
        Tensor result = new(new TensorShape((long)target * target, channels), DType.F32);
        Span<float> dst = result.AsSpan<float>();
        float[] inPlane = new float[source * source];
        float[] outPlane = new float[target * target];
        for (int c = 0; c < channels; c++)
        {
            for (int i = 0; i < inPlane.Length; i++) inPlane[i] = src[i * channels + c];
            Resample.BicubicPlane(inPlane, source, source, outPlane, target, target, AntialiasCubicA, antialias: true);
            for (int i = 0; i < outPlane.Length; i++) dst[i * channels + c] = outPlane[i];
        }

        owned = true;
        return result;
    }
}
