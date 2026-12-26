using HartsyInference.Core.Backends;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Multimodal;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The merged feature rows of one image: <paramref name="Rows"/> is <c>[Tokens, Hidden]</c> host F32 in the text hidden width,
/// and <paramref name="Grid"/> is the merged grid the image's M-RoPE positions come from.</summary>
public sealed record Qwen4ImageFeatures(float[] Rows, int Tokens, int Hidden, MRopeImageGrid Grid);

/// <summary>Runs a Qwen4 vision tower (any <see cref="IVlmImageEncoder"/>: <see cref="Qwen3VlEncoder"/> for the GGUF mmproj, the Qwen3.5
/// safetensors tower through the Engine adapter) on one preprocessed image, and reads the merged grid the placeholder positions need.</summary>
public static class Qwen4VisionInput
{
    /// <summary>Encodes <paramref name="pixelValues"/> <c>[1, 3, H, W]</c>, which must be a whole number of <c>patchSize · merge</c> blocks
    /// (the encoder's own preprocessing is the caller's: resize and normalize first). The grid is <c>(1, H / (patch · merge), W / (patch · merge))</c>.</summary>
    /// <exception cref="ArgumentException">The image is not block-aligned, or the tower returned a token count the grid does not hold.</exception>
    public static Qwen4ImageFeatures Encode(IBackend backend, IVlmImageEncoder encoder, Tensor pixelValues, int patchSize, int merge)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(pixelValues);
        if (pixelValues.Shape.Rank != 4 || pixelValues.Shape[0] != 1 || pixelValues.Shape[1] != 3)
            throw new ArgumentException($"Expected pixel values [1, 3, H, W], got {pixelValues.Shape}.", nameof(pixelValues));
        int block = patchSize * merge;
        int h = (int)pixelValues.Shape[2], w = (int)pixelValues.Shape[3];
        if (block <= 0 || h <= 0 || w <= 0 || h % block != 0 || w % block != 0)
            throw new ArgumentException($"Image {h}x{w} is not a whole number of {block}-pixel merged blocks.", nameof(pixelValues));
        MRopeImageGrid grid = new(1, h / block, w / block);

        // The tower retains BF16 weights even when the text trunk loads as F32. Preserve its floating
        // activations before they seed the text cache, without changing the tower's GEMM precision.
        using F32ProjectionScope projections = F32ProjectionScope.PreserveFloatingInputs(backend);
        using Tensor merged = encoder.Encode(backend, pixelValues);
        backend.Sync();
        int hidden = (int)merged.Shape[merged.Shape.Rank - 1];
        int tokens = (int)(merged.ElementCount / hidden);
        if (tokens != grid.Tokens)
            throw new ArgumentException($"The tower returned {tokens} tokens for a grid of {grid.Tokens}.", nameof(encoder));
        return new Qwen4ImageFeatures(merged.AsReadOnlySpan<float>().ToArray(), tokens, hidden, grid);
    }
}
