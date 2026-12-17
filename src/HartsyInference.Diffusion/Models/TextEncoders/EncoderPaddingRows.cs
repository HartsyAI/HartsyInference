using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>Zeroes the encoder output rows of padding positions, for pipelines whose denoiser attends to every text
/// row with no mask while its reference multiplies the text states by their attention mask (diffusers
/// <c>prompt_embeds * attention_mask</c>, ComfyUI <c>zero_out_masked=True</c>). An encoder emits non-zero states at
/// padding positions, which would otherwise reach the denoiser as text.</summary>
public static class EncoderPaddingRows
{
    /// <summary>Sets every row of <paramref name="states"/> (<c>[..., rows, width]</c>, F32, host) whose
    /// <paramref name="mask"/> entry is 0 to zero, in every batch item, in place.</summary>
    /// <param name="states">Encoder output, F32, rank 2 or more.</param>
    /// <param name="mask">One entry per row: 1 keeps the row, 0 zeroes it.</param>
    public static void Zero(Tensor states, ReadOnlySpan<int> mask)
    {
        ArgumentNullException.ThrowIfNull(states);
        if (states.DType != DType.F32)
        {
            throw new ArgumentException($"Encoder states must be F32, got {states.DType}.", nameof(states));
        }
        if (states.Shape.Rank < 2)
        {
            throw new ArgumentException($"Encoder states must be at least rank 2, got {states.Shape.Rank}.",
                nameof(states));
        }
        int rows = (int)states.Shape[states.Shape.Rank - 2];
        int width = (int)states.Shape[states.Shape.Rank - 1];
        if (mask.Length != rows)
        {
            throw new ArgumentException($"The mask has {mask.Length} entries for {rows} rows.", nameof(mask));
        }
        int batch = (int)(states.ElementCount / ((long)rows * width));
        Span<float> data = states.AsSpan<float>();
        for (int b = 0; b < batch; b++)
        {
            for (int r = 0; r < rows; r++)
            {
                if (mask[r] == 0)
                {
                    data.Slice((b * rows + r) * width, width).Clear();
                }
            }
        }
    }
}
