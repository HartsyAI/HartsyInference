using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Gathers the rows of one prefix from their sources: the token table for text slots, the vision tower for the patches of the frame and
/// of the crop, the state projection for history rows, the learned head tokens.</summary>
public static class DexterPrefixEmbedding
{
    /// <summary>The prefix's embeddings, <c>[1, layout.Length, hidden]</c> F32, owned by the caller. Each source is row-major with rows of
    /// <paramref name="hidden"/> values; a source a layout does not use may be empty.</summary>
    /// <param name="text">One row per entry of <see cref="DexterPrefixLayout.TextIds"/>, in order.</param>
    /// <param name="state">The projected history rows.</param>
    /// <param name="frame">The merged tokens of the frame, row-major over its grid.</param>
    /// <param name="fovea">The merged tokens of the crop, row-major over its grid.</param>
    /// <param name="head">The learned head tokens.</param>
    /// <exception cref="InvalidDataException">A slot names a row its source does not have.</exception>
    public static Tensor Gather(DexterPrefixLayout layout, int hidden, ReadOnlySpan<float> text, ReadOnlySpan<float> state,
        ReadOnlySpan<float> frame, ReadOnlySpan<float> fovea, ReadOnlySpan<float> head)
    {
        ArgumentNullException.ThrowIfNull(layout);
        if (hidden < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hidden));
        }
        Tensor embeddings = new(new TensorShape(1, layout.Length, hidden), DType.F32);
        try
        {
            Span<float> target = embeddings.AsSpan<float>();
            for (int slot = 0; slot < layout.Length; slot++)
            {
                DexterSegment segment = layout.Segments[slot];
                ReadOnlySpan<float> source = segment switch
                {
                    DexterSegment.Text => text,
                    DexterSegment.State => state,
                    DexterSegment.Frame => frame,
                    DexterSegment.Fovea => fovea,
                    DexterSegment.Head => head,
                    _ => throw new InvalidDataException($"Slot {slot} has the unknown segment {segment}."),
                };
                int row = layout.Indices[slot];
                if (row < 0 || (long)(row + 1) * hidden > source.Length)
                {
                    throw new InvalidDataException(
                        $"Slot {slot} reads row {row} of the {segment} source, which has {source.Length / hidden} rows.");
                }
                source.Slice(row * hidden, hidden).CopyTo(target.Slice(slot * hidden, hidden));
            }
            return embeddings;
        }
        catch
        {
            embeddings.Dispose();
            throw;
        }
    }
}
