namespace HartsyInference.Core.Tensors;

/// <summary>Packs tensors with a shared row shape into one contiguous tensor.</summary>
public static class TensorRowPacking
{
    /// <summary>Concatenates one- or two-dimensional tensors along their first dimension, preserving their stored bits.</summary>
    public static unsafe Tensor Concatenate(params Tensor[] parts)
    {
        ArgumentNullException.ThrowIfNull(parts);
        if (parts.Length == 0) throw new ArgumentException("At least one tensor is required.", nameof(parts));
        Tensor first = parts[0];
        if (first.Shape.Rank is not (1 or 2) || first.Shape[0] == 0)
            throw new ArgumentException("Expected non-empty one- or two-dimensional tensors.", nameof(parts));
        DType dtype = first.DType;
        long columns = first.ElementCount / first.Shape[0];
        long rows = 0;
        foreach (Tensor part in parts)
        {
            if (part.DType != dtype || part.Shape.Rank != first.Shape.Rank || part.Shape[0] == 0 || part.ElementCount / part.Shape[0] != columns)
                throw new ArgumentException("Tensor row shapes and dtypes must match.", nameof(parts));
            rows = checked(rows + part.Shape[0]);
        }
        TensorShape shape = first.Shape.Rank == 1 ? new TensorShape(rows) : new TensorShape(rows, columns);
        Tensor result = new(shape, dtype);
        try
        {
            long rowBytes = dtype.ComputeByteCount(columns);
            byte* dst = (byte*)result.DataPointer;
            long offset = 0;
            foreach (Tensor part in parts)
            {
                long bytes = checked(part.Shape[0] * rowBytes);
                Buffer.MemoryCopy((void*)part.DataPointer, dst + offset, bytes, bytes);
                offset += bytes;
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }
}
