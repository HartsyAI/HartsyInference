using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <summary>Checks the storage read by each ungathered gate, including the mixed F16 branch on an F32 stream.</summary>
    internal static (int Sequence, int Width) ValidateGatedResidual(Tensor output, Tensor residual, Tensor value, Tensor gate)
    {
        int width = ValidateModulationStorage(output, value, residual);
        int rank = value.Shape.Rank;
        long sequence = rank >= 2 ? value.Shape[rank - 2] : 1;
        if (sequence is <= 0 or > int.MaxValue || value.ElementCount / width % sequence != 0)
            throw new ArgumentException($"Invalid CUDA gated residual sequence length in {value.Shape}.", nameof(value));
        long batches = value.ElementCount / width / sequence;
        if (batches > uint.MaxValue + 1L || gate.ElementCount < batches * width ||
            gate.ElementCount > long.MaxValue / sizeof(float))
            throw new ArgumentException($"Gate {gate.Shape} must cover {batches} batches of width {width} within CUDA index limits.", nameof(gate));
        RequireSeparateModulation(output, gate);
        return ((int)sequence, width);
    }

    /// <summary>Checks the contiguous tables shared by gated residual and affine FP8 emission.</summary>
    internal static int ValidateIndexedModulation(Tensor output, Tensor input, Tensor? residual, Tensor table,
        Tensor? shift, Tensor rowIndex)
    {
        int width = ValidateModulationStorage(output, input, residual);
        RequireSeparateModulation(output, table);
        if (shift is not null) RequireSeparateModulation(output, shift);
        RequireSeparateModulation(output, rowIndex);
        ModulationSpec mod = ModulationSpec.RowIndexed(table, shift, width, rowIndex, ScaleMode.Raw);
        ValidateModulationIndices(mod, input.ElementCount / width, width);
        return width;
    }

    private static int ValidateModulationStorage(Tensor output, Tensor input, Tensor? residual)
    {
        long count = input.ElementCount;
        if (count <= 0 || count > CudaKernels.MaxModulationElements || output.ElementCount != count ||
            (residual is not null && residual.ElementCount != count))
            throw new ArgumentException($"CUDA modulation requires equal counts in [1, {CudaKernels.MaxModulationElements}].");
        if (!ReferenceEquals(output, input)) RequireSeparateModulation(output, input);
        if (residual is not null && !ReferenceEquals(output, residual)) RequireSeparateModulation(output, residual);
        return ValidateModulationWidth(input);
    }

    private static int ValidateModulationWidth(Tensor input)
    {
        long width = input.Shape.Rank == 0 ? 0 : input.Shape[input.Shape.Rank - 1];
        if (width is <= 0 or > int.MaxValue || input.ElementCount < 0 || input.ElementCount % width != 0)
            throw new ArgumentException($"Invalid CUDA modulation row width in {input.Shape}.", nameof(input));
        return (int)width;
    }

    private static void RequireSeparateModulation(Tensor output, Tensor operand)
    {
        if (output.HasOverlappingHostStorageWithoutSync(operand))
            throw new ArgumentException("CUDA modulation output overlaps an operand.", nameof(output));
    }

    /// <summary>Checks only the used prefix of host-built indices. Device producers own the range of device-only indices.</summary>
    internal static unsafe void ValidateModulationIndices(in ModulationSpec mod, long rows, int width)
    {
        Tensor indices = mod.RowIndex ?? throw new ArgumentException("Expected a modulation row index.", nameof(mod));
        if (indices.DType != DType.I32 || indices.ElementCount < rows || indices.ElementCount > long.MaxValue / sizeof(int))
            throw new ArgumentException($"CUDA modulation needs at least {rows} I32 indices. Got {indices.DType} {indices.Shape}.");
        // Check offsets by subtraction before using the shared row count, which adds width to the offset.
        RequireModulationRow(mod.Scale, mod.ScaleOffset, width);
        RequireModulationRow(mod.Shift, mod.ShiftOffset, width);
        if (!indices.HostBytesCurrent || indices.HostStorageNeverMaterialized) return;

        long available = NormModulateContract.ModulationRowsFor(mod, width);
        int last = (int)Math.Min(available - 1, int.MaxValue);
        int* data = (int*)indices.DataPointer;
        for (long start = 0; start < rows;)
        {
            // Bound the work before reporting a bad index even in a very large tensor.
            int count = (int)Math.Min(rows - start, 16 * 1024);
            ReadOnlySpan<int> chunk = new(data + start, count);
            int invalid = FirstInvalidModulationIndex(chunk, last);
            if (invalid >= 0)
                throw new ArgumentOutOfRangeException(nameof(mod), chunk[invalid], $"Modulation row {start + invalid} requires an index in [0, {last}].");
            start += count;
        }
    }

    // Avoid tiered JIT warmup on short runs where the index scan can dominate a launch.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int FirstInvalidModulationIndex(ReadOnlySpan<int> indices, int last)
    {
        if (Vector.IsHardwareAccelerated && indices.Length >= Vector<int>.Count)
        {
            // Seed with the last vector to cover any tail dropped by the cast.
            Vector<uint> maximum = Vector.AsVectorUInt32(new Vector<int>(indices[^Vector<int>.Count..]));
            foreach (Vector<uint> block in MemoryMarshal.Cast<int, Vector<uint>>(indices))
                maximum = Vector.Max(maximum, block);
            // Unsigned comparison also rejects every negative index.
            if (Vector.LessThanOrEqualAll(maximum, new Vector<uint>((uint)last))) return -1;
        }
        return indices.IndexOfAnyExceptInRange(0, last);
    }

    private static void RequireModulationRow(Tensor? table, long offset, int width)
    {
        if (table is null) return;
        if (table.ElementCount < width || table.ElementCount > long.MaxValue / sizeof(float) || offset > table.ElementCount - width)
            throw new ArgumentException($"CUDA modulation needs a complete, addressable table row of width {width}.", nameof(table));
    }
}
