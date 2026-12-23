using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Host-only checks for CUDA modulation launch geometry and table addressing.</summary>
public sealed class CudaModulationBoundsTests
{
    [Fact]
    public void BatchGateCoversEveryBatchAndAllowsInPlaceResidual()
    {
        using Tensor residual = new(new TensorShape(70), DType.F32);
        using Tensor value = new(new TensorShape(2, 5, 7), DType.F16);
        using Tensor gate = new(new TensorShape(2, 7), DType.F32);
        using Tensor shortGate = new(new TensorShape(7), DType.F32);
        using Tensor shortBuffer = new(new TensorShape(69), DType.F32);

        Assert.Equal((5, 7), CudaBackend.ValidateGatedResidual(residual, residual, value, gate));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateGatedResidual(residual, residual, value, shortGate));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateGatedResidual(shortBuffer, residual, value, gate));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateGatedResidual(residual, shortBuffer, value, gate));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateGatedResidual(residual, residual, value, residual));
    }

    [Fact]
    public void SingleRowAcceptsSharedResidualAndValue()
    {
        using Tensor row = new(new TensorShape(9), DType.F32);
        using Tensor gate = new(new TensorShape(1, 9), DType.F32);
        Assert.Equal((1, 9), CudaBackend.ValidateGatedResidual(row, row, row, gate));
    }

    [Theory]
    [InlineData(1L, 0L)]
    [InlineData(1L, 2147483648L)]
    [InlineData(2147483648L, 1L)]
    [InlineData(4294967296L, 128L)]
    public void RejectsUnsupportedLaunchDimensions(long rows, long width)
    {
        using Tensor input = new(new TensorShape(rows, width), DType.F32);
        using Tensor gate = new(new TensorShape(width), DType.F32);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateGatedResidual(input, input, input, gate));
        Assert.True(input.HostStorageNeverMaterialized);
    }

    [Fact]
    public void Fp8EmitChecksOnlyUsedIndicesAgainstBothTables()
    {
        using Tensor input = new(new TensorShape(2, 3, 5), DType.F32);
        using Tensor output = new(input.Shape, DType.F8E4M3);
        using Tensor scale = new(new TensorShape(3, 5), DType.F32);
        using Tensor shift = new(new TensorShape(2, 5), DType.F32);
        using Tensor ids = new(new TensorShape(7), DType.I32);
        ids.AsSpan<int>()[5] = 1;
        ids.AsSpan<int>()[6] = -1;
        Assert.Equal(5, CudaBackend.ValidateIndexedModulation(output, input, null, scale, shift, ids));
        ids.AsSpan<int>()[5] = 2;
        Assert.Equal(5, CudaBackend.ValidateIndexedModulation(output, input, null, scale, null, ids));
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaBackend.ValidateIndexedModulation(output, input, null, scale, shift, ids));
        ids.AsSpan<int>()[5] = -1;
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaBackend.ValidateIndexedModulation(output, input, null, scale, null, ids));
    }

    [Fact]
    public void IndexedGateChecksStorageEvenForLazyZeroIndices()
    {
        using Tensor value = new(new TensorShape(2, 3, 5), DType.F32);
        using Tensor residual = new(value.Shape, DType.F32);
        using Tensor table = new(new TensorShape(3, 5), DType.F32);
        using Tensor ids = new(new TensorShape(6), DType.I32);
        using Tensor fewerIds = new(new TensorShape(5), DType.I32);
        using Tensor small = new(new TensorShape(4), DType.F32);
        Assert.Equal(5, CudaBackend.ValidateIndexedModulation(residual, value, residual, table, null, ids));
        Assert.True(ids.HostStorageNeverMaterialized);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateIndexedModulation(small, value, residual, table, null, ids));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateIndexedModulation(residual, value, small, table, null, ids));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateIndexedModulation(residual, value, residual, small, null, ids));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateIndexedModulation(residual, value, residual, table, null, fewerIds));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateIndexedModulation(residual, value, residual, table, null, table));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateIndexedModulation(residual, value, residual, residual, null, ids));
        ids.AsSpan<int>()[1] = 3;
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaBackend.ValidateIndexedModulation(residual, value, residual, table, null, ids));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(153)]
    [InlineData(8192)]
    [InlineData(16387)]
    public void IndexScanReportsFirstInvalidRowAfterEachEdit(int rows)
    {
        using Tensor table = new(new TensorShape(7, 3), DType.F32);
        using Tensor ids = new(new TensorShape(rows + 1), DType.I32);
        ModulationSpec mod = ModulationSpec.RowIndexed(table, null, 3, ids, ScaleMode.Raw);
        Span<int> data = ids.AsSpan<int>();
        data.Fill(6);
        data[rows] = -1;
        CudaBackend.ValidateModulationIndices(mod, rows, 3);

        data[rows - 1] = 7;
        ArgumentOutOfRangeException tail = Assert.Throws<ArgumentOutOfRangeException>(
            () => CudaBackend.ValidateModulationIndices(mod, rows, 3));
        Assert.Equal(7, tail.ActualValue);
        Assert.Contains($"Modulation row {rows - 1} ", tail.Message);

        data[rows / 2] = int.MinValue;
        ArgumentOutOfRangeException first = Assert.Throws<ArgumentOutOfRangeException>(
            () => CudaBackend.ValidateModulationIndices(mod, rows, 3));
        Assert.Equal(int.MinValue, first.ActualValue);
        Assert.Contains($"Modulation row {rows / 2} ", first.Message);
    }

    [Fact]
    public void PackedFallbackRespectsBothOffsetsAndStride()
    {
        using Tensor packed = new(new TensorShape(23), DType.F32);
        using Tensor ids = new(new TensorShape(2), DType.I32);
        ModulationSpec mod = new(packed, packed, ScaleMode.OnePlus, 1, 12, 2, 7, ids);
        CudaBackend.ValidateModulationIndices(mod, 2, 5);
        ids.AsSpan<int>()[1] = 1;
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaBackend.ValidateModulationIndices(mod, 2, 5));
        CudaBackend.ValidateModulationIndices(mod with { ShiftOffset = 6 }, 2, 5);
    }

    [Fact]
    public void RejectsOverflowingTableOffsetAndByteSize()
    {
        using Tensor ids = new(new TensorShape(1), DType.I32);
        using Tensor scale = new(new TensorShape(2), DType.F32);
        using Tensor huge = new(new TensorShape((1L << 62) + 2), DType.F32);
        ModulationSpec mod = ModulationSpec.RowIndexed(scale, null, 2, ids, ScaleMode.Raw);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateModulationIndices(mod with { ScaleOffset = long.MaxValue }, 1, 2));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateModulationIndices(mod with { Scale = huge }, 1, 2));
    }

    [Fact]
    public void PendingDeviceWriteSkipsStaleHostBytesAndStillRequiresFullTableRows()
    {
        using Tensor input = new(new TensorShape(2, 5), DType.F32);
        using Tensor output = new(input.Shape, DType.F8E4M3);
        using Tensor table = new(new TensorShape(5), DType.F32);
        using Tensor small = new(new TensorShape(4), DType.F32);
        using Tensor ids = new(new TensorShape(2), DType.I32);
        ids.AsSpan<int>()[0] = -1;
        ids.SetGpuBinding(1, () => throw new InvalidOperationException("Unexpected readback."), () => { });
        Assert.False(ids.HostBytesCurrent);
        Assert.Equal(5, CudaBackend.ValidateIndexedModulation(output, input, null, table, table, ids));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateIndexedModulation(output, input, null, table, small, ids));
        Assert.False(ids.HostBytesCurrent);
    }
}
