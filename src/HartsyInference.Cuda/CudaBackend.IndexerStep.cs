using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <inheritdoc />
    public bool SupportsIndexerStep
    {
        get
        {
            EnsureKernels();
            return _kernels!.HasIndexerStepKernels;
        }
    }

    /// <inheritdoc />
    public void IndexerAppendGroupMean(Tensor rawKeys, Tensor key, Tensor mean, ulong devicePos, int groupSize)
    {
        using NvtxRange _nvtx = NvtxRange.Push("IndexerAppendGroupMean");
        if (rawKeys.DType != DType.F32 || key.DType != DType.F32 || mean.DType != DType.F32)
            throw new NotSupportedException("IndexerAppendGroupMean supports F32 operands only.");
        if (devicePos == 0) throw new ArgumentException("IndexerAppendGroupMean reads its row from a device position buffer.", nameof(devicePos));
        int dim = (int)key.ElementCount;
        if (groupSize < 1 || mean.ElementCount != dim || rawKeys.Shape.Rank != 2 || rawKeys.Shape[1] != dim || rawKeys.Shape[0] % groupSize != 0)
            throw new ArgumentException("IndexerAppendGroupMean takes [rows, dim] raw keys of whole groups and a key and mean of dim values.");
        EnsureKernels();
        if (!_kernels!.HasIndexerStepKernels) throw new NotSupportedException("IndexerAppendGroupMean needs indexer_step_f32.ptx, which is not in the Ptx folder.");
        using OpScope _op = EnterOp();
        ulong pRaw = 0, pKey = 0, pMean = 0;
        bool cached = false;
        try
        {
            pRaw = GpuTransferHelper.CopyToDevice(rawKeys);
            pKey = GpuTransferHelper.CopyToDevice(key);
            nuint meanBytes = GpuTransferHelper.ByteSize(mean);
            pMean = GpuTransferHelper.AllocateDevice(meanBytes);
            _kernels.LaunchIndexerAppendGroupMean(pRaw, pKey, pMean, devicePos, groupSize, dim, _stream.Handle);
            GpuTransferHelper.CacheActivation(mean, pMean, meanBytes);
            // The raw keys were written in place: keep them resident.
            GpuTransferHelper.CacheActivation(rawKeys, pRaw, GpuTransferHelper.ByteSize(rawKeys));
            cached = true;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pKey);
            if (!cached)
            {
                GpuTransferHelper.FreeDevice(pMean);
                GpuTransferHelper.FreeDevice(pRaw);
            }
        }
    }

    /// <inheritdoc />
    public void ScatterRowAtDeviceIndex(Tensor table, Tensor row, ulong index, int entry)
    {
        using NvtxRange _nvtx = NvtxRange.Push("ScatterRowAtDeviceIndex");
        if (table.DType != DType.F32 || row.DType != DType.F32) throw new NotSupportedException("ScatterRowAtDeviceIndex supports F32 operands only.");
        if (index == 0 || entry is < 0 or > 1) throw new ArgumentException("ScatterRowAtDeviceIndex reads entry 0 or 1 of a device index buffer.");
        int width = (int)row.ElementCount;
        if (table.Shape.Rank != 2 || table.Shape[1] != width)
            throw new ArgumentException("ScatterRowAtDeviceIndex takes a [rows, width] table and a row of width values.");
        EnsureKernels();
        if (!_kernels!.HasIndexerStepKernels) throw new NotSupportedException("ScatterRowAtDeviceIndex needs indexer_step_f32.ptx, which is not in the Ptx folder.");
        using OpScope _op = EnterOp();
        ulong pTable = 0, pRow = 0;
        bool cached = false;
        try
        {
            pTable = GpuTransferHelper.CopyToDevice(table);
            pRow = GpuTransferHelper.CopyToDevice(row);
            _kernels.LaunchScatterRowDeviceIndex(pTable, pRow, index, entry, width, _stream.Handle);
            GpuTransferHelper.CacheActivation(table, pTable, GpuTransferHelper.ByteSize(table));
            cached = true;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pRow);
            if (!cached) GpuTransferHelper.FreeDevice(pTable);
        }
    }
}
