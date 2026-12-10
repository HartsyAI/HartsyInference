using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

// The bilinear resize and the grid sample on the device. Both match their host references bit for bit.
public sealed partial class CudaBackend
{
    /// <inheritdoc />
    public void InterpolateBilinear2D(Tensor output, Tensor input, bool alignCorners)
    {
        using NvtxRange _nvtx = NvtxRange.Push("InterpolateBilinear2D");
        if (input.DType != DType.F32 || output.DType != DType.F32)
            throw new NotSupportedException($"InterpolateBilinear2D only supports F32; got input {input.DType}, output {output.DType}.");
        if (input.Shape.Rank != 4 || output.Shape.Rank != 4 || input.Shape[0] != output.Shape[0] || input.Shape[1] != output.Shape[1])
            throw new ArgumentException($"InterpolateBilinear2D takes [N,C,H,W] tensors with the same N and C; got input {input.Shape}, output {output.Shape}.");
        if (output.ElementCount == 0) return;
        if (input.ElementCount == 0)
            throw new ArgumentException($"InterpolateBilinear2D has no pixels to read; got input {input.Shape}, output {output.Shape}.", nameof(input));
        using OpScope _op = EnterOp();
        EnsureKernels();
        ulong pIn = 0, pOut = 0;
        bool cached = false;
        try
        {
            pIn = GpuTransferHelper.CopyToDevice(input);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchInterpolateBilinear2D(pOut, pIn, input.Shape[0] * input.Shape[1], (int)input.Shape[2], (int)input.Shape[3],
                (int)output.Shape[2], (int)output.Shape[3], alignCorners, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pIn);
        }
    }

    /// <inheritdoc />
    public void GridSample2D(Tensor output, Tensor input, Tensor grid, in GridSampleSpec spec, Tensor? weights = null)
    {
        using NvtxRange _nvtx = NvtxRange.Push("GridSample2D");
        GridSampleGeometry g = GridSampleContract.Validate(output, input, grid, weights, spec);
        if (g.Total == 0) return;
        using OpScope _op = EnterOp();
        EnsureKernels();
        ulong pIn = 0, pGrid = 0, pWeights = 0, pOut = 0;
        bool cached = false;
        try
        {
            pIn = GpuTransferHelper.CopyToDevice(input);
            pGrid = GpuTransferHelper.CopyToDevice(grid);
            pWeights = weights is null ? 0 : GpuTransferHelper.CopyToDevice(weights);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchGridSample2D(pOut, pIn, pGrid, pWeights, g, spec, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            if (pWeights != 0) GpuTransferHelper.FreeDevice(pWeights);
            GpuTransferHelper.FreeDevice(pGrid);
            GpuTransferHelper.FreeDevice(pIn);
        }
    }
}
