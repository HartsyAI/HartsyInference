using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <inheritdoc />
    public bool SupportsW4A8ConvRot => _kernels?.HasW4A8ConvRot == true;

    /// <inheritdoc />
    public Tensor DecodeW4A8ConvRot(Tensor packed, Tensor relative, Tensor channel, Tensor codebook)
    {
        using NvtxRange range = NvtxRange.Push("DecodeW4A8ConvRot");
        if (!SupportsW4A8ConvRot)
            throw new NotSupportedException("The W4A8 ConvRot kernel is unavailable.");
        if (packed.Shape.Rank != 2 || packed.DType != DType.I8 || packed.Shape[0] < 1 ||
            packed.Shape[1] < 128 || packed.Shape[1] % 128 != 0)
            throw new ArgumentException("Expected I8 packed rows covering complete 256-column groups.", nameof(packed));

        long rows = packed.Shape[0], width = checked(packed.Shape[1] * 2);
        if (relative.DType != DType.F8E4M3 || relative.Fp8ScaleFactor != 1f || relative.Shape != new TensorShape(rows, width / 16) ||
            channel.DType != DType.F32 || channel.ElementCount != rows || codebook.DType != DType.F32 || codebook.ElementCount != 16)
            throw new ArgumentException("Expected unscaled E4M3 groups, F32 row scales and a 16-level F32 codebook.");
        uint blocks = (uint)checked((int)(packed.ElementCount / 128));
        using OpScope op = EnterOp();
        Tensor output = new(new TensorShape(rows, width), DType.BF16);
        ulong codes = 0, scales = 0, factors = 0, levels = 0, result = 0;
        try
        {
            codes = GpuTransferHelper.CopyToDevice(packed);
            scales = GpuTransferHelper.CopyToDevice(relative);
            factors = GpuTransferHelper.CopyToDevice(channel);
            levels = GpuTransferHelper.CopyToDevice(codebook);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            result = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchW4A8ConvRot(result, codes, scales, factors, levels, blocks, (uint)(width / 256), _stream.Handle);
            GpuTransferHelper.CacheActivation(output, result, bytes);
            return output;
        }
        catch
        {
            GpuTransferHelper.FreeDevice(result);
            output.Dispose();
            throw;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(levels);
            GpuTransferHelper.FreeDevice(factors);
            GpuTransferHelper.FreeDevice(scales);
            GpuTransferHelper.FreeDevice(codes);
        }
    }
}
