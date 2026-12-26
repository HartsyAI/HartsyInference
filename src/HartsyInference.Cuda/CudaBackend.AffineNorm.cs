using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <inheritdoc />
    public void GroupNorm(Tensor output, Tensor input, Tensor weight, Tensor bias, int groups, float eps)
    {
        using NvtxRange _nvtx = NvtxRange.Push(nameof(GroupNorm));
        using OpScope _op = EnterOp();
        AffineNorm(output, input, weight, bias, groups, eps, silu: false);
    }

    /// <inheritdoc />
    public void GroupNormSilu(Tensor output, Tensor input, Tensor weight, Tensor bias, int groups, float eps)
    {
        using NvtxRange _nvtx = NvtxRange.Push(nameof(GroupNormSilu));
        using OpScope _op = EnterOp();
        AffineNorm(output, input, weight, bias, groups, eps, silu: true);
    }

    /// <inheritdoc />
    public void LayerNorm(Tensor output, Tensor input, Tensor weight, Tensor bias, float eps)
    {
        using NvtxRange _nvtx = NvtxRange.Push(nameof(LayerNorm));
        using OpScope _op = EnterOp();
        AffineNorm(output, input, weight, bias, null, eps, silu: false);
    }

    /// <summary>Checks the 32-bit element offsets and grid used by the affine PTX kernels before uploading operands.</summary>
    internal static (int Rows, int Width, int Spatial, DType Storage) AffineNormGeometry(
        Tensor output, Tensor input, Tensor weight, Tensor bias, int? groups, IReadOnlyCollection<DType>? ggufDequantTypes = null)
    {
        int rank = input.Shape.Rank;
        if (rank < (groups.HasValue ? 2 : 1))
            throw new ArgumentException($"Missing normalization dimensions in {input.Shape}.", nameof(input));
        if (!Activation(input.DType) || !Activation(output.DType))
            throw new NotSupportedException($"Unsupported CUDA normalization types {input.DType} to {output.DType}.");

        long count = 1;
        for (int i = 0; i < rank; i++)
        {
            long dim = input.Shape[i];
            if (dim <= 0 || dim > int.MaxValue || dim > uint.MaxValue / count)
                throw new ArgumentException($"Unsupported CUDA normalization shape {input.Shape}.", nameof(input));
            count *= dim;
        }
        if (output.ElementCount != count)
            throw new ArgumentException($"Normalization needs {count} outputs, got {output.ElementCount}.", nameof(output));
        int width = (int)input.Shape[groups.HasValue ? 1 : rank - 1];
        RequireAffine(weight, width, nameof(weight), ggufDequantTypes);
        RequireAffine(bias, width, nameof(bias), ggufDequantTypes);

        if (groups is int g)
        {
            if (g <= 0 || width % g != 0)
                throw new ArgumentException($"Group count {g} must be positive and divide {width} channels.", nameof(groups));
            int batch = (int)input.Shape[0];
            long spatial = count / batch / width;
            // A single group's strided reduction also needs room for the last block-stride increment.
            if (spatial > int.MaxValue || (long)batch * g > int.MaxValue || count / batch / g > uint.MaxValue - 255)
                throw new ArgumentException($"Unsupported CUDA GroupNorm geometry {input.Shape}, {g} groups.", nameof(input));
            return (batch, width, (int)spatial, input.DType);
        }

        if (count / width > int.MaxValue)
            throw new ArgumentException("Too many LayerNorm rows for a CUDA launch.", nameof(input));
        // Preserve the single-pass NormModulate conversion used for F32 residuals feeding F16 branches.
        bool fused = input.DType == DType.F32 && output.DType == DType.F16;
        if (fused) CudaKernels.ValidateNormModulateWidth(NormKind.LayerNorm, NormAxis.LastDim, width);
        return ((int)(count / width), width, 1, fused ? DType.F16 : input.DType);

        static bool Activation(DType type) => type == DType.F32 || type == DType.F16 || type == DType.BF16;

        static void RequireAffine(Tensor tensor, int length, string name, IReadOnlyCollection<DType>? dequantTypes)
        {
            if (tensor.ElementCount != length)
                throw new ArgumentException($"Normalization needs {length} elements in {name}, got {tensor.ElementCount}.", name);
            if (Activation(tensor.DType)) return;
            // CastIfNeeded sees only the dtype. It cannot apply checkpoint scale tensors.
            if (tensor.QuantInfo is not null)
                throw new NotSupportedException($"CUDA normalization cannot unpack {name} with {tensor.QuantInfo.Format} metadata.");
            if (tensor.DType == DType.F8E4M3 && tensor.Fp8ScaleFactor == 1f) return;
            if (tensor.DType.IsQuantized && dequantTypes?.Contains(tensor.DType) == true
                && tensor.DType.BlockElementCount > 0 && length % tensor.DType.BlockElementCount == 0)
                return;
            throw new NotSupportedException($"Unsupported CUDA normalization {name} format {tensor.DType}.");
        }
    }

    private void AffineNorm(Tensor output, Tensor input, Tensor weight, Tensor bias, int? groups, float eps, bool silu)
    {
        (int rows, int width, int spatial, DType storage) = AffineNormGeometry(output, input, weight, bias, groups,
            _kernels?.GgufDequantTypes);
        EnsureKernels();
        ulong x = 0, w = 0, b = 0, wCast = 0, bCast = 0, result = 0, temp = 0;
        try
        {
            x = GpuTransferHelper.CopyToDevice(input);
            w = ReferenceEquals(weight, input) ? x : GpuTransferHelper.CopyToDevice(weight);
            b = ReferenceEquals(bias, weight) ? w : ReferenceEquals(bias, input) ? x : GpuTransferHelper.CopyToDevice(bias);
            DType type = input.DType;
            ulong scale = CastIfNeeded(w, weight.DType, type, width, out wCast);
            ulong shift = ReferenceEquals(bias, weight) ? scale : CastIfNeeded(b, bias.DType, type, width, out bCast);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            result = GpuTransferHelper.AllocateDevice(bytes);
            if (storage != output.DType)
                temp = GpuTransferHelper.AllocateDevice((nuint)(input.ElementCount * storage.SizeInBytes));
            ulong y = temp == 0 ? result : temp;
            nint stream = _stream.Handle;
            if (groups is int g)
            {
                if (silu)
                {
                    if (type == DType.F16) _kernels!.LaunchGroupNormSiluF16(y, x, scale, shift, rows, width, spatial, g, eps, stream);
                    else if (type == DType.BF16) _kernels!.LaunchGroupNormSiluBf16(y, x, scale, shift, rows, width, spatial, g, eps, stream);
                    else _kernels!.LaunchGroupNormSilu(y, x, scale, shift, rows, width, spatial, g, eps, stream);
                }
                else
                {
                    if (type == DType.F16) _kernels!.LaunchGroupNormF16(y, x, scale, shift, rows, width, spatial, g, eps, stream);
                    else if (type == DType.BF16) _kernels!.LaunchGroupNormBf16(y, x, scale, shift, rows, width, spatial, g, eps, stream);
                    else _kernels!.LaunchGroupNorm(y, x, scale, shift, rows, width, spatial, g, eps, stream);
                }
            }
            else if (type == DType.F16) _kernels!.LaunchLayerNormF16(y, x, scale, shift, width, rows, eps, stream);
            else if (type == DType.BF16) _kernels!.LaunchLayerNormBf16(y, x, scale, shift, width, rows, eps, stream);
            else if (storage == DType.F16)
                _kernels!.LaunchNormModulate(y, x, scale, shift, 0, 0, 0, NormKind.LayerNorm, NormAxis.LastDim, type, storage, false, eps,
                    new NormModulateGeometry(rows, width, 1, 0, width, 0, 0), stream);
            else _kernels!.LaunchLayerNorm(y, x, scale, shift, width, rows, eps, stream);

            if (temp != 0) CastOnGpu(result, temp, storage, output.DType, input.ElementCount);
            GpuTransferHelper.CacheActivation(output, result, bytes);
            result = 0;
        }
        finally
        {
            if (wCast != 0) CudaMemory.FreeAsync(wCast, _stream.Handle);
            if (bCast != 0) CudaMemory.FreeAsync(bCast, _stream.Handle);
            GpuTransferHelper.FreeDevice(temp);
            GpuTransferHelper.FreeDevice(result);
            // A rebind can displace an input shared by several arguments. Return that pointer only once.
            if (b != x && b != w) GpuTransferHelper.FreeDevice(b);
            if (w != x) GpuTransferHelper.FreeDevice(w);
            GpuTransferHelper.FreeDevice(x);
        }
    }
}
