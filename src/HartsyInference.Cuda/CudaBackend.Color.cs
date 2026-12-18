using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

// Colour conversions on the device (Kernels/vision/oklab_gamut.cu).
public sealed partial class CudaBackend
{
    /// <inheritdoc />
    public void ClipOkLabGamut(Tensor output, Tensor input, in OkLabNormalization normalization)
    {
        using NvtxRange _nvtx = NvtxRange.Push("ClipOkLabGamut");
        long pixels = OkLabGamutReference.Validate(output, input, normalization);
        using OpScope _op = EnterOp();
        EnsureKernels();
        ulong pIn = 0, pOut = 0;
        bool cached = false;
        try
        {
            pIn = GpuTransferHelper.CopyToDevice(input);
            nuint bytes = (nuint)(input.ElementCount * sizeof(float));
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchOkLabClipGamut(pOut, pIn, pixels, normalization, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pIn);
        }
    }
}
