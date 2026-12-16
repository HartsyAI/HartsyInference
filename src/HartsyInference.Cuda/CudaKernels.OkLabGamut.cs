using System.Runtime.InteropServices;
using HartsyInference.Core.Imaging;

namespace HartsyInference.Cuda;

// The OKLab gamut clip (Kernels/vision/oklab_gamut.cu).
public sealed partial class CudaKernels
{
    private nint _okLabClipGamutF32;

    /// <summary>Kernel parameter of <c>oklab_clip_gamut_f32</c>; mirrors <c>OkLabGamutArgs</c> field for field.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct OkLabGamutArgs
    {
        public ulong Pixels;
        public float MeanL, MeanA, MeanB;
        public float StdL, StdA, StdB;
    }

    private void LoadOkLabGamutKernels() => _okLabClipGamutF32 = LoadOwnedModule(Ptx("oklab_gamut")).GetFunction("oklab_clip_gamut_f32");

    /// <summary>Launches the gamut clip of planar pixels, one thread per pixel.</summary>
    public unsafe void LaunchOkLabClipGamut(ulong output, ulong input, long pixels, in OkLabNormalization normalization, nint stream)
    {
        OkLabGamutArgs args = new()
        {
            Pixels = (ulong)pixels,
            MeanL = normalization.MeanL, MeanA = normalization.MeanA, MeanB = normalization.MeanB,
            StdL = normalization.StdL, StdA = normalization.StdA, StdB = normalization.StdB,
        };
        ulong outArg = output, inArg = input;
        void** a = stackalloc void*[3];
        a[0] = &outArg; a[1] = &inArg; a[2] = &args;
        uint grid = (uint)Math.Min((pixels + BlockSize - 1) / BlockSize, NormMaxBlocks);
        CudaDriverApi.cuLaunchKernel(_okLabClipGamutF32, grid, 1, 1, BlockSize, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }
}
