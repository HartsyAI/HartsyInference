using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Backends.Layout;

namespace HartsyInference.Cuda;

// The bilinear 2D resamplers (Kernels/vision/resample2d.cu): one by-value geometry parameter each, so a launch captures into a graph.
public sealed partial class CudaKernels
{
    private CudaModule? _resample2dModule;
    private nint _interpolateBilinear2dF32, _gridSample2dF32;

    /// <summary>Kernel parameter of the bilinear resize; mirrors <c>Interpolate2dArgs</c> in <c>resample2d.cu</c> field for field.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Interpolate2dArgs
    {
        public ulong Total;
        public int InH;
        public int InW;
        public int OutH;
        public int OutW;
        public int AlignCorners;
        public int Reserved;
    }

    /// <summary>Kernel parameter of the grid sample; mirrors <c>GridSample2dArgs</c> field for field.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct GridSample2dArgs
    {
        public ulong Total;
        public ulong Samples;
        public int Channels;
        public int InH;
        public int InW;
        public int Coordinates;
        public int Border;
        public int Reserved;
    }

    private void LoadResample2dKernels()
    {
        _resample2dModule = LoadOwnedModule(Ptx("resample2d"));
        _interpolateBilinear2dF32 = _resample2dModule.GetFunction("interpolate_bilinear2d_f32");
        _gridSample2dF32 = _resample2dModule.GetFunction("grid_sample2d_f32");
    }

    /// <summary>Bilinear resize of <paramref name="planes"/> <c>[inH, inW]</c> planes to <c>[outH, outW]</c>.</summary>
    public unsafe void LaunchInterpolateBilinear2D(ulong output, ulong input, long planes, int inH, int inW, int outH, int outW, bool alignCorners, nint stream)
    {
        Interpolate2dArgs args = new() { Total = (ulong)(planes * outH * outW), InH = inH, InW = inW, OutH = outH, OutW = outW, AlignCorners = alignCorners ? 1 : 0 };
        ulong outArg = output, inArg = input;
        void** a = stackalloc void*[3];
        a[0] = &outArg; a[1] = &inArg; a[2] = &args;
        CudaDriverApi.cuLaunchKernel(_interpolateBilinear2dF32, Blocks((long)args.Total), 1, 1, BlockSize, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>Bilinear sampling at the positions of <paramref name="grid"/>; <paramref name="weights"/> 0 leaves the samples unscaled.</summary>
    public unsafe void LaunchGridSample2D(ulong output, ulong input, ulong grid, ulong weights, in GridSampleGeometry g, in GridSampleSpec spec, nint stream)
    {
        GridSample2dArgs args = new()
        {
            Total = (ulong)g.Total, Samples = (ulong)g.Samples, Channels = g.Channels, InH = g.InputHeight, InW = g.InputWidth,
            Coordinates = spec.Coordinates switch { GridSampleCoordinates.AlignCorners => 1, GridSampleCoordinates.HalfPixel => 2, _ => 0 },
            Border = spec.Padding == GridSamplePadding.Border ? 1 : 0,
        };
        ulong outArg = output, inArg = input, gridArg = grid, weightsArg = weights;
        void** a = stackalloc void*[5];
        a[0] = &outArg; a[1] = &inArg; a[2] = &gridArg; a[3] = &weightsArg; a[4] = &args;
        CudaDriverApi.cuLaunchKernel(_gridSample2dF32, Blocks((long)args.Total), 1, 1, BlockSize, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }
}
