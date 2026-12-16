using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;

namespace HartsyInference.Engine.Tests.Services;

/// <summary><see cref="IBackend.InterpolateBilinear2D"/> and <see cref="IBackend.GridSample2D"/> on CUDA give the host reference's bits, so a model whose
/// resizes moved from the host to the device keeps its output.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Resample2dCudaTests
{
    [CudaDeviceFact]
    public void BilinearResize_IsTheHostsBitForBit()
    {
        using CudaBackend cuda = new(0, Ernie5ModelGpuParityTests.PtxDirectory());
        using IBackend cpu = new CpuBackend();
        using Tensor input = Random(new TensorShape(1, 5, 37, 53), 1, 3f);
        foreach ((int h, int w) in new[] { (1, 1), (37, 53), (74, 106), (111, 64), (9, 300) })
            foreach (bool alignCorners in new[] { true, false })
            {
                using Tensor expected = new(new TensorShape(1, 5, h, w), DType.F32), actual = new(expected.Shape, DType.F32);
                cpu.InterpolateBilinear2D(expected, input, alignCorners);
                cuda.InterpolateBilinear2D(actual, input, alignCorners);
                AssertSameBits(expected, actual, $"{h}x{w} alignCorners={alignCorners}");
            }
    }

    [CudaDeviceFact]
    public void BilinearResize_OfAnEmptyImageIsRefused()
    {
        using CudaBackend cuda = new(0, Ernie5ModelGpuParityTests.PtxDirectory());
        using Tensor empty = new(new TensorShape(1, 2, 0, 4), DType.F32), output = new(new TensorShape(1, 2, 3, 3), DType.F32);

        Assert.Throws<ArgumentException>(() => cuda.InterpolateBilinear2D(output, empty, alignCorners: false));
    }

    [CudaDeviceFact]
    public void GridSample_IsTheHostsBitForBit()
    {
        using CudaBackend cuda = new(0, Ernie5ModelGpuParityTests.PtxDirectory());
        using IBackend cpu = new CpuBackend();
        using Tensor input = Random(new TensorShape(2, 4, 31, 45), 2, 3f), weights = Random(new TensorShape(2, 64, 40), 3, 2f);
        foreach (GridSampleCoordinates coordinates in Enum.GetValues<GridSampleCoordinates>())
            foreach (GridSamplePadding padding in Enum.GetValues<GridSamplePadding>())
                foreach (bool weighted in new[] { false, true })
                {
                    using Tensor grid = Random(new TensorShape(2, 64, 40, 2), 4, coordinates == GridSampleCoordinates.Pixels ? 50f : 1.4f);
                    grid.AsSpan<float>()[0] = float.NaN;
                    grid.AsSpan<float>()[3] = 1e30f;
                    GridSampleSpec spec = new(coordinates, padding);
                    using Tensor expected = new(new TensorShape(2, 4, 64, 40), DType.F32), actual = new(expected.Shape, DType.F32);
                    cpu.GridSample2D(expected, input, grid, spec, weighted ? weights : null);
                    cuda.GridSample2D(actual, input, grid, spec, weighted ? weights : null);
                    AssertSameBits(expected, actual, $"{coordinates} {padding} weighted={weighted}");
                }
    }

    private static Tensor Random(TensorShape shape, int seed, float scale)
    {
        Tensor t = new(shape, DType.F32);
        Random random = new(seed);
        foreach (ref float v in t.AsSpan<float>()) v = (random.NextSingle() * 2f - 1f) * scale;
        return t;
    }

    private static void AssertSameBits(Tensor expected, Tensor actual, string label)
    {
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < e.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(e[i]) == BitConverter.SingleToInt32Bits(a[i]), $"{label}: element {i} is {a[i]:R} on CUDA, {e[i]:R} on the host");
    }
}
