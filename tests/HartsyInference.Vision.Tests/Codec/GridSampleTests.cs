using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Tests.Codec;

/// <summary><see cref="IBackend.GridSample2D"/> against torch 2.6 <c>F.grid_sample(mode="bilinear")</c> on a 2-channel 4×5 input sampled at 5×6
/// positions, some of them outside: input <c>(x, y)</c> = <c>((7x + 5y) % 11) / 4 − 1</c> and <c>((3x + 13y) % 17) / 8 − 1</c>, grid <c>(i, j)</c> =
/// <c>(−1.3 + 0.45i + 0.1j, −1.2 + 0.5j + 0.07i)</c>.</summary>
public sealed class GridSampleTests
{
    private const int Width = 5, Height = 4, OutWidth = 6, OutHeight = 5;

    [Theory]
    [InlineData(GridSampleCoordinates.AlignCorners, GridSamplePadding.Zeros, new double[]
    {
        -0.28, -0.3823751, 0.5005, -0.06037517, 1.32, 0.2625, -0.2624999, -0.194375, 0.086, 0.600125, -0.005000144, -0.86625, 0.4,
        -0.06874997, 0.136, 0.435625, 0.3750001, -0.06562506, 1.4375, 0.5174999, -0.1879999, 0.5461252, 0.7055, 0.4218749,
        0.2500002, -0.5861251, 0.6375001, -0.1477501, 1.012, 0.3487502, -0.28, -0.7144375, -0.5005001, -0.22, 0.06500001,
        0.3500001, -0.1612499, 0.08937502, 0.03650001, -0.52, -0.235, 0.01125002, 0.42, 0.735, 0.26775, -0.2728125, -0.535,
        -0.2537499, 0.15, 0.435, 0.7199999, -0.0883127, -0.5205, -0.36875, -0.1499999, 0.135, 0.42, 0.7018126, -0.572, -0.2325001,
    })]
    [InlineData(GridSampleCoordinates.HalfPixel, GridSamplePadding.Zeros, new double[]
    {
        0, -0.21, 0.2850001, -0.01625, 0.8249999, 0.25, 0, -0.5637499, 0.19125, 0.52, 0.009999871, -0.2625, 0.09374999, 0.175,
        0.0775, 0.48875, 0.07500011, -7.450581e-09, 0.6750001, 0.515, -0.03624994, 0.4300001, 1.075, 0, 0, -0.665, 0.4649999,
        -0.015, 0.3825002, 0, 0, -0.21, -0.2375001, -0.105625, 0.144375, 0.25, 0, -0.5631249, -0.115625, -0.369375, -0.01750004,
        0.03750001, 0.14375, 0.6456251, 0.33875, -0.36125, -0.42375, -0.05, 0.03750002, 0.239375, 0.5912499, 0.050625, -0.8299999,
        0, -0.253125, -0.035625, 0.2325, 0.255, -0.2550001, 0,
    })]
    [InlineData(GridSampleCoordinates.AlignCorners, GridSamplePadding.Border, new double[]
    {
        -1, -0.4750001, 0.55, -0.06037517, 1.32, 0.2625, -0.4374999, -0.194375, 0.086, 0.600125, -0.005000144, -0.9625, 0.5000001,
        -0.06874997, 0.136, 0.435625, 0.3750001, -0.09375012, 1.4375, 0.5174999, -0.1879999, 0.5461252, 0.7055, 0.8437499,
        0.2500002, -0.5861251, 0.6375001, -0.1500001, 1.15, 1.5, -1, -0.8875, -0.55, -0.22, 0.06500001, 0.3500001, -0.26875,
        0.08937502, 0.03650001, -0.52, -0.235, 0.01250002, 0.525, 0.735, 0.26775, -0.2728125, -0.535, -0.3625, 0.15, 0.435,
        0.7199999, -0.0883127, -0.5205, -0.7375, -0.1499999, 0.135, 0.42, 0.7125, -0.6499999, -1,
    })]
    [InlineData(GridSampleCoordinates.HalfPixel, GridSamplePadding.Border, new double[]
    {
        -1, -1, 0.75, -0.03125, 1.25, 0.5, -0.875, -0.5637499, 0.19125, 0.52, 0.009999871, -0.6999999, 0.375, 0.175, 0.0775,
        0.48875, 0.07500011, -5.960464e-08, 1.35, 0.515, -0.03624994, 0.4300001, 1.075, 1.25, 0, -0.875, 0.75, -0.03125, 1.5, 1.5,
        -1, -1, -0.625, -0.203125, 0.21875, 0.5, -0.8375, -0.5631249, -0.115625, -0.369375, -0.01750004, 0.1, 0.575, 0.6456251,
        0.33875, -0.36125, -0.42375, -0.4, 0.07500005, 0.239375, 0.5912499, 0.050625, -0.8299999, -0.9, -0.375, -0.046875, 0.375,
        0.53125, -1, -1,
    })]
    public void MatchesTorch(GridSampleCoordinates coordinates, GridSamplePadding padding, double[] expected)
    {
        using IBackend backend = new CpuBackend();
        using Tensor input = Input(), grid = Grid(), output = new(new TensorShape(1, 2, OutHeight, OutWidth), DType.F32);

        backend.GridSample2D(output, input, grid, new GridSampleSpec(coordinates, padding));

        ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 2e-6);
    }

    [Fact]
    public void PixelCoordinatesAndWeights_ReadTheSamePositionsScaled()
    {
        using IBackend backend = new CpuBackend();
        using Tensor input = Input(), normalized = Grid(), pixels = Grid(), weights = new(new TensorShape(1, OutHeight, OutWidth), DType.F32);
        Span<float> xy = pixels.AsSpan<float>(), w = weights.AsSpan<float>();
        for (int i = 0; i < xy.Length; i += 2)
        {
            xy[i] = (xy[i] + 1f) * 0.5f * (Width - 1);
            xy[i + 1] = (xy[i + 1] + 1f) * 0.5f * (Height - 1);
            w[i / 2] = 0.25f * (i / 2) - 2f;
        }
        using Tensor expected = new(new TensorShape(1, 2, OutHeight, OutWidth), DType.F32), actual = new(expected.Shape, DType.F32);

        backend.GridSample2D(expected, input, normalized, new GridSampleSpec(GridSampleCoordinates.AlignCorners, GridSamplePadding.Zeros));
        backend.GridSample2D(actual, input, pixels, new GridSampleSpec(GridSampleCoordinates.Pixels, GridSamplePadding.Zeros), weights);

        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < e.Length; i++) Assert.Equal(e[i] * w[i % w.Length], a[i]);
    }

    private static Tensor Input()
    {
        Tensor input = new(new TensorShape(1, 2, Height, Width), DType.F32);
        Span<float> v = input.AsSpan<float>();
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                v[y * Width + x] = (x * 7 + y * 5) % 11 / 4f - 1f;
                v[(Height + y) * Width + x] = (x * 3 + y * 13) % 17 / 8f - 1f;
            }
        return input;
    }

    private static Tensor Grid()
    {
        Tensor grid = new(new TensorShape(1, OutHeight, OutWidth, 2), DType.F32);
        Span<float> v = grid.AsSpan<float>();
        for (int j = 0; j < OutHeight; j++)
            for (int i = 0; i < OutWidth; i++)
            {
                v[(j * OutWidth + i) * 2] = (float)(-1.3 + 0.45 * i + 0.1 * j);
                v[(j * OutWidth + i) * 2 + 1] = (float)(-1.2 + 0.5 * j + 0.07 * i);
            }
        return grid;
    }
}
