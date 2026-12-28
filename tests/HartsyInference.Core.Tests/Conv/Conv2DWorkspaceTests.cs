using HartsyInference.Core.Backends.Cpu.Kernels;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Conv;

/// <summary>Bounded CPU convolution scratch and per-column numerical parity without allocating a full-size image.</summary>
[Collection("ConvScratch")]
public sealed class Conv2DWorkspaceTests
{
    [Fact]
    public void IdolFirstResidualBoundsScratchWithoutAllocatingTheFullMatrix()
    {
        const long rows = 128 * 3 * 3, columns = 1024 * 1024;
        Assert.Equal(4_831_838_208L, Conv2DKernels.ScratchBytes(rows, columns, long.MaxValue));
        Assert.Equal(268_369_920L, Conv2DKernels.ScratchBytes(rows, columns));
    }

    [Theory]
    [InlineData(17, 1, 17)]
    [InlineData(99, 1, 32)]
    [InlineData(99, 63, 32)]
    [InlineData(99, 65, 64)]
    [InlineData(99, 98, 96)]
    [InlineData(99, 99, 99)]
    [InlineData(99, 100, 99)]
    public void ScratchUsesWholeGemmTilesUnlessTheEntireMatrixFits(int columns, int allowance, int expected)
    {
        const long columnBytes = 45 * sizeof(float);
        Assert.Equal(expected * columnBytes, Conv2DKernels.ScratchBytes(45, columns, allowance * columnBytes));
    }

    [Fact]
    public void ScratchRejectsInvalidExtentsAndOverflow()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Conv2DKernels.ScratchBytes(0, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => Conv2DKernels.ScratchBytes(4, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => Conv2DKernels.ScratchBytes(4, 4, 0));
        Assert.Throws<OverflowException>(() => Conv2DKernels.ScratchBytes(long.MaxValue, 1));
        Assert.Throws<OverflowException>(() => Conv2DKernels.ScratchBytes(long.MaxValue / sizeof(float), 32, 1));
    }

    [Theory]
    // A 32-column boundary falls inside an 11-pixel row. The last tile has 13 columns.
    [InlineData(7, 11, 3, 3, 1, 1, 1, 1, true, 1)]
    // Rectangular kernel, asymmetric stride and padding, and a partial second 64-column window.
    [InlineData(16, 29, 2, 5, 2, 3, 1, 2, false, 67)]
    [InlineData(8, 12, 3, 5, 1, 1, 1, 0, true, 32)]
    [InlineData(3, 5, 3, 3, 1, 1, 1, 1, false, 1)]
    [InlineData(2, 101, 3, 3, 1, 1, 1, 1, true, 32)]
    // Only the first pointwise convolution can skip im2col.
    [InlineData(7, 11, 1, 1, 1, 1, 0, 0, true, 1)]
    [InlineData(13, 17, 1, 1, 2, 2, 0, 1, false, 1)]
    public void WindowedConvolutionMatchesSingleMatrixBitsAndDirectF32Convolution(
        int height, int width, int kh, int kw, int strideH, int strideW, int padH, int padW, bool useBias, int allowance)
    {
        const int batch = 2, channels = 5, filters = 35;
        int outH = (height + 2 * padH - kh) / strideH + 1;
        int outW = (width + 2 * padW - kw) / strideW + 1;
        using Tensor input = new(new TensorShape(batch, channels, height, width), DType.F32);
        using Tensor weight = new(new TensorShape(filters, channels, kh, kw), DType.F32);
        using Tensor? bias = useBias ? new Tensor(new TensorShape(filters), DType.F32) : null;
        using Tensor whole = new(new TensorShape(batch, filters, outH, outW), DType.F32);
        using Tensor windowed = new(whole.Shape, DType.F32);
        Random random = new(2049);
        Fill(input, random);
        Fill(weight, random);
        if (bias is not null) Fill(bias, random);
        whole.AsSpan<float>().Fill(-23f);
        windowed.AsSpan<float>().Fill(17f);

        Conv2DKernels.Conv2D(whole, input, weight, bias, strideH, strideW, padH, padW);
        long rows = channels * kh * kw;
        long budget = allowance * rows * sizeof(float);
        ScratchProbe probe = new();
        TensorLifetimeProbe? previous = Tensor.LifetimeProbe;
        Tensor.LifetimeProbe = probe;
        try
        {
            Conv2DKernels.Conv2DWindowed(windowed, input, weight, bias, strideH, strideW, padH, padW, budget);
        }
        finally
        {
            Tensor.LifetimeProbe = previous;
        }

        bool direct = kh == 1 && kw == 1 && strideH == 1 && strideW == 1 && padH == 0 && padW == 0;
        Assert.Equal(direct ? 0 : Conv2DKernels.ScratchBytes(rows, outH * outW, budget), probe.Peak);
        ReadOnlySpan<float> expected = whole.AsReadOnlySpan<float>();
        ReadOnlySpan<float> actual = windowed.AsReadOnlySpan<float>();
        ReadOnlySpan<float> x = input.AsReadOnlySpan<float>();
        ReadOnlySpan<float> w = weight.AsReadOnlySpan<float>();
        for (int n = 0; n < batch; n++)
        for (int f = 0; f < filters; f++)
        for (int oy = 0; oy < outH; oy++)
        for (int ox = 0; ox < outW; ox++)
        {
            float sum = 0;
            for (int c = 0; c < channels; c++)
            for (int ky = 0; ky < kh; ky++)
            for (int kx = 0; kx < kw; kx++)
            {
                int iy = oy * strideH - padH + ky, ix = ox * strideW - padW + kx;
                if ((uint)iy >= (uint)height || (uint)ix >= (uint)width) continue;
                sum += x[((n * channels + c) * height + iy) * width + ix] * w[((f * channels + c) * kh + ky) * kw + kx];
            }
            if (bias is not null) sum += bias.AsReadOnlySpan<float>()[f];
            int i = ((n * filters + f) * outH + oy) * outW + ox;
            Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
            // A scalar multiply/add can round twice where the SIMD path uses FMA (at most 75 taps).
            Assert.InRange(MathF.Abs(actual[i] - sum), 0f, 1e-5f);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void InputMayShareBackingWithALaterOutputWindow(int kernel)
    {
        using Tensor input = new(new TensorShape(2, 3, 7, 11), DType.F32);
        using Tensor weight = new(new TensorShape(3, 3, kernel, kernel), DType.F32);
        using Tensor reference = new(input.Shape, DType.F32);
        Random random = new(316);
        Fill(input, random);
        Fill(weight, random);
        int pad = kernel / 2;
        Conv2DKernels.Conv2D(reference, input, weight, null, 1, 1, pad, pad);
        using Tensor alias = input.Reshape(input.Shape);
        Conv2DKernels.Conv2DWindowed(alias, input, weight, null, 1, 1, pad, pad, 1);
        Assert.True(reference.AsReadOnlySpan<float>().SequenceEqual(alias.AsReadOnlySpan<float>()));
    }

    private static void Fill(Tensor tensor, Random random)
    {
        foreach (ref float value in tensor.AsSpan<float>()) value = random.NextSingle() - 0.5f;
    }

    private sealed class ScratchProbe : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        internal long Peak { get; private set; }
        public override void OnCreated(Tensor tensor) { }
        public override void OnMaterializing(Tensor tensor) { }
        public override void OnDisposed(Tensor tensor, bool alreadyDisposed) { }
        public override void OnCpuScratch(long bytes)
        {
            if (_thread == Environment.CurrentManagedThreadId) Peak = Math.Max(Peak, bytes);
        }
    }
}
