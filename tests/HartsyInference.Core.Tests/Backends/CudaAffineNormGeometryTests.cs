using HartsyInference.Core.Backends.Norm;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class CudaAffineNormGeometryTests
{
    [Fact]
    public void OnlySignedBlockStrideRowsNeedTheLastIncrementToFit()
    {
        const int lastSafe = int.MaxValue - 255;
        foreach (NormKind kind in new[] { NormKind.LayerNorm, NormKind.RmsNorm, NormKind.L2Norm })
        {
            CudaKernels.ValidateNormModulateWidth(kind, NormAxis.LastDim, lastSafe);
            Assert.Throws<ArgumentOutOfRangeException>("width", () =>
                CudaKernels.ValidateNormModulateWidth(kind, NormAxis.LastDim, lastSafe + 1));
            CudaKernels.ValidateNormModulateWidth(kind, NormAxis.Channel, int.MaxValue);
        }
        CudaKernels.ValidateNormModulateWidth(NormKind.None, NormAxis.LastDim, int.MaxValue);

        // Only inspect metadata. The ordinary F32 kernel uses unsigned loop indices.
        using Tensor x = new(new TensorShape(1, lastSafe + 1), DType.F32);
        using Tensor y = new(x.Shape, DType.F16);
        CudaBackend.AffineNormGeometry(x, x, x, x, null);
        Assert.Throws<ArgumentOutOfRangeException>("width", () => CudaBackend.AffineNormGeometry(y, x, x, x, null));
        Assert.True(x.HostStorageNeverMaterialized);
        Assert.True(y.HostStorageNeverMaterialized);
    }

    [Fact]
    public void RequireBoundDequantizersAndRejectExternalScaleTensors()
    {
        using Tensor x = new(new TensorShape(1, 32), DType.F32);
        using Tensor q = new(new TensorShape(32), DType.Q4_0);
        using Tensor missing = new(q.Shape, DType.Q4_1);
        using Tensor fp8 = new(q.Shape, DType.F8E4M3);
        using Tensor scale = new(new TensorShape(1), DType.U8);
        DType[] bound = [DType.Q4_0];
        CudaBackend.AffineNormGeometry(x, x, q, fp8, null, bound);
        Assert.Throws<NotSupportedException>(() => CudaBackend.AffineNormGeometry(x, x, missing, q, null, bound));
        Assert.Throws<NotSupportedException>(() => CudaBackend.AffineNormGeometry(x, x, q, q, null, []));
        fp8.QuantInfo = new QuantWeightInfo { Format = "mxfp8", BlockScale = scale };
        Assert.Throws<NotSupportedException>(() => CudaBackend.AffineNormGeometry(x, x, q, fp8, 1, bound));
        Assert.True(fp8.HostStorageNeverMaterialized);
    }

    [Fact]
    public void PreserveFusedLayerNormAndUseTheKernelStorageForOtherPairs()
    {
        DType[] types = [DType.F32, DType.F16, DType.BF16];
        using Tensor affine = new(new TensorShape(8), DType.F32);
        foreach (DType source in types)
        foreach (DType target in types)
        {
            using Tensor input = new(new TensorShape([2, 8, 3, 5, 8]), source);
            using Tensor output = new(new TensorShape(input.ElementCount), target);
            DType layerType = source == DType.F32 && target == DType.F16 ? DType.F16 : source;
            Assert.Equal((2, 8, 120, source), CudaBackend.AffineNormGeometry(output, input, affine, affine, 4));
            Assert.Equal((240, 8, 1, layerType), CudaBackend.AffineNormGeometry(output, input, affine, affine, null));
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData(2)]
    public void RejectShortBuffersAndUnsupportedStorageBeforeUploads(int? groups)
    {
        using Tensor x = new(new TensorShape(2, 4, 4), DType.F16);
        using Tensor a = new(new TensorShape(4), DType.BF16);
        using Tensor shortArg = new(new TensorShape(3), DType.F32);
        using Tensor invalid = new(x.Shape, DType.I32);
        using Tensor fp8 = new(a.Shape, DType.F8E4M3);
        Assert.Throws<ArgumentException>(() => CudaBackend.AffineNormGeometry(shortArg, x, a, a, groups));
        Assert.Throws<ArgumentException>(() => CudaBackend.AffineNormGeometry(x, x, shortArg, a, groups));
        Assert.Throws<ArgumentException>(() => CudaBackend.AffineNormGeometry(x, x, a, shortArg, groups));
        Assert.Throws<NotSupportedException>(() => CudaBackend.AffineNormGeometry(invalid, x, a, a, groups));
        Assert.Throws<NotSupportedException>(() => CudaBackend.AffineNormGeometry(x, invalid, a, a, groups));
        CudaBackend.AffineNormGeometry(x, x, fp8, fp8, groups);
        fp8.Fp8ScaleFactor = 2f;
        Assert.Throws<NotSupportedException>(() => CudaBackend.AffineNormGeometry(x, x, fp8, a, groups));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(3)]
    [InlineData(5)]
    public void GroupCountMustDivideChannels(int groups)
    {
        using Tensor input = new(new TensorShape(2, 4), DType.F32);
        using Tensor affine = new(new TensorShape(4), DType.F32);
        Assert.Throws<ArgumentException>(() => CudaBackend.AffineNormGeometry(input, input, affine, affine, groups));
    }

    [Fact]
    public void RejectMissingAndUnrepresentableDimensions()
    {
        using Tensor affine = new(new TensorShape(1), DType.F32);
        foreach (TensorShape shape in new TensorShape[] { new([]), new(1, 0), new(2, -1, -1), new(65536, 65536, 1),
            new(1L << 32, 1L << 32, 1), new(1, (long)int.MaxValue + 1) })
        {
            using Tensor input = new(shape, DType.F32);
            Assert.Throws<ArgumentException>(() => CudaBackend.AffineNormGeometry(input, input, affine, affine, 1));
            Assert.Throws<ArgumentException>(() => CudaBackend.AffineNormGeometry(input, input, affine, affine, null));
        }
    }
}
