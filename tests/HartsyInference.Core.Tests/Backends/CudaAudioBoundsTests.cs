using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Checks CUDA audio dispatch without loading a driver or materializing the large boundary tensors.</summary>
public sealed class CudaAudioBoundsTests
{
    [Theory]
    [InlineData(nameof(CudaBackend.Sigmoid))]
    [InlineData(nameof(CudaBackend.Elu))]
    [InlineData(nameof(CudaBackend.LeakyRelu))]
    [InlineData(nameof(CudaBackend.Tanh))]
    [InlineData(nameof(CudaBackend.Mish))]
    public void UnaryChecksOutputAndCount(string operation)
    {
        using Tensor input = new(new TensorShape(3, 5), DType.F32);
        using Tensor narrow = new(input.Shape, DType.F16);
        using Tensor shorter = new(new TensorShape(14), DType.F32);
        using Tensor oversized = new(new TensorShape(2, 1 << 30), DType.F32);
        bool half = operation == nameof(CudaBackend.Sigmoid);
        Assert.Equal(15, CudaBackend.ValidateAudioUnary(operation, input, input, half));
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidateAudioUnary(operation, narrow, input, half));
        Assert.Throws<HartsyInferenceException>(() => CudaBackend.ValidateAudioUnary(operation, shorter, input, half));
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaBackend.ValidateAudioUnary(operation, oversized, oversized, half));
        if (half) Assert.Equal(15, CudaBackend.ValidateAudioUnary(operation, narrow, narrow, half));
        else Assert.Throws<NotSupportedException>(() => CudaBackend.ValidateAudioUnary(operation, narrow, narrow, half));
    }

    [Fact]
    public void SigmoidCanFlattenTheBatchButChannelOperationsCannot()
    {
        using Tensor input = new(new TensorShape(1, 23, 2560), DType.F32);
        using Tensor flat = new(new TensorShape(23, 2560), DType.F32);
        using Tensor longer = new(new TensorShape(23, 2561), DType.F32);
        using Tensor alpha = new(new TensorShape(23), DType.F32);
        Assert.Equal(23 * 2560, CudaBackend.ValidateAudioUnary("Sigmoid", flat, input, allowHalf: true));
        Assert.Throws<HartsyInferenceException>(() => CudaBackend.ValidateAudioUnary("Sigmoid", longer, input, allowHalf: true));
        Assert.Throws<HartsyInferenceException>(() => CudaBackend.ValidateAudioChannels("Snake", flat, input, alpha, null, false));
    }

    [Fact]
    public void SnakeNeedsChannelCoefficientsAndPreluAlsoAcceptsAScalar()
    {
        using Tensor x = new(new TensorShape(2, 3, 7), DType.F32);
        using Tensor scalar = new(new TensorShape(1), DType.F32);
        using Tensor alpha = new(new TensorShape(1, 3, 1), DType.F16);
        using Tensor beta = new(new TensorShape(3), DType.BF16);
        using Tensor two = new(new TensorShape(2), DType.F32);
        using Tensor bytes = new(new TensorShape(3), DType.U8);
        CudaBackend.ValidateAudioChannels("Snake", x, x, alpha, beta, false);
        CudaBackend.ValidateAudioChannels("Snake", x, x, alpha, null, false);
        CudaBackend.ValidateAudioChannels("Prelu", x, x, scalar, null, true);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateAudioChannels("Prelu", x, x, two, null, true));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateAudioChannels("Snake", x, x, scalar, null, false));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateAudioChannels("Snake", x, x, alpha, two, false));
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidateAudioChannels("Snake", x, x, bytes, beta, false));
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidateAudioChannels("Snake", x, x, alpha, bytes, false));
    }

    [Fact]
    public void RepeatTimeChecksTheOutputAndSignedProduct()
    {
        using Tensor input = new(new TensorShape(2, 3, 5), DType.F32);
        using Tensor output = new(new TensorShape(2, 3, 15), DType.F32);
        using Tensor narrow = new(output.Shape, DType.F16);
        using Tensor wrong = new(new TensorShape(2, 5, 9), DType.F32);
        CudaBackend.ValidateAudioRepeat(output, input, 3);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateAudioRepeat(wrong, input, 3));
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidateAudioRepeat(narrow, input, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaBackend.ValidateAudioRepeat(output, input, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaBackend.ValidateAudioRepeat(output, input, int.MaxValue));
    }

    [Fact]
    public void AdaInstanceNormRequiresOneIndexModeAndMatchingParameters()
    {
        using Tensor input = new(new TensorShape(2, 3, 7), DType.F32);
        using Tensor broadcast = new(new TensorShape(3), DType.F32);
        using Tensor perBatch = new(new TensorShape(2, 3), DType.F32);
        using Tensor narrow = new(input.Shape, DType.F16);
        using Tensor overflow = new(new TensorShape(65_536, 65_536, 1), DType.F32);
        CudaBackend.ValidateAudioNorm(input, input, broadcast, broadcast);
        CudaBackend.ValidateAudioNorm(input, input, perBatch, perBatch);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateAudioNorm(input, input, perBatch, broadcast));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateAudioNorm(perBatch, perBatch, broadcast, broadcast));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateAudioNorm(overflow, overflow, perBatch, perBatch));
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidateAudioNorm(narrow, input, broadcast, broadcast));
    }
}
