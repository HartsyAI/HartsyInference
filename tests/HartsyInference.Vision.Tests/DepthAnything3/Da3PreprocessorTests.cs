using HartsyInference.Core.Tensors;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>Depth Anything 3's input sizes and normalisation (upstream <c>upper_bound_resize</c>); the OpenCV resampling itself is not compared with upstream.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class Da3PreprocessorTests
{
    [Theory]
    [InlineData(1920, 1080, 504, 280)]
    [InlineData(1080, 1920, 280, 504)]
    [InlineData(500, 500, 504, 504)]
    [InlineData(378, 280, 504, 378)]   // 378 → 504 on the long side, 280 → 373.33 → 373, whose nearest multiple of 14 is 378
    public void ComputeSize_FollowsUpperBoundResize(int width, int height, int expectedWidth, int expectedHeight) =>
        Assert.Equal((expectedWidth, expectedHeight), new Da3Preprocessor().ComputeSize(width, height));

    [Fact]
    public void Preprocess_NormalizesWithImageNetStatistics_AndCropsViewsToTheSmallest()
    {
        Da3Preprocessor preprocessor = new(processRes: 28);
        byte[] white = Enumerable.Repeat((byte)255, 28 * 28 * 3).ToArray();
        byte[] black = Enumerable.Repeat((byte)0, 28 * 14 * 3).ToArray();

        using Tensor pixels = preprocessor.Preprocess([(white, 28, 28), (black, 28, 14)]);

        Assert.Equal(new TensorShape(2, 3, 14, 28), pixels.Shape);
        ReadOnlySpan<float> values = pixels.AsReadOnlySpan<float>();
        Assert.Equal((1f - 0.485f) / 0.229f, values[0], 4);                       // the first view, red channel
        Assert.Equal((0f - 0.485f) / 0.229f, values[3 * 14 * 28], 4);             // the second view, red channel
    }

    [Fact]
    public void AnImageAtTheProcessResolution_PassesThroughUnresized()
    {
        byte[] rgb = [.. Enumerable.Range(0, 14 * 14 * 3).Select(i => (byte)(i % 251))];

        using Tensor pixels = new Da3Preprocessor(processRes: 14).Preprocess([(rgb, 14, 14)]);

        Assert.Equal((rgb[0] / 255f - 0.485f) / 0.229f, pixels.AsReadOnlySpan<float>()[0], 5);
        Assert.Equal((rgb[1] / 255f - 0.456f) / 0.224f, pixels.AsReadOnlySpan<float>()[14 * 14], 5);
    }
}
