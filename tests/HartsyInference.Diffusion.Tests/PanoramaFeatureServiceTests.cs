using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Vision.Dinov2;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class PanoramaFeatureServiceTests
{
    [Theory]
    [InlineData(0, 0)]
    [InlineData(8, 8)]
    [InlineData(-8, 24)]
    [InlineData(33, 1)]
    [InlineData(int.MinValue, 0)]
    [InlineData(int.MaxValue, 31)]
    public void Align_RotatesWholePatchesWithinEachLatitude(int firstColumn, int expected)
    {
        float[] source = new float[16 * 32 * 1024];
        float[] aligned = new float[source.Length];
        for (int i = 0; i < source.Length; i++) source[i] = i + 1;

        PanoramaFeatureService.Align(source, aligned, firstColumn);

        for (int row = 0; row < 16; row++)
        for (int col = 0; col < 32; col++)
        {
            int original = (row * 32 + col) * 1024;
            int destination = (row * 32 + (col + expected) % 32) * 1024;
            Assert.True(source.AsSpan(original, 1024).SequenceEqual(aligned.AsSpan(destination, 1024)));
        }
    }

    [Fact]
    public void Validate_RequiresNativeRgbGridAndExactDescriptorCount()
    {
        ImageData image = new() { Width = 512, Height = 256, Rgb = new byte[512 * 256 * 3] };
        const int count = 16 * 32 * 1024;
        PanoramaFeatureService.Validate(image, count);
        Assert.Throws<ArgumentException>(() => PanoramaFeatureService.Validate(image with { Width = 256, Height = 512 }, count));
        Assert.Throws<ArgumentException>(() => PanoramaFeatureService.Validate(image with { Rgb = [] }, count));
        Assert.Throws<ArgumentException>(() => PanoramaFeatureService.Validate(image, count - 1));
        Assert.Throws<ArgumentException>(() => PanoramaFeatureService.Validate(image, count + 1));
    }

    [Fact]
    public void Normalize_PreservesLongitudeAndSplitsChannels()
    {
        using Tensor pixels = Dinov2ImagePreprocessor.Normalize([255, 64, 0, 0, 32, 255], 2, 1);
        ReadOnlySpan<float> actual = pixels.AsReadOnlySpan<float>();
        Assert.Equal(6, actual.Length);
        Assert.Equal((1f - 0.485f) / 0.229f, actual[0]);
        Assert.Equal(-0.485f / 0.229f, actual[1]);
        Assert.Equal((64f / 255f - 0.456f) / 0.224f, actual[2]);
        Assert.Equal((32f / 255f - 0.456f) / 0.224f, actual[3]);
        Assert.Equal(-0.406f / 0.225f, actual[4]);
        Assert.Equal((1f - 0.406f) / 0.225f, actual[5]);
    }

    [Fact]
    public void MissingCheckpoint_LeavesTheBackendUsable()
    {
        using CpuBackend backend = new();
        Assert.Throws<FileNotFoundException>(() => new PanoramaFeatureService(backend, "missing-360-jepa.pth"));
        ((HartsyInference.Core.Backends.IBackend)backend).Sync();
    }
}
