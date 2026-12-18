using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>The resize filter the Qwen-VL callers of <see cref="Qwen3VlImageProcessor"/> get: PIL bicubic, as the Hugging Face
/// <c>Qwen2VLImageProcessor</c> they mirror (<c>resample</c> 3, also its default when a checkpoint says nothing). The numbers against the real
/// processor and tower are in <see cref="QwenVlResampleRealWeightsTests"/>.</summary>
public sealed class QwenVlProcessorDefaultsTests
{
    private static Tensor Picture(int height, int width)
    {
        Tensor rgb = new(new TensorShape(3, height, width), DType.F32);
        Span<float> values = rgb.AsSpan<float>();
        uint state = 99;
        for (int i = 0; i < values.Length; i++)
        {
            state = (state * 1664525u) + 1013904223u;
            values[i] = (state >> 24) / 255f;
        }
        return rgb;
    }

    private static float[] Pixels(Qwen3VlImageProcessor processor, Tensor rgb)
    {
        (Tensor pixels, _, _, _) = processor.Preprocess(rgb);
        using (pixels)
        {
            return pixels.AsReadOnlySpan<float>().ToArray();
        }
    }

    [Fact]
    public void TheQwen35TowerResizesWithPilBicubic()
    {
        using Qwen35VisionTower tower = Qwen35VisionTower.Resolve(null, Path.Combine(Fixtures.Qwen4TinyVision, "model"),
            Path.Combine(Fixtures.Qwen4TinyVision, "model", "config.json"), "qwen4")!;
        using Tensor rgb = Picture(300, 410);
        float[] half = [0.5f, 0.5f, 0.5f];
        Qwen3VlImageProcessor bicubic = new(tower.Config, Qwen35VisionTower.MinPixels, Qwen35VisionTower.MaxPixels, imageMean: half, imageStd: half,
            resample: VisionResample.BicubicPil8);
        Qwen3VlImageProcessor bilinear = new(tower.Config, Qwen35VisionTower.MinPixels, Qwen35VisionTower.MaxPixels, imageMean: half, imageStd: half);

        float[] ours = Pixels(tower.Processor, rgb);

        Assert.Equal(Pixels(bicubic, rgb), ours);
        Assert.NotEqual(Pixels(bilinear, rgb), ours);
    }

    [Fact]
    public void TheQwen3VlChatModelResizesWithPilBicubicWhenTheCheckpointSaysNothing()
    {
        using CpuBackend backend = new();
        using Qwen3VlChatModel model = Qwen3VlChatModel.Open(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl"), backend);
        using Tensor rgb = Picture(300, 410);
        float[] half = [0.5f, 0.5f, 0.5f];
        Qwen3VlImageProcessor bicubic = new(model.VisionConfig, 65_536, 16_777_216, imageMean: half, imageStd: half,
            resample: VisionResample.BicubicPil8);

        Assert.Equal(Pixels(bicubic, rgb), Pixels(model.Processor, rgb));
    }

    [Fact]
    public void APictureAlreadyOnTheGridIsTheSameForEveryFilter()
    {
        // Qwen4's tower and Fibo 2.0's editing path hand the processor pictures already resized to the vision grid: no filter runs on them.
        float[] half = [0.5f, 0.5f, 0.5f];
        using Tensor rgb = Picture(256, 384);
        float[][] results = Enum.GetValues<VisionResample>()
            .Select(resample => Pixels(
                new Qwen3VlImageProcessor(Qwen3VlVisionConfig.Qwen3Vl8B, imageMean: half, imageStd: half, resample: resample), rgb))
            .ToArray();

        foreach (float[] other in results)
        {
            Assert.Equal(results[0], other);
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData(3L)]
    public void ThePilBicubicValueAndAnAbsentOneAreBicubic(long? value) =>
        Assert.Equal(VisionResample.BicubicPil8, VisionResampleNames.FromHuggingFace(value));

    [Theory]
    [InlineData(0L)]
    [InlineData(2L)]
    [InlineData(1L)]
    public void AnyOtherFilterIsRefusedByItsNumber(long value)
    {
        InvalidDataException refused = Assert.Throws<InvalidDataException>(() => VisionResampleNames.FromHuggingFace(value));

        Assert.Contains($"resample {value}", refused.Message, StringComparison.Ordinal);
    }

    private static class Fixtures
    {
        internal static readonly string Qwen4TinyVision = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny_vision");
    }
}
