using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Segmentation;
using HartsyInference.Vision.Segmentation.Sam3;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.Segmentation.Sam3;

/// <summary>Offline SAM 3 CPU forwards with a synthetic square and an exact source-coordinate mask.</summary>
[Trait("Category", "Integration")]
public sealed class Sam3RealWeightsTests(ITestOutputHelper output)
{
    private const string Checkpoint = "HARTSY_SAM3_CHECKPOINT";

    [RealWeightsFact(Checkpoint)]
    public void SegmentOnCpu_ProjectsEveryQueryOntoTheSourceImage()
    {
        // A floor below zero keeps even zero-score queries, so a NaN cannot silently disappear into an empty result.
        Sam3Config config = new() { ImageSize = 336, MaskResolution = 96, ScoreThreshold = -1f };
        Assert.Equal(config.NumQueries, SegmentSquare(config));
    }

    [RealWeightsFact(Checkpoint)]
    [Trait("Category", "Slow")]
    public void SegmentOnCpu_DefaultResolutionFindsTheSquare() => SegmentSquare(new Sam3Config());

    private int SegmentSquare(Sam3Config config)
    {
        const int width = 80, height = 64;
        const string prompt = "red square";
        using CpuBackend backend = new();
        using Tensor image = new(new TensorShape(1, 3, height, width), DType.F32);
        Span<float> pixels = image.AsSpan<float>();
        pixels.Fill(1f);
        for (int y = 16; y < 48; y++)
        {
            pixels.Slice(width * height + y * width + 24, 32).Clear();
            pixels.Slice(2 * width * height + y * width + 24, 32).Clear();
        }

        Sam3Pipeline pipeline = Sam3Pipeline.Load(config, Environment.GetEnvironmentVariable(Checkpoint)!);
        TextGroundedPromptResult result;
        using (pipeline)
        {
            result = Assert.Single(pipeline.Segment(backend, image, [prompt]));
        }
        Assert.Throws<ObjectDisposedException>(() => pipeline.Segment(backend, image, [prompt]));

        Assert.Equal(prompt, result.Prompt);
        Assert.Equal(width, result.Width);
        Assert.Equal(height, result.Height);
        Assert.NotEmpty(result.Instances);
        float previous = 1f;
        foreach (TextGroundedInstance instance in result.Instances)
        {
            Assert.True(float.IsFinite(instance.Score));
            Assert.InRange(instance.Score, 0f, previous);
            previous = instance.Score;
            Assert.True(float.IsFinite(instance.X0) && float.IsFinite(instance.X1) && instance.X0 <= instance.X1);
            Assert.True(float.IsFinite(instance.Y0) && float.IsFinite(instance.Y1) && instance.Y0 <= instance.Y1);
            Assert.Equal(width * height, instance.Mask.Length);
            Assert.False(instance.Mask.AsSpan().ContainsAnyExcept((byte)0, (byte)1));
        }
        byte[] mask = result.Instances[0].Mask;
        int intersection = 0, union = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            bool expected = pixels[width * height + i] == 0f;
            if (expected && mask[i] == 1) intersection++;
            if (expected || mask[i] == 1) union++;
        }
        double overlap = (double)intersection / union;
        output.WriteLine($"CPU forward at {config.ImageSize}px, {config.MaskResolution}px mask grid, "
            + $"{result.Instances.Count} results, top score {result.Instances[0].Score:G6}, mask IoU {overlap:G6}.");
        Assert.InRange(overlap, 0.8, 1.0);
        return result.Instances.Count;
    }
}
