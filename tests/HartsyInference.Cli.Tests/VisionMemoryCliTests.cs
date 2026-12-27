using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Engine;
using Xunit;

namespace HartsyInference.Cli.Tests;

public sealed class VisionMemoryCliTests
{
    [Fact]
    public void Dinov3IsAnImageEncoderIncludingWhenNamedByPath()
    {
        Assert.Equal("embed", VisionCommand.InferMode("dinov3-vitl16"));
        Assert.Equal("embed", VisionCommand.InferMode("Vision/Dinov3/model.safetensors"));
        Assert.Equal("detect", VisionCommand.InferMode("grounding-dino"));
    }

    [Fact]
    public void VisionAndPreviewPassTheSamePolicyToTheEngine()
    {
        Assert.Null(new VisionCommand.Settings().Policy());
        VisionCommand.Settings vision = new()
        {
            Devices = "cuda:0,cuda:1", PrimaryDevice = "cuda:1", CpuCompute = "off", CpuFallback = "off",
        };
        MemoryPlanCommand.Settings plan = new()
        {
            Modality = Modality.Vision, Width = 32, Height = 32,
            Devices = vision.Devices, PrimaryDevice = vision.PrimaryDevice,
            CpuCompute = vision.CpuCompute, CpuFallback = vision.CpuFallback,
        };
        Assert.Equal(JsonSerializer.Serialize(vision.Policy()), JsonSerializer.Serialize(plan.Estimate().Memory));
    }

    [Fact]
    public void EmbeddingPreviewHasNoImageOrTextDefaults()
    {
        MemoryPlanCommand.Settings plan = new() { Modality = Modality.Embedding, CpuFallback = "off" };
        Assert.Null(plan.Estimate().Text);
        Assert.Equal("off", plan.Estimate().Memory!.CpuFallback);
    }
}
