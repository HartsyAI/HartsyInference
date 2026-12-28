using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Check device restrictions without a checkpoint or a GPU. A load reaching the missing file is a failure.</summary>
public sealed class PrimaryModelAdmissionTests
{
    private static readonly ModelSpec Vision = new() { Requested = "clip", Modality = Modality.Vision };
    private static readonly ModelSpec Embedding = new() { Requested = "empty", Modality = Modality.Embedding };
    private static readonly ImageData Pixel = new() { Width = 1, Height = 1, Rgb = [1, 2, 3] };

    private static Task Execute(InferenceEngine engine, Modality modality, MemoryPolicy memory)
    {
        if (modality == Modality.Embedding)
            return engine.Embeddings.GenerateAsync(Embedding, new EmbeddingRequest { Input = ["a"], Memory = memory });
        return engine.Vision.RunAsync(Vision, new VisionRequest { Image = Pixel, Mode = VisionMode.Embed, Memory = memory });
    }

    [Theory]
    [InlineData(Modality.Vision)]
    [InlineData(Modality.Embedding)]
    public async Task PreviewAndLoadRejectDisabledCpuBeforeReadingWeights(Modality modality)
    {
        using InferenceEngine engine = new("cpu");
        MemoryPolicy policy = new() { CpuCompute = "off" };
        MemoryEstimateRequest estimate = new(1, 1) { Memory = policy };
        ArgumentException preview = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.MemoryEstimation.AssessAsync(modality == Modality.Vision ? Vision : Embedding, estimate));
        ArgumentException load = await Assert.ThrowsAsync<ArgumentException>(() => Execute(engine, modality, policy));
        Assert.Contains("CPU execution is disabled", load.Message);
        Assert.Equal(preview.Message, load.Message);
    }

    [Theory]
    [InlineData(Modality.Vision)]
    [InlineData(Modality.Embedding)]
    public async Task NarrowerDeviceListCannotRedirectAServiceToAnUnlistedPrimary(Modality modality)
    {
        using InferenceEngine engine = new("cuda:0", new EngineOptions { Memory = new() { Devices = ["cuda:0", "cuda:1"] } });
        ArgumentException excluded = await Assert.ThrowsAsync<ArgumentException>(() =>
            Execute(engine, modality, new MemoryPolicy { Devices = ["cuda:1"] }));
        Assert.Contains("outside the allowed GPU list", excluded.Message);
        ArgumentException widened = await Assert.ThrowsAsync<ArgumentException>(() =>
            Execute(engine, modality, new MemoryPolicy { Devices = ["cuda:2"] }));
        Assert.Contains("server", widened.Message);
    }

    [Theory]
    [InlineData(Modality.Vision)]
    [InlineData(Modality.Embedding)]
    public async Task BareCudaRejectsAnExcludedDeviceZeroBeforeOpeningTheBackend(Modality modality)
    {
        using InferenceEngine engine = new("cuda");
        MemoryPolicy policy = new() { Devices = ["cuda:1"] };
        ArgumentException preview = await Assert.ThrowsAsync<ArgumentException>(() => engine.MemoryEstimation.AssessAsync(
            modality == Modality.Vision ? Vision : Embedding, new MemoryEstimateRequest(1, 1) { Memory = policy }));
        ArgumentException denied = await Assert.ThrowsAsync<ArgumentException>(() => Execute(engine, modality, policy));
        Assert.Contains("cuda:0", denied.Message);
        Assert.Equal(preview.Message, denied.Message);
    }

    [Theory]
    [InlineData(Modality.Vision)]
    [InlineData(Modality.Embedding)]
    public async Task UnprofiledHostCapReturnsUnknownAndStopsExecution(Modality modality)
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { RamLimit = "1GiB" } });
        MemoryPolicy policy = new() { CpuFallback = "off" };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(modality == Modality.Vision ? Vision : Embedding,
            new MemoryEstimateRequest(1, 1) { Memory = policy });
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Null(fit.Estimate);
        NotSupportedException blocked = await Assert.ThrowsAsync<NotSupportedException>(() => Execute(engine, modality, policy));
        Assert.Equal(fit.Reason, blocked.Message);
    }

    [Theory]
    [InlineData(Modality.Vision, "vulkan:3")]
    [InlineData(Modality.Embedding, "cuda:1")]
    public async Task UnknownGpuPeakStopsAnExplicitBudgetBeforeDeviceCreation(Modality modality, string device)
    {
        using InferenceEngine engine = new(device);
        NotSupportedException blocked = await Assert.ThrowsAsync<NotSupportedException>(() =>
            Execute(engine, modality, new MemoryPolicy { VramLimit = "1GiB" }));
        Assert.Contains("VRAM limits", blocked.Message);
    }

    [Theory]
    [InlineData("open-vision-banana-4b", VisionMode.Depth)]
    [InlineData("rmbg3", VisionMode.Matting)]
    public async Task GenerativeVisionRetainsTheRequestPolicyWhenBuildingTheImageRequest(string id, VisionMode mode)
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { Devices = ["cuda:0"] } });
        ModelSpec spec = Vision with { Requested = id, Catalog = ModelCatalog.Find(id) };
        ImageData image = new() { Rgb = new byte[16 * 16 * 3], Width = 16, Height = 16 };
        VisionRequest request = new() { Image = image, Mode = mode, Memory = new() { Devices = ["cuda:1"] } };
        ArgumentException denied = await Assert.ThrowsAsync<ArgumentException>(() => engine.Vision.RunAsync(spec, request));
        Assert.Contains("outside the server", denied.Message);
    }

    [Theory]
    [InlineData("open-vision-banana-4b")]
    [InlineData("rmbg3")]
    public void ImageBackedVisionPreviewUsesTheGeneratedGridAndPreservesLimits(string id)
    {
        ImageData source = new() { Width = 79, Height = 41, Rgb = new byte[79 * 41 * 3] };
        ModelSpec vision = Vision with { Requested = id, Catalog = ModelCatalog.Find(id) };
        MemoryEstimateRequest input = new(source.Width, source.Height) { Memory = new() { VramLimit = "1GiB" } };
        (ModelSpec spec, MemoryEstimateRequest preview) = MemoryEstimationService.ResolveVision(vision, input);
        Assert.Equal(Modality.Image, spec.Modality);
        Assert.Same(input.Memory, preview.Memory);
        if (id == "rmbg3")
        {
            Assert.Equal(Fibo2EditImages.TrainedSize(source.Width, source.Height), (preview.Width, preview.Height));
        }
        else
        {
            ImageRequest generation = OvbPerception.Request("depth", source, 0);
            Assert.Equal((64, 32), (preview.Width, preview.Height));
            Assert.Equal(preview.Width, generation.Width);
            Assert.Equal(preview.Height, generation.Height);
        }
        Assert.Throws<ArgumentException>(() => MemoryEstimationService.ResolveVision(vision, input with { Batch = 2 }));
    }

    [Fact]
    public async Task BothBatchEntryPointsCheckPolicyBeforeOpeningTheStream()
    {
        using InferenceEngine engine = new("cpu");
        VisionBatchRequest views = new()
        {
            Images = [Pixel, Pixel], Mode = VisionMode.MetricDepth, Kind = VisionSequenceKind.Views,
            Memory = new MemoryPolicy { CpuCompute = "off" },
        };
        ArgumentException rejected = await Assert.ThrowsAsync<ArgumentException>(() => engine.Vision.RunViewsAsync(Vision, views));
        VisionBatchRequest frames = views with { Kind = VisionSequenceKind.Frames, Fps = 24 };
        ArgumentException stream = Assert.Throws<ArgumentException>(() => engine.Vision.RunFramesAsync(Vision, frames));
        Assert.Contains("CPU execution is disabled", stream.Message);
        Assert.Equal(rejected.Message, stream.Message);
    }
}
