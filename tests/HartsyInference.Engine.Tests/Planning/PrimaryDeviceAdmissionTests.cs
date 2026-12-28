using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>The primary must be permitted before service planning, VRAM scopes or model loads open a backend.</summary>
public sealed class PrimaryDeviceAdmissionTests
{
    private const string Denied = "cuda:61330";
    private static readonly MemoryPolicy Restricted = new() { Devices = ["cuda:61331"], Mode = "gpu" };
    private static readonly ModelSpec Image = new() { Requested = "sd15", Modality = Modality.Image, LocalPath = "unused" };
    private static readonly ModelSpec Video = new() { Requested = "wan-22-5b", Modality = Modality.Video, LocalPath = "unused" };
    private static readonly ModelSpec Dino = new() { Requested = "dinov3-vitl16", Modality = Modality.Vision };
    private static readonly ModelSpec Encoder = new() { Requested = "unused", Modality = Modality.Embedding };

    [Theory]
    [InlineData(Modality.Image)]
    [InlineData(Modality.Video)]
    [InlineData(Modality.Vision)]
    [InlineData(Modality.Embedding)]
    [InlineData(Modality.Mesh)]
    public async Task PreviewChecksPolicyBeforeTheLazyPrimary(Modality modality)
    {
        using InferenceEngine engine = new(Denied);
        ModelSpec spec = modality == Modality.Vision ? Dino : Image with { Modality = modality };
        await Refused(() => engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(32, 32) { Memory = Restricted }));
    }

    [Fact]
    public async Task GenerationAndStreamingCheckPolicyBeforeCapabilityProbesAndVramScopes()
    {
        using InferenceEngine engine = new(Denied);
        ImageRequest image = new() { Prompt = "test", Memory = Restricted };
        VideoRequest video = new() { Prompt = "test", Memory = Restricted };
        await Refused(() => engine.Images.GenerateAsync(Image, image));
        await Refused(() => engine.VideoPlanning.PlanAsync(Video, video));
        await Refused(() => engine.Video.GenerateAsync(Video, video));
        await using IAsyncEnumerator<VideoFrame> stream = engine.Video.GenerateFramesAsync(Video, video).GetAsyncEnumerator();
        await Refused(() => stream.MoveNextAsync().AsTask());
        await Refused(() => engine.Vision.RunAsync(Dino, new VisionRequest
        {
            Mode = VisionMode.Embed, Image = new ImageData { Width = 1, Height = 1, Rgb = [0, 1, 2] }, Memory = Restricted,
        }));
        await Refused(() => engine.Embeddings.GenerateAsync(Encoder, new EmbeddingRequest { Input = ["test"], Memory = Restricted }));
    }

    private static async Task Refused(Func<Task> action)
    {
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(action);
        Assert.Contains(Denied, error.Message);
        Assert.Contains("outside the allowed GPU list", error.Message);
    }

    [Theory]
    [InlineData("auto")]
    [InlineData("vulkan")]
    public void ARequestCannotRetargetThePhysicalVulkanRank(string selector)
    {
        MemoryPolicy rankThree = new() { PrimaryDevice = "vulkan:3", Devices = ["vulkan:3"] };
        MemoryPolicy rankZero = new() { Devices = ["vulkan:0"] };
        void Check(MemoryPolicy policy) => MemoryDevices.ValidatePrimary(selector, policy, null, _ => "vulkan", () => 3);
        Check(rankThree);
        ArgumentException error = Assert.Throws<ArgumentException>(() => Check(rankZero));
        Assert.Contains("vulkan:3", error.Message);
        Assert.Throws<ArgumentException>(() => MemoryDevices.ValidatePrimary(selector, Restricted, null,
            _ => "vulkan", () => throw new InvalidOperationException("A denied API must not be ranked.")));
    }

    [Fact]
    public void BareAutoChecksTheActualBackendAndKeepsUnrestrictedCallsLazy()
    {
        static int NoRank() => throw new InvalidOperationException("Unexpected ranking.");
        MemoryDevices.ValidatePrimary("auto", new(), null, _ => throw new InvalidOperationException("Unexpected probe."), NoRank);
        Assert.Throws<ArgumentException>(() => MemoryDevices.ValidatePrimary("auto", Restricted, null, _ => "cuda", NoRank));
        MemoryDevices.ValidatePrimary("auto", new() { Devices = ["cuda:0"] }, null, _ => "cuda", NoRank);
        MemoryDevices.ValidatePrimary("auto:3", new() { Devices = ["vulkan:3"] }, null, _ => "vulkan", NoRank);
        MemoryPolicy noFallback = new() { CpuFallback = "off" };
        Assert.Throws<ArgumentException>(() => MemoryDevices.ValidatePrimary("auto", noFallback, null, _ => "cpu", NoRank));
        MemoryDevices.ValidatePrimary("cpu", noFallback, null, _ => "cpu", NoRank);
    }
}
