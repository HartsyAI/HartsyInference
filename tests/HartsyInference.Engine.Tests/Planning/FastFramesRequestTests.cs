using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.MemoryAdmission;
using Xunit;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Compare memory geometry with the real video planner before any local assets are needed.</summary>
public sealed class FastFramesRequestTests
{
    private readonly FastFramesRecipe _recipe = new();
    private static readonly ModelSpec Large = new()
    {
        Modality = Modality.Video, Requested = "fastframes-l", LocalPath = "unused/dit.safetensors",
    };

    private Task<VideoPlan> Plan(VideoRequest request)
    {
        ModelSpec spec = new() { Requested = "fastframes-s", Modality = Modality.Video };
        VideoRecipeDeclaration declaration = VideoRecipeDeclaration.For(_recipe, spec.Requested, null, VideoFeatures.None);
        return VideoProfileResolver.ResolveAsync(spec, request, declaration, default);
    }

    [Theory]
    [InlineData(null, 81)]
    [InlineData(1, 1)]
    [InlineData(3, 1)]
    [InlineData(7, 9)]
    [InlineData(13, 13)]
    [InlineData(80, 81)]
    [InlineData(85, 81)]
    public async Task PreviewAndGenerationAgreeOnThePixelFrameGrid(int? requested, int expected)
    {
        VideoPlan plan = await Plan(new VideoRequest { Prompt = "a lake", Frames = requested });
        Assert.True(plan.IsValid);
        VideoEffectiveSettings settings = plan.EffectiveSettings;
        Assert.Equal(832, settings.Width);
        Assert.Equal(480, settings.Height);
        Assert.Equal(expected, settings.Frames);
        bool snapped = requested.HasValue && requested != expected;
        Assert.Equal(snapped, plan.Issues.Any(issue => issue.Code == "video.frames.snapped"));
        MemoryEstimateRequest preview = new(settings.Width, settings.Height, requested);
        Assert.Equal(settings.Frames, _recipe.ResolveFrames(preview));
        Assert.Equal(settings.Frames, _recipe.ResolveFrames(preview with { Frames = settings.Frames }));
        FastFramesRecipePipeline.CheckSettings(settings);
    }

    [Theory]
    [InlineData(640, 480, null)]
    [InlineData(832, 720, null)]
    [InlineData(832, 480, "low-noise.safetensors")]
    public async Task UnsupportedWorkIsRefusedBeforeOpeningAnyCheckpoint(int width, int height, string? swap)
    {
        VideoPlan plan = await Plan(new VideoRequest
        {
            Prompt = "a lake", Width = width, Height = height, VideoSwapModel = swap,
        });
        Assert.False(plan.IsValid);
        MemoryEstimateRequest preview = new(width, height) { VideoSwapModel = swap };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => _recipe.ResolveFrames(preview));
        Assert.Contains(plan.Issues, issue => issue.Code == "video.request.unsupported" && issue.Message == error.Message);
    }

    [Fact]
    public async Task NeitherSourceImagesNorMultipleClipsCanBecomeASingleTextOnlyForecast()
    {
        VideoPlan plan = await Plan(new VideoRequest
        {
            Prompt = "a lake", InitImage = new ImageData { Width = 1, Height = 1, Rgb = [0, 0, 0] },
        });
        Assert.Contains(plan.Issues, issue => issue.Code == "video.feature.unsupported");
        MemoryEstimateRequest preview = new(832, 480);
        Assert.Throws<NotSupportedException>(() => _recipe.ResolveFrames(preview with { VideoInput = new(1, 1) }));
        Assert.Throws<NotSupportedException>(() => _recipe.ResolveFrames(preview with { Batch = 2 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _recipe.ResolveFrames(preview with { Frames = 0 }));
    }

    [Fact]
    public async Task SwapPercentageAloneAlsoRequiresASwappableGenerator()
    {
        VideoPlan plan = await Plan(new VideoRequest { Prompt = "a lake", VideoSwapPercent = 0.25 });
        Assert.Contains(plan.Issues, issue => issue.Code == "video.request.unsupported" && issue.Message.Contains("swap"));
    }

    [Fact]
    public async Task SafetensorsGpuPolicyCannotBeLostOnAColdLoadOrCacheHit()
    {
        IBackend gpu = DispatchProxy.Create<IBackend, MemoryDeviceSelectorTests.VulkanDevice>();
        using InferenceEngine engine = new(gpu, "vulkan:61329");
        MemoryPolicy[] constraints =
        [
            new() { RamLimit = "8GiB" }, new() { RamReserve = "1GiB" }, new() { StorageOffload = "off" },
            new() { PinnedRamLimit = "0" }, new() { VramLimit = "8GiB" }, new() { VramReserve = "1GiB" },
            new() { CpuOffload = "off" }, new() { Mode = "gpu" },
        ];
        foreach (MemoryPolicy policy in constraints)
        {
            MemoryEstimateRequest work = new(832, 480, 9) { Memory = policy };
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Large, work);
            Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
            Assert.Contains("FastFrames", fit.Reason);
            foreach (bool cached in new[] { false, true })
            {
                NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
                    RecipeMemoryAdmission.Admit(Large, work, default, default, gpu, policy, PlacementConfig.Single,
                        cached, 0, default, _ => throw new InvalidOperationException("Unexpected device lookup.")));
                Assert.Equal(fit.Reason, error.Message);
            }
        }
    }

    [Fact]
    public async Task LargeModelValidatesGeometryEvenOnWarmAuto()
    {
        using InferenceEngine engine = new("cpu");
        MemoryEstimateRequest work = new(640, 480);
        NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(Large, work));
        NotSupportedException estimate = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.EstimateAsync(Large, work));
        NotSupportedException admission = Assert.Throws<NotSupportedException>(() =>
            RecipeMemoryAdmission.Admit(Large, work, default, default, engine.Backend, new(), PlacementConfig.Single,
                true, 0, default, _ => engine.Backend));
        Assert.Contains("832x480", preview.Message);
        Assert.Equal(preview.Message, estimate.Message);
        Assert.Equal(preview.Message, admission.Message);
    }

    [Fact]
    public void UnboundedLargeModelKeepsAutoAndCpuOnlyWork()
    {
        Assert.IsType<FastFramesRecipe>(FastFramesLoadProfile.RecipeFor(Large));
        Assert.Null(FastFramesLoadProfile.RecipeFor(Large with { Requested = "wan" }));
        Assert.Null(FastFramesLoadProfile.UnsupportedPolicy(new() { RamReserve = "0", VramReserve = "0" }, cpu: false));
        Assert.Null(FastFramesLoadProfile.UnsupportedPolicy(new() { CpuOffload = "off", VramLimit = "1GiB" }, cpu: true));
        using IBackend gpu = DispatchProxy.Create<IBackend, MemoryDeviceSelectorTests.VulkanDevice>();
        Assert.Null(RecipeMemoryAdmission.Admit(Large, new(832, 480), default, default, gpu, new(),
            PlacementConfig.Single, true, 0, default, _ => gpu));
    }
}
