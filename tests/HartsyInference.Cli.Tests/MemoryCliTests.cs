using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>CLI policy wiring is independent of the selected model and available devices.</summary>
public sealed class MemoryCliTests
{
    [Theory]
    [InlineData(false, true, "unverified")]
    [InlineData(false, false, "rejected")]
    [InlineData(true, false, "feasible")]
    public void VerbosePlanDistinguishesMissingReadingsFromActualRefusals(bool feasible, bool unknown, string expected)
    {
        TextPlacementCandidate candidate = new("cuda:1", "cuda:1+cuda:2", TextPlacementMode.Split, feasible, unknown, 21, 12, "stage detail");
        string message = MemoryPlanCommand.DescribeCandidate(candidate);
        Assert.Contains(expected, message);
        Assert.Contains(candidate.DeviceKey, message);
        Assert.Contains(candidate.Reason, message);
    }

    [Fact]
    public void OmittedFlagsPreserveDefaults()
    {
        Assert.Null(new TextCommand.Settings().Policy());
        Assert.Null(new MemoryPlanCommand.Settings().Estimate().Text);
        Assert.Null(PlacementCli.Build(new ImageCommand.Settings(), "cpu").Options);
    }

    [Theory]
    [InlineData(null, null)]
    [InlineData("auto", null)]
    [InlineData("on", true)]
    [InlineData("off", false)]
    public void CastPolicyAgreesForPreviewAndGeneration(string? flag, bool? expected)
    {
        MemoryPlanCommand.Settings preview = new() { Prompt = "short", CacheWeightCasts = flag };
        ParamState parameters = new(Modality.Text);
        new TextCommand.Settings { CacheWeightCasts = flag }.PutCastPreference(parameters);
        Assert.Equal(expected, Dispatch.GenerationDispatch.BuildTextRequest(parameters, "short", false).CacheWeightCasts);
        Assert.Equal(expected, preview.Estimate().Text!.CacheWeightCasts);
    }

    [Fact]
    public void InvalidCastSwitchDoesNotSelectAuto()
    {
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { CacheWeightCasts = "maybe" }.Estimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Modality = Modality.Mesh, CacheWeightCasts = "on" }.Estimate());
    }

    [Fact]
    public void MeshUsesTheSameDeviceConstraintsAsPreview()
    {
        ThreeDCommand.Settings mesh = new() { Devices = "cuda:1", VramLimit = "4GiB", VramReserve = "1GiB" };
        MemoryPlanCommand.Settings preview = new() { Devices = mesh.Devices, VramLimit = mesh.VramLimit, VramReserve = mesh.VramReserve };
        Assert.Equal(JsonSerializer.Serialize(preview.Policy()), JsonSerializer.Serialize(mesh.DevicePolicy()));
    }

    [Fact]
    public void PreviewUsesTheTextCommandsCompletionBudgetAndTemplateSwitches()
    {
        MemoryPlanCommand.Settings preview = new() { Prompt = "test", NoThinking = true, SystemPrompt = "short" };
        Engine.Requests.TextRequest request = preview.Estimate().Text!;
        Assert.Equal(256, request.MaxTokens);
        Assert.Equal("short", request.SystemPrompt);
        Assert.False(request.EnableThinking);
        Assert.Throws<ArgumentException>(() => new MemoryPlanCommand.Settings { Thinking = true, NoThinking = true }.Estimate());
    }

    [Fact]
    public void PreviewAndTextCarryIdenticalConstraints()
    {
        MemoryPlanCommand.Settings preview = new()
        {
            Prompt = "test", MaxTokens = 4096, Devices = "cuda:1, cuda:3", SplitRatios = "2.5,1",
            CpuCompute = "off", CpuOffload = "on", StorageOffload = "on", ExpertCacheRam = "4GiB",
        };
        TextCommand.Settings request = new()
        {
            Devices = "cuda:1, cuda:3", SplitRatios = "2.5,1", CpuCompute = "off", CpuOffload = "on",
            StorageOffload = "on", ExpertCacheRam = "4GiB",
        };
        MemoryEstimateRequest estimate = preview.Estimate();
        Assert.Equal(4096, estimate.Text!.MaxTokens);
        Assert.Equal("test", Assert.Single(estimate.Text.Messages).Content);
        MemoryPolicy policy = estimate.Text.Memory!;
        Assert.Equal(new[] { "cuda:1", "cuda:3" }, policy.Devices);
        Assert.Equal(new[] { 2.5f, 1f }, policy.SplitRatios);
        Assert.Equal("off", policy.CpuCompute);
        Assert.Equal("on", policy.CpuOffload);
        Assert.Equal("on", policy.StorageOffload);
        Assert.Equal("4GiB", policy.ExpertCacheRam);
        Assert.Equal(JsonSerializer.Serialize(request.Policy()), JsonSerializer.Serialize(policy));
    }

    [Theory]
    [InlineData("1,NaN")]
    [InlineData("1,,2")]
    [InlineData("1,-3")]
    public void RejectInvalidRatios(string ratios) =>
        Assert.Throws<ArgumentException>(() => new TextCommand.Settings { SplitRatios = ratios }.Policy());

    [Fact]
    public void BudgetsSurviveBothSingleAndExplicitPlacement()
    {
        ImageCommand.Settings image = new() { RamLimit = "12GiB" };
        VideoCommand.Settings video = new() { VramReserve = "1GiB", Gpu = 1 };
        Assert.Equal("12GiB", PlacementCli.Build(image, "cpu").Options!.Memory!.RamLimit);
        (int? gpu, EngineOptions? options) = PlacementCli.Build(video, "cuda");
        Assert.Equal(1, gpu);
        Assert.Equal("1GiB", options!.Memory!.VramReserve);
    }

    [Fact]
    public void ParallelAutoHonorsDeviceRestrictions()
    {
        ImageCommand.Settings image = new() { Parallel = "auto", Devices = "cuda:3,cuda:1", MultiGpu = "off" };
        (int? gpu, EngineOptions? options) = PlacementCli.Build(image, "auto", Modality.Image);
        Assert.Null(gpu);
        Assert.Equal(3, MemoryDeviceInventory.PrimaryOrdinal("auto", options!.Memory));
        Assert.True(options.Placement is null || options.Placement.IsSingle);
    }

    [Fact]
    public void VideoPreviewCarriesGeometryAndPolicy()
    {
        MemoryEstimateRequest estimate = new MemoryPlanCommand.Settings
        {
            Modality = Modality.Video, Width = 640, Height = 320, Frames = 25, RamReserve = "3GiB",
        }.Estimate();
        Assert.Equal(640L * 320 * 25, estimate.Workload);
        Assert.Equal("3GiB", estimate.Memory!.RamReserve);
    }
}
