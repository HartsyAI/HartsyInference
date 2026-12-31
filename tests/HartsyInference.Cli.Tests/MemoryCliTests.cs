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
    [Fact]
    public void ExpertLimitsDistinguishMappedReadsFromHostCopiesEvenWithAnEmptyDeviceCache()
    {
        TextPlacement placement = new(TextPlacementMode.Offload, true, ["cuda:0"], 0, 1, 2, "mapped")
        {
            StorageBacked = true, CpuExperts = true, ExpertHostBudgetBytes = 0,
            HostRequiredBytes = 12, Qwen4MappedRun = (8, 3),
        };
        string line = MemoryPlanCommand.DescribeExpertBudget(placement);
        Assert.Contains("0 B for host copies", line);
        Assert.Contains("includes 8 B for mapped reads and scratch", line);
        Assert.DoesNotContain("mapped reads", MemoryPlanCommand.DescribeExpertBudget(placement with { Qwen4MappedRun = null }));
    }

    [Fact]
    public void FxPreviewReadsTheLocalSelectorAndReportsSeparateForwardStorage()
    {
        MemoryPlanCommand.Settings preview = new() { Model = "deformer:deformer_s", ModelPath = "s.pt", Modality = Modality.Fx };
        Assert.Equal((1, 1, 1), (preview.Estimate().Width, preview.Estimate().Height, preview.Estimate().Batch));
        AudioMemoryPlan plan = new("cpu", false, 150, 0, 0, 200, 650, 900, 0, null, 0, null, 0) { ForwardWorkspaceBytes = 200 };
        string text = string.Join(' ', MemoryPlanCommand.DescribeAudio(plan));
        Assert.Contains("150 B mapped and 0 B private", text);
        Assert.Contains("workspace needs 200 B", text);
        Assert.DoesNotContain("decode window", text);
        string gpu = string.Join(' ', MemoryPlanCommand.DescribeAudio(plan with { Device = "cuda:3", DevicePeakUnknown = true }));
        Assert.Contains("workspace on cuda:3 are unknown", gpu);
        Assert.DoesNotContain("Device target needs", gpu);
    }

    [Fact]
    public void LiveMusicSeparatesStreamOpenFromTheFirstFrame()
    {
        AudioMemoryPlan plan = new("vulkan:0", true, 150, 0, 0, 100, 650, 900, 0, null, 40, 500, 40)
        {
            ForwardWorkspaceBytes = 100, FirstFrameHostBytes = 200, FirstFrameDeviceBytes = 240, DevicePeakUnknown = true,
        };
        string text = string.Join(' ', MemoryPlanCommand.DescribeAudio(plan));
        Assert.Contains("stream retains 100 B", text);
        Assert.Contains("200 B more RAM", text);
        Assert.Contains("240 B on vulkan:0", text);
        Assert.DoesNotContain("per call", text);
        Assert.Contains("peak is unknown", text);
    }

    [Fact]
    public void RejectedAutoCandidateRetainsIndividualDeviceAndHostShortfalls()
    {
        TextPlacementCandidate rejected = new("cuda:0", "cuda:0+cuda:1", TextPlacementMode.Split, false, false, 210, 320, "Too large.")
        {
            DeviceBudgets = [new("cuda:0", 110, 100, 20), new("cuda:1", 100, 220, 17)],
            HostRequiredBytes = 90, HostPeakPhase = "prefill", HostAvailableBytes = 0, CommitBytes = 70,
        };
        string line = MemoryPlanCommand.DescribeCandidate(rejected);
        Assert.Contains("cuda:0 needs 110 B including 20 B reserve, 100 B available", line);
        Assert.Contains("cuda:1 needs 100 B", line);
        Assert.Contains("90 B of RAM during prefill. Available RAM is 0 B", line);
        Assert.Contains("70 B. Available commit is unknown", line);
    }

    [Theory]
    [InlineData(false, true, "unverified")]
    [InlineData(false, false, "rejected")]
    [InlineData(true, false, "feasible")]
    public void VerbosePlanDistinguishesMissingReadingsFromActualRefusals(bool feasible, bool unknown, string expected)
    {
        TextPlacementCandidate candidate = new("cuda:1", "cuda:1+cuda:2", TextPlacementMode.Split, feasible, unknown, 21, 12, "stage detail");
        string message = MemoryPlanCommand.DescribeCandidate(candidate with { KvCacheType = "F16" });
        Assert.Contains("KV cache uses F16", message);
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
