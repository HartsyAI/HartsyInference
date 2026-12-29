using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Transport checks for per-request memory limits and the preview response.</summary>
public sealed class MemoryEndpointTests
{
    [Fact]
    public void MingImagePreviewForwardsLingWithTheImageBudget()
    {
        JsonSerializerOptions options = new(JsonSerializerDefaults.Web) { Converters = { new JsonStringEnumConverter() } };
        MemoryPlanRequest input = JsonSerializer.Deserialize<MemoryPlanRequest>(
            """
            {"modality":"image","model":"ming-image","modelPath":"dit.safetensors","width":1024,"height":768,
             "components":{"ling":"text encoders/ling-w4a8.safetensors"},"memory":{"ramLimit":"8GiB"}}
            """, options)!;
        MemoryEstimateRequest estimate = input.ToEstimate();
        Assert.Equal(new ComponentOverrides { Ling = "text encoders/ling-w4a8.safetensors" }, estimate.Components);
        Assert.Equal("8GiB", estimate.Memory!.RamLimit);
        Assert.Null(estimate.Text);
        Assert.Null(new MemoryPlanRequest
        {
            Model = "ming-image", Modality = Modality.Image, Width = 1024, Height = 768,
        }.ToEstimate().Components);
    }

    [Fact]
    public void MingImagePreviewPreservesTheVaePathForCachedLing()
    {
        JsonSerializerOptions options = new(JsonSerializerDefaults.Web) { Converters = { new JsonStringEnumConverter() } };
        MemoryPlanRequest input = JsonSerializer.Deserialize<MemoryPlanRequest>(
            """
            {"modality":"image","model":"ming-image","width":1280,"height":720,
             "components":{"ling":"ling-w4a8.safetensors","vae":"local/vae file.safetensors"}}
            """, options)!;
        ComponentOverrides expected = new() { Ling = "ling-w4a8.safetensors", Vae = "local/vae file.safetensors" };
        Assert.Equal(expected, input.ToEstimate().Components);
    }

    [Fact]
    public void MingImagePreviewRejectsUnsupportedComponentsAndModalities()
    {
        ComponentOverrides encoder = new() { Ling = "ling.safetensors" };
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest { Model = "text", Components = encoder }.ToEstimate());
        ComponentOverrides[] invalid =
        [
            encoder with { Ling = " " }, encoder with { Vae = " " }, new() { Vae = "vae.safetensors" },
            encoder with { Vae = "vae.safetensors", Qwen = "qwen.safetensors" },
        ];
        foreach (ComponentOverrides components in invalid)
            Assert.Throws<ArgumentException>(() => new MemoryPlanRequest
            {
                Model = "ming-image", Modality = Modality.Image, Width = 1024, Height = 768, Components = components,
            }.ToEstimate());
    }

    [Fact]
    public void LiveMusicPreviewUsesTheModelAndPolicyWithoutAStyleOrDuration()
    {
        JsonSerializerOptions options = new(JsonSerializerDefaults.Web) { Converters = { new JsonStringEnumConverter() } };
        MemoryPlanRequest input = JsonSerializer.Deserialize<MemoryPlanRequest>(
            """{"modality":"liveMusic","model":"magenta-rt3","modelPath":"local","memory":{"multiGpu":"off","retention":"keep"}}""", options)!;
        Assert.Equal(Modality.LiveMusic, input.Modality);
        Assert.Equal("local", input.ModelPath);
        MemoryEstimateRequest request = input.ToEstimate();
        Assert.Equal("off", request.Memory!.MultiGpu);
        Assert.Equal("keep", request.Memory.Retention);
        Assert.Null(request.Duration);
        Assert.Null(request.Text);
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest
        {
            Model = "magenta-rt3", Modality = Modality.LiveMusic, SpeechText = "unexpected",
        }.ToEstimate());
    }

    [Fact]
    public void SeparatorPreviewCarriesTheLocalCheckpointAndCpuWorkingSet()
    {
        JsonSerializerOptions options = new(JsonSerializerDefaults.Web) { Converters = { new JsonStringEnumConverter() } };
        MemoryPlanRequest input = JsonSerializer.Deserialize<MemoryPlanRequest>(
            """{"modality":"fx","model":"deformer:deformer_s","modelPath":"s.pt","memory":{"retention":"unload"}}""", options)!;
        Assert.Equal(Modality.Fx, input.Modality);
        Assert.Equal("s.pt", input.ModelPath);
        Assert.Equal("unload", input.ToEstimate().Memory!.Retention);
        MemoryFit fit = new()
        {
            Verdict = MemoryFitVerdict.Unknown, EffectiveTier = default, Reason = "Only a minimum",
            Audio = new("cpu", false, 120, 0, 0, 310, 300, null, 0, null, 0, null, 0) { ForwardWorkspaceBytes = 310 },
        };
        JsonElement audio = JsonSerializer.SerializeToElement(fit, MemoryJsonContext.Default.MemoryFit).GetProperty("audio");
        Assert.Equal(120, audio.GetProperty("coldMappedBytes").GetInt64());
        Assert.Equal(310, audio.GetProperty("forwardWorkspaceBytes").GetInt64());
    }

    [Fact]
    public void AutoCandidatesExposeIndividualPeaksAndDoNotSerializeParentPlans()
    {
        TextPlacementCandidate rejected = new("cuda:0", "cuda:0+cuda:1", TextPlacementMode.Split, false, false, 210, 320, "No room")
        {
            DeviceBudgets = [new("cuda:0", 110, 100, 20), new("cuda:1", 100, 220, 17)],
            Stages = [new("cuda:0", 0, 3), new("cuda:1", 3, 5)],
            HostRequiredBytes = 123, HostAvailableBytes = 0, HostPeakPhase = "upload", CommitAvailableBytes = null,
        };
        MemoryFit fit = new()
        {
            Placement = new(TextPlacementMode.Gpu, true, ["cuda:1"], 0, 100, 220, "fits") { AutoCandidates = [rejected] },
            Verdict = MemoryFitVerdict.Resident, EffectiveTier = default, Reason = "fits",
        };
        JsonElement response = JsonSerializer.SerializeToElement(fit, MemoryJsonContext.Default.MemoryFit);
        Assert.Equal(JsonValueKind.Null, response.GetProperty("deviceCapacityBytes").ValueKind);
        JsonElement row = response.GetProperty("placement").GetProperty("autoCandidates")[0];
        Assert.Equal(20, row.GetProperty("deviceBudgets")[0].GetProperty("reserveBytes").GetInt64());
        Assert.Equal(3, row.GetProperty("stages")[1].GetProperty("startLayer").GetInt32());
        Assert.Equal(0, row.GetProperty("hostAvailableBytes").GetInt64());
        Assert.Equal(JsonValueKind.Null, row.GetProperty("commitAvailableBytes").ValueKind);
        Assert.False(row.TryGetProperty("autoCandidates", out _));
    }

    [Theory]
    [InlineData("matting", VisionMode.Matting)]
    [InlineData("backgroundRemoval", VisionMode.BackgroundRemoval)]
    public void BiRefNetMemoryPreviewForwardsVisionModeAndSourceSize(string mode, VisionMode expected)
    {
        JsonSerializerOptions web = new(JsonSerializerDefaults.Web) { Converters = { new JsonStringEnumConverter() } };
        MemoryPlanRequest preview = JsonSerializer.Deserialize<MemoryPlanRequest>(
            $$"""{"model":"birefnet-512","modality":"vision","width":12000,"height":8000,"visionMode":"{{mode}}"}""", web)!;
        MemoryEstimateRequest estimate = preview.ToEstimate();
        Assert.Equal(expected, estimate.VisionMode);
        Assert.Equal((12000, 8000), (estimate.Width, estimate.Height));
    }

    [Fact]
    public void BiRefNetMemoryPreviewPreservesOmissionAndRejectsUnsupportedModes()
    {
        Assert.Null(new MemoryPlanRequest { Model = "birefnet", Modality = Modality.Vision, Width = 2, Height = 1 }.ToEstimate().VisionMode);
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest { Model = "text", VisionMode = VisionMode.Matting }.ToEstimate());
        foreach (VisionMode mode in new[] { VisionMode.Depth, (VisionMode)999 })
            Assert.Throws<ArgumentException>(() => new MemoryPlanRequest
            {
                Modality = Modality.Vision, Width = 2, Height = 1, Model = "birefnet", VisionMode = mode,
            }.ToEstimate());
    }

    [Fact]
    public void Sam3PreviewCarriesTheThresholdThatSelectsTheRunner()
    {
        MemoryPlanRequest plan = new() { Model = "sam3", Modality = Modality.Vision, Width = 12, Height = 10, Threshold = 0.625 };
        Assert.Equal(0.625, plan.ToEstimate().Threshold);
    }

    private static readonly JsonSerializerOptions Web = new(JsonSerializerDefaults.Web);

    [Fact]
    public void MusicWorkloadPreservesFractionalSecondsGuidanceAndPolicy()
    {
        MemoryPlanRequest preview = new()
        {
            Modality = Modality.Music, Model = "musicgen", Duration = 1.25, CfgScale = 1,
            Memory = new MemoryPolicy { Retention = "unload" },
        };
        MemoryEstimateRequest work = preview.ToEstimate();
        Assert.Equal(1.25, work.Duration);
        Assert.Equal(1.0, work.CfgScale);
        Assert.Same(preview.Memory, work.Memory);
        Assert.Null(work.Text);
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest
        {
            Modality = Modality.Music, Model = "musicgen", Request = new TextRequest { Messages = [] },
        }.ToEstimate());
    }

    [Fact]
    public void TranscriptionPreviewUsesTheCatalogVariantAndPolicy()
    {
        MemoryPolicy limits = new() { VramLimit = "8GiB" };
        MemoryPlanRequest preview = new() { Modality = Modality.Transcribe, Model = "whisper:tiny", Memory = limits, Diarization = true };
        Assert.True(preview.ToEstimate().Diarization);
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest { Model = "other", Diarization = true }.ToEstimate());
        Assert.Same(limits, preview.ToEstimate().Memory);
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest
        {
            Modality = Modality.Transcribe, Model = "whisper:tiny", ModelPath = "other",
        }.ToEstimate());
    }

    [Fact]
    public void NativeTranscriptionReadsAnOptionalDevicePolicy()
    {
        NativeTranscribeRequest native = JsonSerializer.Deserialize<NativeTranscribeRequest>(
            """{"model":"whisper:tiny","request":{"audio":{"data":"AA=="},"memory":{"devices":["cuda:2"],"vramReserve":"2GiB"}}}""", Web)!;
        Assert.Equal("cuda:2", Assert.Single(native.Request.Memory!.Devices!));
        Assert.Equal("2GiB", native.Request.Memory.VramReserve);
        NativeTranscribeRequest legacy = JsonSerializer.Deserialize<NativeTranscribeRequest>(
            """{"model":"whisper:tiny","request":{"audio":{"data":"AA=="}}}""", Web)!;
        Assert.Null(legacy.Request.Memory);
    }

    [Fact]
    public void VideoPreviewCarriesTheSecondExpertWithoutAcceptingItForText()
    {
        MemoryPlanRequest preview = new()
        {
            Modality = Modality.Video, Model = "wan", VideoSwapModel = "low.safetensors", Width = 832, Height = 480,
            InitWidth = 800, InitHeight = 600, VideoResolution = "Image",
        };
        Assert.Equal("low.safetensors", preview.ToEstimate().VideoSwapModel);
        Assert.Equal(new VideoInputGeometry(800, 600, "Image"), preview.ToEstimate().VideoInput);
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest { Model = "a", InitWidth = 800, InitHeight = 600 }.ToEstimate());
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest { Model = "a", VideoSwapModel = "low" }.ToEstimate());
    }

    [Fact]
    public void NativeAndChatSendTheSamePolicy()
    {
        const string policy = """
            {"devices":["cuda:1","cuda:3"],"splitRatios":[2,1],"cpuOffload":"on","cpuCompute":"off",
             "storageOffload":"on","expertCacheVram":"6GiB","expertCacheRam":"12GiB"}
            """;
        ChatCompletionRequest chat = JsonSerializer.Deserialize<ChatCompletionRequest>(
            $$$"""{"model":"a","messages":[{"role":"user","content":"test"}],"hartsy":{"memory":{{{policy}}}}}""", Web)!;
        NativeTextRequest native = JsonSerializer.Deserialize<NativeTextRequest>(
            $$$"""{"model":"a","request":{"messages":[],"memory":{{{policy}}}}}""", Web)!;
        MemoryPolicy? mapped = CompatEndpoints.ToTextRequest(chat).Memory;
        Assert.NotNull(mapped);
        Assert.Equal(new[] { "cuda:1", "cuda:3" }, mapped.Devices);
        Assert.Equal(new[] { 2f, 1f }, mapped.SplitRatios);
        Assert.Equal("off", mapped.CpuCompute);
        Assert.Equal("on", mapped.StorageOffload);
        Assert.Equal("12GiB", mapped.ExpertCacheRam);
        Assert.Equal(JsonSerializer.Serialize(mapped, Web), JsonSerializer.Serialize(native.Request.Memory, Web));
        Assert.Null(CompatEndpoints.ToTextRequest(new ChatCompletionRequest { Model = "a", Messages = [] }).Memory);
    }

    [Fact]
    public void CompatibleChatCarriesTheSameCastPreferenceAsNativeText()
    {
        ChatCompletionRequest chat = JsonSerializer.Deserialize<ChatCompletionRequest>(
            """{"model":"a","messages":[],"hartsy":{"cacheWeightCasts":false}}""", Web)!;
        NativeTextRequest native = JsonSerializer.Deserialize<NativeTextRequest>(
            """{"model":"a","request":{"messages":[],"cacheWeightCasts":false}}""", Web)!;
        Assert.False(native.Request.CacheWeightCasts);
        Assert.Equal(native.Request.CacheWeightCasts, CompatEndpoints.ToTextRequest(chat).CacheWeightCasts);
        Assert.Null(CompatEndpoints.ToTextRequest(new ChatCompletionRequest { Model = "a", Messages = [] }).CacheWeightCasts);
        Assert.Throws<Microsoft.AspNetCore.Http.BadHttpRequestException>(() => CompatEndpoints.ToImageRequest(
            new ImageGenerationRequest { Model = "a", Prompt = "a", Hartsy = chat.Hartsy }));
    }

    [Fact]
    public void ImageAndDeploymentReceiveMemoryPolicy()
    {
        ImageGenerationRequest image = JsonSerializer.Deserialize<ImageGenerationRequest>(
            """{"model":"a","prompt":"test","hartsy":{"memory":{"ramLimit":"8GiB","cpuOffload":"off"}}}""", Web)!;
        ImageRequest mapped = CompatEndpoints.ToImageRequest(image);
        Assert.Equal("8GiB", mapped.Memory!.RamLimit);
        Assert.Equal("off", mapped.Memory.CpuOffload);
        DeployRequest deployment = JsonSerializer.Deserialize<DeployRequest>(
            """{"model":"a","memory":{"devices":["cuda:1"],"vramReserve":"1GiB"}}""", Web)!;
        Assert.Equal("1GiB", deployment.Memory!.VramReserve);
        Assert.Equal("cuda:1", Assert.Single(deployment.Memory.Devices!));
    }

    [Fact]
    public void MisspelledBudgetIsNotSilentlyDropped()
    {
        const string chat = """{"model":"a","messages":[],"hartsy":{"memory":{"vramLimt":"1GiB"}}}""";
        Assert.Throws<JsonException>(() => JsonSerializer.Deserialize<ChatCompletionRequest>(chat, Web));
    }

    [Theory]
    [InlineData("RamLmit", "2GiB")]
    [InlineData("Devices", "cuda:0,cuda:1")]
    public void InvalidStartupRestrictionsAreNotIgnored(string key, string value)
    {
        IConfigurationRoot config = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            [$"HartsyInference:Memory:{key}"] = value,
        }).Build();
        HartsyInferenceServerOptions options = new();
        Assert.Throws<InvalidOperationException>(() => options.BindConfiguration(config.GetSection("HartsyInference")));
    }

    [Fact]
    public void ServerRejectsContradictoryRestrictionsAtRegistration()
    {
        ServiceCollection services = new();
        Assert.Throws<ArgumentException>(() => services.AddHartsyInference(options =>
            options.Memory = new MemoryPolicy { Mode = "gpu", SplitMode = "layer" }));
    }

    [Fact]
    public void AutoAndRequestOverridesCannotClearServerChoices()
    {
        MemoryPolicy server = new()
        {
            Devices = ["cuda:0", "cuda:1"], PrimaryDevice = "cuda:00", Mode = "gpu",
            Retention = "unload", AllowFallback = false, CpuOffload = "off", VramReserve = "1GiB",
        };
        MemoryPolicy inherited = MemoryPolicy.Resolve(server, new MemoryPolicy
        {
            Mode = "auto", Retention = "auto", CpuOffload = "auto", VramReserve = "auto", AllowFallback = true,
        });
        Assert.Equal("gpu", inherited.Mode);
        Assert.Equal("unload", inherited.Retention);
        Assert.Equal("cuda:0", inherited.PrimaryDevice);
        Assert.False(inherited.AllowsCpuOffload);
        Assert.False(inherited.AllowsCpuFallback);
        Assert.Equal(1L << 30, inherited.VramReserveBytes);
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { Mode = "offload" }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { Retention = "keep" }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { PrimaryDevice = "cuda:1" }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { SplitMode = "layer" }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { SplitRatios = [1, 1] }));
    }

    [Fact]
    public void SplitWeightsStayPairedWithDevicesThroughRepeatedResolution()
    {
        string[] devices = ["cuda:0", "cuda:1", "cuda:2"];
        float[] ratios = [1, 3, 2];
        MemoryPolicy policy = new MemoryPolicy
        {
            Devices = devices, PrimaryDevice = "cuda:2", SplitRatios = ratios, SplitMode = "layer",
        }.Snapshot();
        devices[2] = "cuda:4";
        ratios[2] = 10;
        MemoryPolicy server = MemoryPolicy.Resolve(policy, null);
        MemoryPolicy effective = MemoryPolicy.Resolve(server, policy);
        Assert.Equal(new[] { "cuda:2", "cuda:0", "cuda:1" }, effective.Devices);
        Assert.Equal(new float[] { 2, 1, 3 }, effective.SplitRatios);
        Assert.Equal("layer", MemoryPolicy.Resolve(server, new MemoryPolicy { SplitMode = "auto" }).SplitMode);
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { SplitMode = "component" }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { SplitRatios = [3, 1, 2] }));
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new MemoryPolicy { Devices = ["cuda:2", "cuda:1", "cuda:0"] }));
    }

    [Fact]
    public void PlanPreservesTheNativeRequestAndRejectsDuplicatePolicy()
    {
        MemoryPolicy memory = new() { RamLimit = "12GiB" };
        TextRequest request = new() { Messages = [], MaxTokens = 119, Memory = memory };
        MemoryEstimateRequest estimate = new MemoryPlanRequest { Model = "a", Request = request }.ToEstimate();
        Assert.Same(memory, estimate.Text!.Memory);
        Assert.Equal(119, estimate.Text.MaxTokens);
        Assert.Throws<ArgumentException>(() => new MemoryPlanRequest { Model = "a", Request = request, Memory = memory }.ToEstimate());
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void PreviewBindsRatiosToTheSameServerDevicesAsGeneration(bool nested, bool nameDevices)
    {
        MemoryPolicy server = new() { Devices = ["cuda:0", "cuda:1"], PrimaryDevice = "cuda:1", CpuOffload = "off" };
        MemoryPolicy client = new() { Devices = nameDevices ? ["cuda:0", "cuda:1"] : null, SplitRatios = [2, 1] };
        TextRequest request = new() { Messages = [], Memory = client };
        MemoryEstimateRequest estimate = new MemoryPlanRequest
        {
            Model = "fixture.gguf", Memory = nested ? null : client, Request = request with { Memory = nested ? client : null },
        }.ToEstimate();

        MemoryPolicy limits = MemoryEstimationService.ResolveTextLimits(server, estimate);
        TextRequest preview = TextService.ResolveMemory(estimate.Text! with { Memory = limits }, server, "cuda:1");
        TextRequest generation = TextService.ResolveMemory(request, server, "cuda:1");
        Assert.Equal("cuda:1", preview.Device);
        Assert.Equal("split", preview.Placement);
        Assert.False(preview.Memory!.AllowsCpuOffload);
        Assert.Equal(new[] { "cuda:1", "cuda:0" }, preview.Memory.Devices);
        Assert.Equal(new float[] { 1, 2 }, preview.Memory.SplitRatios);
        Assert.Equal(generation.Memory!.Devices, preview.Memory.Devices);
        Assert.Equal(generation.Memory.SplitRatios, preview.Memory.SplitRatios);
    }

    [Fact]
    public void PreviewWithoutTextStillInheritsTheServerDeviceListAndRestrictions()
    {
        MemoryPolicy server = new() { Devices = ["cuda:0", "cuda:1"] };
        MemoryEstimateRequest estimate = new MemoryPlanRequest
        {
            Model = "fixture.gguf", Memory = new MemoryPolicy { SplitRatios = [2, 1] },
        }.ToEstimate();
        MemoryPolicy limits = MemoryEstimationService.ResolveTextLimits(server, estimate);
        Assert.Equal(server.Devices, limits.Devices);
        Assert.Equal("cuda:0", limits.PrimaryDevice);
        Assert.Throws<ArgumentException>(() => MemoryEstimationService.ResolveTextLimits(server with { MultiGpu = "off" }, estimate));
    }

    [Fact]
    public void LoadedPlacementReportsActualStagesAndHostBudget()
    {
        TextPlacement placement = new(TextPlacementMode.Split, true, ["cuda:1", "cuda:2"], 6, 12, 30, "ready")
        {
            Stages = [new LlmStagePlan("cuda:1", 0, 7), new LlmStagePlan("cuda:2", 7, 10)],
            AutoCandidates = [new("cuda:0", "cuda:0", TextPlacementMode.Gpu, false, false, 21, 12, "insufficient room")],
            UploadRetryReason = "expert cache reduced",
            CacheWeightCasts = false,
            ExpertUploadBytes = 4,
            ExpertHostBudgetBytes = 8,
            HostRequiredBytes = 15,
            HostAvailableBytes = 21,
            HostPeakPhase = "load",
            ContextTokens = 12288,
            StorageBacked = true,
        };
        LoadedModelPlacementDto dto = LoadedModelPlacementDto.For(new LoadedModelPlacement(placement.DeviceKey, "model", placement));
        Assert.Equal(7, dto.Stages![1].StartLayer);
        Assert.Equal("insufficient room", Assert.Single(dto.AutoCandidates).Reason);
        Assert.Equal("expert cache reduced", dto.UploadRetryReason);
        Assert.False(dto.CacheWeightCasts);
        Assert.Equal(4, dto.ExpertUploadBytes);
        Assert.Equal(8, dto.ExpertHostBudgetBytes);
        Assert.Null(dto.MappedRunHostBytes);
        Assert.Equal(15, dto.HostRequiredBytes);
        Assert.Equal(21, dto.HostAvailableBytes);
        Assert.Equal("load", dto.HostPeakPhase);
        Assert.True(dto.StorageBacked);
        Assert.Equal(12288, dto.ContextTokens);
    }

    [Fact]
    public void AdminReportSeparatesTheMappedRunWindowFromOwnedExpertCopies()
    {
        TextPlacement placement = new(TextPlacementMode.Offload, true, ["cuda:0"], 6, 10, 15, "mapped")
        {
            StorageBacked = true, CpuExperts = true, ExpertHostBudgetBytes = 0,
            HostRequiredBytes = 12, Qwen4MappedRun = (8, 3),
        };
        LoadedModelPlacementDto dto = LoadedModelPlacementDto.For(new LoadedModelPlacement(placement.DeviceKey, "model", placement));
        Assert.Equal(8, dto.MappedRunHostBytes);
        Assert.Equal(0, dto.ExpertHostBudgetBytes);
        Assert.Equal(12, dto.HostRequiredBytes);
    }

    [Fact]
    public void SharedHostAccountingIsVisibleInTheAdminReport()
    {
        TextPlacement plan = new(TextPlacementMode.Gpu, true, ["vulkan:1"], 0, 100, 1000, "Shared RAM.")
        {
            SharesHostMemory = true, DeviceBudgetEstimated = true, HostRequiredBytes = 200,
        };
        LoadedModelPlacementDto dto = LoadedModelPlacementDto.For(new LoadedModelPlacement(plan.DeviceKey, "model", plan));
        Assert.True(dto.SharesHostMemory);
        Assert.True(dto.DeviceBudgetEstimated);
        Assert.Equal(200, dto.HostRequiredBytes);
    }

    [Fact]
    public void LoadedHybridReportsPlannedAndActualCacheSeparately()
    {
        TextPlacement plan = new(TextPlacementMode.Gpu, true, ["cuda:2"], 0, 100, 1000, "loaded")
        {
            ContextTokens = 12288, KvCacheType = "F32", CurrentKvCapacityTokens = 9216, CurrentKvCacheType = "F16",
        };
        LoadedModelPlacementDto dto = LoadedModelPlacementDto.For(new LoadedModelPlacement(plan.DeviceKey, "model", plan));
        Assert.Equal(12288, dto.ContextTokens);
        Assert.Equal("F32", dto.KvCacheType);
        Assert.Equal(9216, dto.CurrentKvCapacityTokens);
        Assert.Equal("F16", dto.CurrentKvCacheType);
    }

    [Fact]
    public void LoadedCpuProjectionChoiceIsVisibleInTheAdminReport()
    {
        TextPlacement plan = new(TextPlacementMode.Cpu, true, ["cpu"], 0, 8192, 12288, "Separate CPU projections.")
        {
            ProjectionCopyBytesAvoided = 16384,
        };
        LoadedModelPlacementDto dto = LoadedModelPlacementDto.For(new LoadedModelPlacement("cpu", "model", plan));
        Assert.True(dto.SkipProjectionFusion);
        Assert.Equal(16384, dto.ProjectionCopyBytesAvoided);
    }

    [Fact]
    public async Task ServerPolicyBindsAndValidationRunsBeforePreview()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Configuration.AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["HartsyInference:Backend"] = "cpu",
            ["HartsyInference:Memory:RamLimit"] = "6GiB",
            ["HartsyInference:Memory:Devices:0"] = "vulkan:1",
        });
        builder.Services.AddHartsyInference(options => options.BindConfiguration(builder.Configuration.GetSection("HartsyInference")));
        await using WebApplication app = builder.Build();
        app.MapHartsyInferenceEndpoints();
        // A later mutable options update must not change either the lazy engine or what clients see.
        app.Services.GetRequiredService<HartsyInferenceServerOptions>().Memory = null;
        await app.StartAsync();
        string address = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        using HttpClient http = new() { BaseAddress = new Uri(address) };
        string body = await http.GetStringAsync("/admin/memory/policy");
        MemoryPolicy parsed = JsonSerializer.Deserialize<MemoryPolicy>(body, Web)!;
        Assert.Equal("6GiB", parsed.RamLimit);
        Assert.Equal("vulkan:1", Assert.Single(parsed.Devices!));
        using JsonDocument inventory = JsonDocument.Parse(await http.GetStringAsync("/admin/memory/devices"));
        Assert.Equal(0, inventory.RootElement.GetProperty("cudaDevices").GetArrayLength());
        using StringContent forbiddenDevice = new("""{"backend":"cuda:2"}""", Encoding.UTF8, "application/json");
        using HttpResponseMessage rejected = await http.PostAsync("/admin/backend", forbiddenDevice);
        Assert.Equal(HttpStatusCode.BadRequest, rejected.StatusCode);
        Assert.Equal("cpu", app.Services.GetRequiredService<IInferenceEngine>().BackendSelector);
        Assert.Equal(body, await http.GetStringAsync("/admin/memory/policy"));
        using StringContent invalid = new("""{"model":"a","modality":"video","width":10}""", Encoding.UTF8, "application/json");
        using HttpResponseMessage refused = await http.PostAsync("/v1/native/memory/plan", invalid);
        Assert.Equal(HttpStatusCode.BadRequest, refused.StatusCode);
        Assert.Contains("height", await refused.Content.ReadAsStringAsync(), StringComparison.OrdinalIgnoreCase);
    }
}
