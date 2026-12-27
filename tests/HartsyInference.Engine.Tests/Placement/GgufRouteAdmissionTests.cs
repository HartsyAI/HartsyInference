using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Exercise GGUF dispatch decisions before any GPU context or model tensors exist.</summary>
public sealed class GgufRouteAdmissionTests
{
    private const string Model = "fixture.gguf";
    private static readonly ImageData Pixel = new() { Width = 1, Height = 1, Rgb = [1, 2, 3] };
    private static readonly TextRequest Plain = new() { Messages = [], Placement = "auto" };
    private static readonly TextRequest Image = Plain with
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = "describe", Images = [Pixel] }],
    };

    [Theory]
    [InlineData("moss_vl", "cuda:1")]
    [InlineData("mamba", "cuda:1")]
    [InlineData("nanbeige", "cuda:1")]
    [InlineData("llama", "vulkan:1")]
    [InlineData("qwen4exp", "vulkan:1")]
    public void UnprofiledExecutorsRemainAvailableOnlyWithinSupportedConstraints(string arch, string device)
    {
        string? Check(MemoryPolicy policy) => GgufRouteAdmission.Validate(Model, arch, device, [], 1, Plain with { Memory = policy });
        Assert.NotNull(Check(new() { MultiGpu = "off" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { VramLimit = "1" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { VramReserve = "1GiB" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { RamLimit = "1" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { CpuOffload = "off" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { StorageOffload = "off" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { Mode = "offload" }));
    }

    [Theory]
    [InlineData("llama", "cuda:1", 1)]
    [InlineData("qwen35moe", "cuda:1", 1)]
    [InlineData("mamba", "cuda:1", 1)]
    [InlineData("llama", "cuda:0+cuda:1", 1)]
    [InlineData("llama", "cuda:0", 2)]
    public void IncompatibleExplicitRankFailsBeforeConstructingAnyStage(string arch, string device, int degree)
    {
        string[] stages = degree > 1 || device.Contains('+') ? ["cuda:0", "cuda:1"] : [];
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.ValidateCurrent(
            Model, arch, device, stages, degree, Plain,
            cudaRefusal: ordinal => BackendFactory.CudaKernelRefusal(ordinal, ordinal == 1 ? 61 : 80)));
        Assert.Contains("CUDA device 1 is SM 6.1", error.Message);
    }

    [Fact]
    public void DeniedOrdinalsAndUnusedBestEffortStagesAreNeverProbed()
    {
        TextRequest restricted = Plain with { Memory = new() { Devices = ["cuda:0"] } };
        List<int> probes = [];
        string? Probe(int ordinal)
        {
            probes.Add(ordinal);
            return BackendFactory.CudaKernelRefusal(ordinal, ordinal == 1 ? 61 : null);
        }
        Assert.Throws<ArgumentException>(() => GgufRouteAdmission.ValidateCurrent(
            Model, "llama", "cuda:1", [], 1, restricted, cudaRefusal: Probe));
        Assert.Throws<ArgumentException>(() => GgufRouteAdmission.ValidateCurrent(
            Model, "llama", "cuda:0+cuda:1", ["cuda:0", "cuda:1"], 1, restricted, cudaRefusal: Probe));
        Assert.Empty(probes);
        Assert.NotNull(GgufRouteAdmission.ValidateCurrent(
            Model, "mamba", "cuda:0", ["cuda:0", "cuda:1"], 1, Plain, cudaRefusal: Probe));
        Assert.Equal([0], probes);
    }

    [Fact]
    public void ConfiguredTensorParallelDoesNotBorrowALayerSplitForecast()
    {
        string? Check(MemoryPolicy policy, TextRequest? input = null) =>
            GgufRouteAdmission.Validate(Model, "llama", "cuda:0", ["cuda:0", "cuda:1"], 2, (input ?? Plain) with { Memory = policy });
        Assert.Contains("tensor parallelism", Check(new() { SplitMode = "tensor" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { SplitMode = "layer" }));
        Assert.Throws<NotSupportedException>(() => Check(new() { RamLimit = "64GiB" }));
        Assert.Throws<NotSupportedException>(() => Check(new(), Image));
        Assert.Throws<ArgumentException>(() => Check(new() { Devices = ["cuda:0"] }));
        Assert.Throws<ArgumentException>(() => Check(new() { PrimaryDevice = "cuda:1" }));
        Assert.Throws<ArgumentException>(() => Check(new() { MultiGpu = "off" }));
    }

    [Theory]
    [InlineData("mamba")]
    [InlineData("nanbeige")]
    [InlineData("moss_vl")]
    [InlineData("qwen35moe")]
    public void ExplicitSplitCannotDropRanksEvenWhenWarm(string arch)
    {
        const string composite = "cuda:2+cuda:3";
        string[] stages = ["cuda:2", "cuda:3"];
        TextDeviceSlot warm = new() { LoadedPath = Model };
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, arch, composite, stages, 1, Plain));
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, arch, composite, stages, 1, Plain, warm));
    }

    [Fact]
    public void EngineWideLayerHintsKeepLegacySingleDeviceFallbackOnlyWhenAllowed()
    {
        string[] stages = ["cuda:0", "cuda:1"];
        Assert.NotNull(GgufRouteAdmission.Validate(Model, "mamba", "cuda:0", stages, 1, Plain));
        TextRequest strict = Plain with { Memory = new() { AllowFallback = false } };
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, "mamba", "cuda:0", stages, 1, strict));
    }

    [Theory]
    [InlineData("cuda:0+")]
    [InlineData("cuda:0++cuda:1")]
    [InlineData("cuda+cuda:0")]
    [InlineData("cuda:0+cpu")]
    [InlineData("cuda:0+cuda:bogus")]
    public void MalformedOrMixedCompositeCannotBecomeASmallerSplit(string composite)
    {
        string[] stages = composite.Split('+', StringSplitOptions.RemoveEmptyEntries);
        Assert.Throws<ArgumentException>(() => GgufRouteAdmission.Validate(Model, "llama", composite, stages, 1, Plain));
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("qwen4exp")]
    public void LayerSplitUsesEveryNamedDeviceAndCannotReplaceConfiguredTensorParallelism(string arch)
    {
        const string composite = "cuda:0+cuda:1";
        string[] stages = ["cuda:0", "cuda:1"];
        Assert.Null(GgufRouteAdmission.Validate(Model, arch, composite, stages, 1, Plain));
        Assert.Null(GgufRouteAdmission.Validate(Model, arch, "cuda:0", stages, 1, Plain));
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, arch, composite, stages, 2, Plain));
    }

    [Theory]
    [InlineData("mamba", 2)]
    [InlineData("moss_vl", 2)]
    [InlineData("qwen4exp", 2)]
    [InlineData("llama", 3)]
    public void IncompatibleTensorParallelRanksDoNotFallBackToAnotherExecutor(string arch, int degree)
    {
        Assert.Throws<NotSupportedException>(() =>
            GgufRouteAdmission.Validate(Model, arch, "cuda:0", ["cuda:0", "cuda:1"], degree, Plain));
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("granitemoe")]
    public void PlainCpuModelsRefuseAnImageWithoutItsProjectorEvenWithoutALimit(string arch)
    {
        Assert.Null(GgufRouteAdmission.Validate(Model, arch, "cpu", [], 1, Plain));
        NotSupportedException missing = Assert.Throws<NotSupportedException>(() =>
            GgufRouteAdmission.Validate(Model, arch, "cpu", [], 1, Image));
        Assert.Contains("image projector", missing.Message);
        TextDeviceSlot warm = new() { LoadedPath = Model };
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, arch, "cpu", [], 1, Image, warm));
        TextRequest limited = Plain with { Memory = new() { RamLimit = "8GiB" } };
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, arch, "cpu", [], 1, limited, warm));
        warm.LoadedPath = "other.gguf";
        Assert.Null(GgufRouteAdmission.Validate(Model, arch, "cpu", [], 1, limited, warm));
    }

    [Fact]
    public void ProjectorAndVideoWorkRequireTheMatchingExecutor()
    {
        TextRequest capped = Image with { Memory = new() { VramLimit = "8GiB" } };
        Assert.Null(GgufRouteAdmission.Validate(Model, "qwen35moe", "cuda:0", [], 1, capped));
        Assert.Null(GgufRouteAdmission.Validate(Model, "qwen35", "vulkan:1", [], 1, capped));
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, "qwen4exp", "cuda:0", [], 1, capped));
        TextRequest video = Plain with
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "describe",
                VideoFrames = [new TimedImage { Image = Pixel, TimestampSeconds = 0 }] }],
        };
        Assert.NotNull(GgufRouteAdmission.Validate(Model, "moss_vl", "cuda:0", [], 1, video));
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, "llama", "cuda:0", [], 1, video));
    }

    [Fact]
    public void ALoadedProjectionCountsEvenOnATextOnlyRequest()
    {
        TextRequest capped = Plain with { Memory = new() { RamReserve = "1GiB" } };
        TextDeviceSlot warm = new()
        {
            LoadedPath = Model, VisionPath = "mmproj.gguf",
            PlannedPlacement = new(TextPlacementMode.Gpu, true, ["cuda:0"], 0, 10, 20, "text only"),
        };
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate(Model, "llama", "cuda:0", [], 1, capped, warm));
        Assert.Null(GgufRouteAdmission.Validate(Model, "qwen4exp", "cuda:0", [], 1, capped, warm));
        Assert.Null(GgufRouteAdmission.Validate("other.gguf", "llama", "cuda:0", [], 1, capped, warm));
    }

    [Fact]
    public void LegacyDeviceChecksInspectTheBoundOrdinalOnlyForTheMatchingSlot()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, RankedVulkan>();
        TextDeviceSlot warm = new() { LoadedPath = Model, Backend = backend };
        TextRequest restricted = Plain with { Memory = new() { Devices = ["vulkan:0"] } };
        Assert.Throws<ArgumentException>(() => GgufRouteAdmission.Validate(Model, "llama", "vulkan:0", [], 1, restricted, warm));
        warm.PlannedPlacement = new(TextPlacementMode.Gpu, true, ["vulkan:0"], 0, 10, 20, "bare selector");
        Assert.Throws<ArgumentException>(() => GgufRouteAdmission.Validate(Model, "qwen35", "vulkan:0", [], 1, restricted, warm));
        Assert.NotNull(GgufRouteAdmission.Validate("other.gguf", "llama", "vulkan:0", [], 1, restricted, warm));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MossVlPreviewAndLoadRejectTheSameUnsupportedRequestBeforeReadingAnyWeights(bool split)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory("hartsy-gguf-policy-");
        try
        {
            string path = Path.Combine(root.FullName, "text.gguf");
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", "moss_vl");
                writer.Flush();
            }
            using InferenceEngine engine = new("cpu", new EngineOptions { Memory = split ? null : new() { MultiGpu = "off", VramLimit = "1" } });
            ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
            TextRequest input = Plain with
            {
                Device = split ? "cuda:61330+cuda:61331" : "cuda:61330",
                MaxTokens = 1, Messages = [new TextMessage { Role = TextRole.User, Content = "hello" }],
                Memory = new() { VramLimit = "auto" },
            };
            NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
                engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1) { Text = input }));
            NotSupportedException execution = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(spec, input));
            Assert.Contains("moss_vl", execution.Message);
            Assert.Equal(preview.Message, execution.Message);
            Assert.Null(((TextService)engine.Text).SlotFor(input.Device)?.Backend);
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    public class RankedVulkan : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Vulkan(1),
            "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
