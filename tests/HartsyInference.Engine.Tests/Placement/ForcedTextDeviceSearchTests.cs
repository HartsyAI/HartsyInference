using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class ForcedTextDeviceSearchTests : IDisposable
{
    private const long GiB = 1L << 30;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
    private static readonly MemoryPolicy Allowed = new() { Devices = ["cuda:0", "vulkan:4", "cuda:2"] };

    public ForcedTextDeviceSearchTests()
    {
        using GgufWriter writer = new(_path);
        writer.SetMetadata("general.architecture", "qwen35moe");
        writer.Flush();
    }

    public void Dispose() => File.Delete(_path);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AutoRetainsTheCpuAlternativeIncludingAZeroCommitReading(bool fits)
    {
        using InferenceEngine engine = new("auto", new EngineOptions { Memory = Allowed });
        TextRequest work = new() { Messages = [] };
        TextPlacement Forecast(string key, TextRequest _) => key == "cpu"
            ? new(TextPlacementMode.Cpu, fits, [key], 0, 0, 0, "CPU alternative")
                { HostRequiredBytes = 20, HostAvailableBytes = 30, CommitBytes = 10, CommitAvailableBytes = fits ? 10 : 0 }
            : new(TextPlacementMode.Gpu, false, [key], 0, 140, 120, "VRAM shortage");
        foreach (bool preview in new[] { true, false })
        {
            TextRequest result = ((TextService)engine.Text).ResolveAuto(_path, work, preview, Forecast);
            Assert.Equal(["cuda:0", "cuda:2", "cpu"], result.AutoCandidates.Select(x => x.Primary));
            Assert.Equal(fits, result.AutoCandidates[^1].Feasible);
            Assert.Equal(fits ? 10 : 0, result.AutoCandidates[^1].CommitAvailableBytes);
            Assert.Equal(fits, result.Device == "cpu");
        }
    }

    [Theory]
    [InlineData("gpu", true)]
    [InlineData("gpu", false)]
    [InlineData("offload", true)]
    [InlineData("offload", false)]
    public void PreviewAndLoadCanSelectAnotherCudaDeviceWithoutChangingExecutor(string placement, bool unavailable)
    {
        using InferenceEngine engine = unavailable
            ? new("auto", new EngineOptions { Memory = Allowed })
            : new("cuda");
        TextService service = (TextService)engine.Text;
        TextPlacementMode mode = TextPlacementModes.Parse(placement);
        TextRequest input = new()
        {
            Messages = [],
            Device = unavailable ? "auto" : null,
            Placement = unavailable ? null : placement,
            Memory = new MemoryPolicy
            {
                Mode = unavailable ? placement : null,
                Devices = unavailable ? null : Allowed.Devices,
                MultiGpu = "off",
                CpuCompute = placement == "gpu" ? "off" : null,
                CpuFallback = "off",
                ExpertCacheVram = placement == "offload" ? "1GiB" : null,
            },
        };
        HybridMemoryProfile facts = new(12 * GiB, 3 * GiB, GiB, 0, 2 * GiB, 10 * GiB, 0, 0, GiB, 0);
        TextPlacement Forecast(string key, TextRequest request)
        {
            Assert.Equal(placement, request.Placement);
            MemoryPolicy policy = Assert.IsType<MemoryPolicy>(request.Memory);
            Assert.False(policy.AllowsMultiGpu);
            Assert.False(policy.AllowsCpuFallback);
            if (mode == TextPlacementMode.Gpu) Assert.False(policy.AllowsCpuCompute);
            if (unavailable && key == "cuda:0")
                return TextPlacementProbe.UnavailablePrimary(key, mode, true, "Probe failed.", policy: policy);
            long room = key == "cuda:2" ? 32 * GiB : 2 * GiB;
            return TextPlacementProbe.PlanSnapshot(new(0, 0, 4, 0, 8192), facts,
                [new(key, room)], mode, policy, 32 * GiB, null, 16);
        }
        foreach (bool preview in new[] { true, false })
        {
            TextRequest result = service.ResolveAuto(_path, input, preview, Forecast);
            Assert.Equal("cuda:2", result.Device);
            Assert.Equal(placement, result.Placement);
            Assert.Equal(["cuda:0", "cuda:2"], result.AutoCandidates.Select(c => c.Primary));
            Assert.Equal([false, true], result.AutoCandidates.Select(c => c.Feasible));
            Assert.Equal(unavailable, result.AutoCandidates[0].TelemetryMissing);
            Assert.Equal(mode, result.AutoCandidates[1].Mode);
            Assert.Null(result.AutoFallbackReason);
        }
    }

    [Theory]
    [InlineData("gpu")]
    [InlineData("offload")]
    public void FailedForcedSearchRetainsPrimaryDiagnosticAndNeverAttemptsCpu(string placement)
    {
        using InferenceEngine engine = new("auto", new EngineOptions { Memory = Allowed });
        TextRequest input = new() { Messages = [], Placement = placement };
        TextPlacementMode mode = TextPlacementModes.Parse(placement);
        TextRequest result = ((TextService)engine.Text).ResolveAuto(_path, input, true,
            (key, request) => TextPlacementProbe.UnavailablePrimary(key, mode, true, "Probe failed.", policy: request.Memory));
        Assert.Equal("cuda:0", result.Device);
        Assert.Equal(["cuda:0", "cuda:2"], result.AutoCandidates.Select(c => c.Primary));
        Assert.Null(result.CpuRejection);
        Assert.Null(result.AutoFallbackReason);
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() =>
            TextPlacementProbe.UnavailablePrimary("cuda:0", mode, false, "Probe failed.", policy: result.Memory));
        Assert.Equal("CUDA device 'cuda:0' was not found; no placement can be planned. Probe failed.", error.Message);
        Assert.Equal(error.Message, result.AutoCandidates[0].Reason);
    }

    [Theory]
    [InlineData("cuda:0", null, null, "cuda:0")]
    [InlineData("cuda", "cuda:0", null, "cuda:0")]
    [InlineData("cuda", "cuda:2", null, "cuda:2")]
    [InlineData("cuda", null, "cuda:2", "cuda:2")]
    [InlineData("cuda", "cuda:0+cuda:2", null, "cuda:0+cuda:2")]
    public void ExplicitDevicesAreNotOptionalCandidates(string selector, string? device, string? primary, string expected)
    {
        using InferenceEngine engine = new(selector, new EngineOptions { Memory = Allowed with { PrimaryDevice = primary } });
        TextRequest input = new() { Messages = [], Placement = "gpu", Device = device };
        TextRequest result = ((TextService)engine.Text).ResolveAuto(_path, input, false, Unexpected);
        Assert.Equal(expected, result.Device);
        Assert.Empty(result.AutoCandidates);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void ConfiguredStagesNeverBecomeOptionalPrimaries(int degree)
    {
        using InferenceEngine engine = new("cuda", new EngineOptions
        {
            Placement = new PlacementConfig { ShardDevices = ["cuda:0", "cuda:2"], TensorParallelDegree = degree },
        });
        TextRequest input = new() { Messages = [], Memory = Allowed, Placement = "offload" };
        Assert.Empty(((TextService)engine.Text).ResolveAuto(_path, input, true, Unexpected).AutoCandidates);
    }

    [Fact]
    public void NoForcedSearchWithoutPermissionAndMultipleCudaAlternatives()
    {
        using InferenceEngine engine = new("cuda");
        TextService service = (TextService)engine.Text;
        TextRequest input = new() { Messages = [], Placement = "gpu" };
        foreach (MemoryPolicy policy in new[]
        {
            new MemoryPolicy(), Allowed with { AllowFallback = false }, Allowed with { PrimaryDevice = "cuda:2" },
            Allowed with { Devices = ["cuda:0", "vulkan:4"] },
        })
        {
            TextRequest result = service.ResolveAuto(_path, input with { Memory = policy }, false, Unexpected);
            Assert.Empty(result.AutoCandidates);
            Assert.Throws<HartsyInferenceException>(() => TextPlacementProbe.UnavailablePrimary(
                "cuda:0", TextPlacementMode.Gpu, true, null, policy: result.Memory));
        }
        Assert.Empty(service.ResolveAuto(_path, input with { Memory = Allowed, Placement = "split" }, true, Unexpected).AutoCandidates);
    }

    private static TextPlacement Unexpected(string key, TextRequest _) =>
        throw new InvalidOperationException($"Unexpected optional forecast on {key}.");
}
