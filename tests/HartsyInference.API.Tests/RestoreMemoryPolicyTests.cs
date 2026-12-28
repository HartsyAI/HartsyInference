using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.API.Tests;

public sealed class RestoreMemoryPolicyTests
{
    [Theory]
    [InlineData(0, null)]
    [InlineData(null, -1)]
    [InlineData(-1, -1)]
    public void RejectInvalidTargetsBeforeThePrecedingVideoStage(int? width, int? height)
    {
        using InferenceEngine engine = new("cpu");
        RestoreService service = Assert.IsType<RestoreService>(engine.Restore);
        Assert.Throws<ArgumentException>(() => service.ValidateMemory(
            new RestoreRequest { TargetWidth = width, TargetHeight = height }));
        Assert.Empty(service.DeviceBackends);
    }

    [Fact]
    public void NativeRestoreHonorsASecondaryDeviceWithoutInventingAnArea()
    {
        const string json = """
            {"model":"seedvr2-3b","request":{"device":"cuda:1","memory":{"devices":["cuda:1"],"cpuOffload":"off"}}}
            """;
        NativeRestoreRequest native = JsonSerializer.Deserialize<NativeRestoreRequest>(json, new JsonSerializerOptions(JsonSerializerDefaults.Web))!;
        MemoryPolicy server = new() { Devices = ["cuda:0", "cuda:1"] };
        RestoreRequest resolved = RestoreMemoryAdmission.Resolve(server, native.Request);
        Assert.Equal("cuda:1", resolved.Device);
        Assert.Null(resolved.TargetWidth);
        Assert.Null(resolved.TargetHeight);
        Assert.Equal(LeverState.Off, resolved.Vram!.WeightStreaming);
        Assert.Equal(LeverState.Off, resolved.Vram.ActivationOffload);
        Assert.Throws<ArgumentException>(() => RestoreMemoryAdmission.Resolve(server, native.Request with { Device = "cuda:0" }));
    }

    [Theory]
    [InlineData("cuda:1")]
    [InlineData("vulkan:0")]
    [InlineData("cpu")]
    [InlineData("cuda:0+cuda:1")]
    [InlineData("bogus")]
    public void ServerValidatesExplicitRestoreDevicesBeforeOpeningThem(string selector)
    {
        MemoryPolicy server = new() { Devices = ["cuda:0"], CpuCompute = "off" };
        using InferenceEngine engine = new("cuda:0", new EngineOptions { Memory = server });
        RestoreService service = Assert.IsType<RestoreService>(engine.Restore);
        Assert.Throws<ArgumentException>(() => service.ValidateMemory(new RestoreRequest { Device = selector }));
        Assert.Empty(service.DeviceBackends);
    }

    [Fact]
    public void AllowlistAndCpuDenialsAlsoApplyToTheEnginePrimary()
    {
        using InferenceEngine engine = new("cuda:0");
        RestoreService service = Assert.IsType<RestoreService>(engine.Restore);
        RestoreRequest request = new() { Memory = new MemoryPolicy { Devices = ["cuda:1"] } };
        Assert.Throws<ArgumentException>(() => service.ValidateMemory(request));
        service.ValidateMemory(request with { Device = "cuda:1" });
        Assert.Empty(service.DeviceBackends);
        using InferenceEngine cpu = new("cpu");
        Assert.Throws<ArgumentException>(() => Assert.IsType<RestoreService>(cpu.Restore).ValidateMemory(
            new RestoreRequest { Memory = new MemoryPolicy { CpuCompute = "off" } }));
    }

    [Fact]
    public void RestoreCannotOverrideServerPrimaryOrReenableStreaming()
    {
        MemoryPolicy server = new() { Devices = ["cuda:0", "cuda:1"], PrimaryDevice = "cuda:1", CpuOffload = "off" };
        RestoreRequest request = new() { TargetWidth = 320 };
        RestoreRequest resolved = RestoreMemoryAdmission.Resolve(server, request);
        Assert.Equal("cuda:1", resolved.Device);
        Assert.Equal(320, resolved.TargetWidth);
        Assert.Null(resolved.TargetHeight);
        Assert.Equal(LeverState.Off, resolved.Vram!.WeightStreaming);
        Assert.Throws<ArgumentException>(() => RestoreMemoryAdmission.Resolve(server, request with { Device = "cuda:0" }));
        Assert.Throws<ArgumentException>(() => RestoreMemoryAdmission.Resolve(server, request with
        {
            Vram = new VramOverrides { WeightStreaming = LeverState.On },
        }));
        Assert.Throws<ArgumentException>(() => RestoreMemoryAdmission.Resolve(server, request with
        {
            Memory = new MemoryPolicy { CpuOffload = "on" },
        }));
    }

    [Fact]
    public void AStreamingLeverCannotPromiseFullGpuResidency()
    {
        using InferenceEngine engine = new("cuda:0");
        RestoreService service = Assert.IsType<RestoreService>(engine.Restore);
        Assert.Throws<NotSupportedException>(() => service.ValidateMemory(
            new RestoreRequest { Memory = new MemoryPolicy { Mode = "gpu" } }));
        Assert.Throws<NotSupportedException>(() => service.ValidateMemory(
            new RestoreRequest { Device = "cuda:1", Memory = new MemoryPolicy { CpuOffload = "off" } }));
        service.ValidateMemory(new RestoreRequest { Device = "cpu", Memory = new MemoryPolicy { CpuOffload = "off" } });
        Assert.Empty(service.DeviceBackends);
    }

    [Fact]
    public void UnsupportedRestoreConstraintsFailWithOrWithoutServerInheritance()
    {
        MemoryPolicy[] unsupported =
        [
            new() { Mode = "split" }, new() { Mode = "offload" }, new() { SplitMode = "layer" },
            new() { StorageOffload = "off" }, new() { Prefetch = "off" }, new() { Retention = "keep" },
            new() { RamLimit = "1GiB" }, new() { VramLimit = "0" }, new() { PinnedRamLimit = "1MiB" },
            new() { RamReserve = "1GiB" }, new() { VramReserve = "1MiB" },
        ];
        foreach (MemoryPolicy limits in unsupported)
        {
            Assert.Throws<NotSupportedException>(() => RestoreMemoryAdmission.Resolve(limits, new RestoreRequest()));
            Assert.Throws<NotSupportedException>(() => RestoreMemoryAdmission.Resolve(null, new RestoreRequest { Memory = limits }));
        }
    }
}
