using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>The Vulkan API enumerates devices by ordinal, while its physical identity is the GPU's UUID or name.</summary>
public sealed class MemoryDeviceSelectorTests
{
    private static readonly MemoryPolicy Allowed = new() { Devices = ["vulkan:61329"], PrimaryDevice = "vulkan:61329" };
    private static readonly MemoryPolicy Excluded = new() { Devices = ["vulkan:0"] };
    private static readonly ModelSpec Image = new() { Requested = "unused", Modality = Modality.Image };

    [Theory]
    [InlineData("cuda")]
    [InlineData("cuda:0")]
    public void CanonicalZeroKeepsConfiguredRanks(string selector)
    {
        using InferenceEngine engine = new(selector, new EngineOptions
        {
            Placement = new() { ShardDevices = ["cuda:0", "cuda:1"], TensorParallelDegree = 2 },
        });
        TextService service = (TextService)engine.Text;
        Assert.Equal("cuda:0", service.NormalizeDeviceKey(null));
        Assert.Equal(["cuda:0", "cuda:1"], service.ResolveShardDevices(service.NormalizeDeviceKey(null)));
        Assert.Empty(service.ResolveShardDevices("cuda:1"));
    }

    [Fact]
    public void RankedTextAndExplicitZeroUseDifferentSlots()
    {
        using InferenceEngine engine = new(DispatchProxy.Create<IBackend, VulkanDevice>(), "vulkan");
        TextService text = (TextService)engine.Text;
        Assert.Equal("vulkan:61329", text.NormalizeDeviceKey(null));
        Assert.Equal("vulkan:61329", text.NormalizeDeviceKey("vulkan"));
        Assert.Equal("vulkan:0", text.NormalizeDeviceKey("vulkan:0"));
        Requests.TextRequest request = new() { Device = "vulkan", Messages = [], Memory = Allowed };
        Assert.Equal("vulkan:61329", text.ResolveAuto(null, request, preview: true).Device);
        Assert.Throws<ArgumentException>(() => text.ResolveAuto(null, request with { Memory = Excluded }, preview: false));
        Assert.NotSame(text.EnsureSlot(null), text.EnsureSlot("vulkan:0"));
        using InferenceEngine pinned = new("vulkan:0");
        Assert.Equal("vulkan:0", ((TextService)pinned.Text).NormalizeDeviceKey(null));
    }

    [Theory]
    [InlineData("vulkan")]
    [InlineData("auto")]
    public void RankedDeviceDeterminesAdmissionForBothRecipesAndPrimaryModels(string selector)
    {
        using InferenceEngine engine = new(DispatchProxy.Create<IBackend, VulkanDevice>(), selector);
        Assert.Equal("vulkan:61329", engine.PlacementSelector);
        RecipeMemoryAdmission.ValidatePlacement(Allowed, engine.PlacementSelector, PlacementConfig.Single);
        PrimaryModelAdmission.Validate(engine, Modality.Vision, Allowed);
        Assert.Throws<ArgumentException>(() =>
            RecipeMemoryAdmission.ValidatePlacement(Excluded, engine.PlacementSelector, PlacementConfig.Single));
        Assert.Throws<ArgumentException>(() => PrimaryModelAdmission.Validate(engine, Modality.Embedding, Excluded));
    }

    [Fact]
    public void BoundDeviceMatchesAnExplicitOrdinalButKeepsItsPhysicalReservationKey()
    {
        IBackend backend = DispatchProxy.Create<IBackend, VulkanDevice>();
        using InferenceEngine engine = new(backend, "vulkan:61329", new EngineOptions { Memory = Allowed });
        Assert.Equal("vulkan:device-uuid", engine.DeviceKey);
        PrimaryModelAdmission.Validate(engine, Modality.Embedding, null);
        Assert.Null(RecipeMemoryAdmission.Admit(Image, new(1, 1), default, default, backend, Allowed,
            PlacementConfig.Single, cached: true, idleBytes: 0, CancellationToken.None, _ => backend));
        Assert.Throws<ArgumentException>(() =>
            RecipeMemoryAdmission.Admit(Image, new(1, 1), default, default, backend, Excluded,
                PlacementConfig.Single, cached: true, idleBytes: 0, CancellationToken.None, _ => backend));
        using MemoryReservation claim = MemoryReservation.Acquire([new MemoryClaim(engine.DeviceKey, 40, 100)]);
        Assert.Equal(60L, RecipeMemoryAdmission.Capacity(100, Allowed, backend.DeviceKey, 100));
        Assert.Equal(100L, MemoryReservation.Available(engine.PlacementSelector, 100));
    }

    [Fact]
    public void AnExplicitComponentOrdinalReusesTheRankedGpuAndDoesNotAliasZero()
    {
        IBackend backend = DispatchProxy.Create<IBackend, VulkanDevice>();
        using InferenceEngine engine = new(backend, "vulkan", new EngineOptions { Memory = new() { MultiGpu = "off" } });
        Assert.Same(backend, engine.EnsureBackend("vulkan"));
        Assert.Same(backend, engine.EnsureBackend("vulkan:61329"));
        Assert.Throws<ArgumentException>(() => engine.EnsureBackend("vulkan:0"));
    }

    [Fact]
    public async Task AudioPrimaryAndStagesUseOrdinalAllowLists()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, VulkanDevice>();
        AudioRuntime allowed = new(Allowed with { Retention = "keep" });
        AudioRuntime denied = new(Excluded);
        Assert.Equal(7, await allowed.RunAsync(backend, new AudioJob(allowed.Mdx, "audio"),
            static _ => Task.FromResult(7), CancellationToken.None, [backend]));
        await Assert.ThrowsAsync<ArgumentException>(() => denied.RunAsync(backend, new AudioJob(denied.Mdx, "audio"),
            static _ => Task.FromResult(7), CancellationToken.None));
    }

    [Fact]
    public void ActualPrimaryMustMatchEvenWhenBothOrdinalsAreAllowed()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, VulkanDevice>();
        MemoryPolicy other = new() { Devices = ["vulkan:0", "vulkan:61329"], PrimaryDevice = "vulkan:0" };
        Assert.Throws<ArgumentException>(() => MemoryDevices.ValidateBackend(backend, other));
    }

    public class VulkanDevice : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Vulkan(61329),
            "get_DeviceKey" => "vulkan:device-uuid",
            "GetVramInfo" => (0L, 0L),
            "FreeActivations" or "TrimMemoryPool" or "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
