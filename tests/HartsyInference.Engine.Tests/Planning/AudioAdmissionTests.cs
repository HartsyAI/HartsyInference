using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning.Memory;
using Xunit;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Checks shared audio admission for ordinary requests, warm runners and explicitly pinned leases.</summary>
public sealed class AudioAdmissionTests
{
    [Theory]
    [InlineData("unload")]
    [InlineData("vram-limit")]
    [InlineData("vram-reserve")]
    [InlineData("ram-limit")]
    [InlineData("ram-reserve")]
    [InlineData("pinned-limit")]
    public async Task ExplicitLeaseRejectsUnsupportedLimitsBeforeLoading(string option)
    {
        MemoryPolicy policy = option switch
        {
            "unload" => new() { Retention = "unload" },
            "vram-limit" => new() { VramLimit = "80" },
            "vram-reserve" => new() { VramReserve = "80" },
            "ram-limit" => new() { RamLimit = "80" },
            "ram-reserve" => new() { RamReserve = "80" },
            "pinned-limit" => new() { PinnedRamLimit = "80" },
            _ => throw new ArgumentOutOfRangeException(nameof(option)),
        };
        AudioRuntime runtime = new(policy);
        using IBackend device = DispatchProxy.Create<IBackend, AudioDevice>();
        AudioRunnerCache<MemoryStream> cache = new("test");
        int loads = 0;
        await Assert.ThrowsAsync<NotSupportedException>(() => runtime.OpenLeaseAsync(device, cache, "runner", _ =>
        {
            loads++;
            return Task.FromResult(new MemoryStream());
        }, _ => new ProbeLease(runtime, cache), CancellationToken.None, estimateWeightBytes: static () => 10));
        Assert.Equal(0, loads);
        Assert.False(cache.IsPinned("runner"));
        Assert.False(cache.IsResident("runner"));
    }

    [Fact]
    public async Task AutomaticRetentionStillPermitsExplicitLeases()
    {
        AudioRuntime runtime = new();
        using CpuBackend cpu = new();
        AudioRunnerCache<MemoryStream> cache = new("test");
        using (await runtime.OpenLeaseAsync(cpu, cache, "runner", _ => Task.FromResult(new MemoryStream()),
            _ => new ProbeLease(runtime, cache), CancellationToken.None))
        {
            Assert.True(cache.IsPinned("runner"));
        }
        Assert.False(cache.IsPinned("runner"));
        Assert.True(cache.Unload("runner"));
    }

    [Fact]
    public async Task WarmRunnerRechecksReserveIncludingOtherClaimsWithoutChargingWeightsTwice()
    {
        AudioRuntime runtime = new(new MemoryPolicy { VramReserve = "40", VramLimit = "60" });
        using IBackend device = DispatchProxy.Create<IBackend, AudioDevice>();
        AudioDevice gpu = (AudioDevice)device;
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob job = new(cache, "runner", static () => 60);
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(10));
        int calls = 0;
        Task<MemoryStream> Run() => runtime.RunAsync(device, job, ct =>
        {
            calls++;
            return cache.GetOrLoadAsync(job.Key, _ =>
            {
                gpu.Free = 40;
                return Task.FromResult(new MemoryStream());
            }, ct);
        }, timeout.Token);

        using MemoryStream first = await Run();
        using (MemoryReservation claim = MemoryReservation.Acquire([new MemoryClaim(device.DeviceKey, 1, gpu.Free)]))
        {
            await Assert.ThrowsAsync<OutOfVramException>(Run);
        }
        gpu.Total = 0;
        await Assert.ThrowsAsync<NotSupportedException>(Run);
        gpu.Total = 100;
        gpu.Free = 0;
        await Assert.ThrowsAsync<OutOfVramException>(Run);
        gpu.Free = 40;
        Assert.Same(first, await Run());
        Assert.Equal(2, calls);
    }

    [Fact]
    public async Task WarmRunnerCannotIgnoreMeasuredOverrunOfForecast()
    {
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "30" });
        using IBackend device = DispatchProxy.Create<IBackend, AudioDevice>();
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob job = new(cache, "runner", static () => 20);
        using MemoryStream first = await runtime.RunAsync(device, job, ct => cache.GetOrLoadAsync(job.Key, _ =>
        {
            ((AudioDevice)device).Free = 60;
            return Task.FromResult(new MemoryStream());
        }, ct), CancellationToken.None);
        await Assert.ThrowsAsync<OutOfVramException>(() =>
            runtime.RunAsync(device, job, _ => Task.FromResult(1), CancellationToken.None));
    }

    private sealed class ProbeLease(AudioRuntime runtime, IAudioRunnerCache cache) : AudioRunnerLease(runtime, cache, "runner");

    /// <summary>Local device readings in bytes. No native context is opened.</summary>
    public class AudioDevice : DispatchProxy
    {
        internal long Total { get; set; } = 100;
        internal long Free { get; set; } = 100;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(61027),
            "get_DeviceKey" => "cuda:61027",
            "GetVramInfo" => (Free, Total),
            "FreeActivations" or "FreeAllDeviceMemory" or "TrimMemoryPool" or "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
