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

    [Theory]
    [InlineData(0, 60, 100)]
    [InlineData(25, 60, 75)]
    [InlineData(60, 60, 40)]
    [InlineData(67, 67, 40)]
    public void WeightPeakAndFreshRoomAreDifferentForWarmRunners(long held, long peak, long required)
    {
        Assert.Equal((peak, required), AudioRuntime.PlanDeviceWeights(60, held, 40));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(25)]
    public async Task CachedRunnerReuploadsOnlyItsMissingWeightsAndProtectsTheReserve(long held)
    {
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "60", VramReserve = "40" });
        using IBackend device = DispatchProxy.Create<IBackend, AudioDevice>();
        AudioDevice gpu = (AudioDevice)device;
        AudioRunnerCache<MemoryStream> cache = new("test");
        int estimates = 0, calls = 0;
        AudioJob job = new(cache, "runner", () => { estimates++; return 60; });
        Task<MemoryStream> Run() => runtime.RunAsync(device, job, async ct =>
        {
            calls++;
            Assert.Null(runtime.PreviewWeights(job));
            // The whole remaining budget, including headroom, is protected during both calls.
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, gpu.Free));
            return await cache.GetOrLoadAsync(job.Key, _ =>
            {
                gpu.Free -= held;
                return Task.FromResult(new MemoryStream());
            }, ct);
        }, CancellationToken.None);

        using MemoryStream first = await Run();
        Assert.Equal(held, runtime.PreviewWeights(job)!.Value.HeldBytes);
        Assert.Equal(1, estimates);
        gpu.Free--;
        await Assert.ThrowsAsync<OutOfVramException>(Run);
        gpu.Free++;
        Assert.Same(first, await Run());
        Assert.Equal(1, estimates);
        Assert.Equal(2, calls);
        Assert.Equal(gpu.Free, MemoryReservation.Available(device.DeviceKey, gpu.Free));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task InterruptedFirstCallKeepsOnlyTheCurrentRunnerCredit(bool cancelled)
    {
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "60", VramReserve = "40" });
        using IBackend device = DispatchProxy.Create<IBackend, AudioDevice>();
        AudioDevice gpu = (AudioDevice)device;
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob job = new(cache, "runner", static () => 60);
        using CancellationTokenSource stop = new();
        using MemoryStream runner = new();
        using IDisposable pin = cache.Pin(job.Key);
        async Task<int> Interrupted(CancellationToken ct)
        {
            await cache.GetOrLoadAsync(job.Key, _ => Task.FromResult(runner), ct);
            gpu.Free = 65;
            if (cancelled) stop.Cancel();
            ct.ThrowIfCancellationRequested();
            throw new InvalidDataException("failed after loading");
        }
        Task<int> First() => runtime.RunAsync(device, job, Interrupted, stop.Token);
        if (cancelled) await Assert.ThrowsAnyAsync<OperationCanceledException>(First);
        else await Assert.ThrowsAsync<InvalidDataException>(First);
        Assert.True(cache.IsPinned(job.Key));
        Assert.Equal(35L, runtime.PreviewWeights(job)!.Value.HeldBytes);
        Assert.Equal(gpu.Free, MemoryReservation.Available(device.DeviceKey, gpu.Free));

        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(10));
        MemoryStream next = await runtime.RunAsync(device, job,
            ct => cache.GetOrLoadAsync(job.Key, _ => throw new InvalidOperationException("unexpected reload"), ct), timeout.Token);
        Assert.Same(runner, next);
    }

    [Fact]
    public async Task StoppedStreamWithMissingTelemetryKeepsTheForecastWithoutReplayingAnItem()
    {
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "60", VramReserve = "40" });
        using IBackend device = DispatchProxy.Create<IBackend, AudioDevice>();
        AudioDevice gpu = (AudioDevice)device;
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob job = new(cache, "runner", static () => 60);
        using MemoryStream runner = new();
        int starts = 0;
        async IAsyncEnumerable<int> First([System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct)
        {
            starts++;
            await cache.GetOrLoadAsync(job.Key, _ => Task.FromResult(runner), ct);
            gpu.Total = 0;
            yield return 1;
            throw new InvalidOperationException("stream should have stopped");
        }
        await foreach (int item in runtime.RunStreamAsync(device, job, First, CancellationToken.None))
        {
            Assert.Equal(1, item);
            break;
        }
        (bool Cached, long ForecastBytes, long? HeldBytes) preview = runtime.PreviewWeights(job)!.Value;
        Assert.True(preview.Cached);
        Assert.Equal(60L, preview.ForecastBytes);
        Assert.Null(preview.HeldBytes);
        gpu.Total = 100;
        gpu.Free = 99;
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(10));
        Task<int> Next() => runtime.RunAsync(device, job, _ => Task.FromResult(2), timeout.Token);
        await Assert.ThrowsAsync<OutOfVramException>(Next);
        gpu.Free = 100;
        Assert.Equal(2, await Next());
        Assert.Equal(1, starts);
        Assert.Equal(100L, MemoryReservation.Available(device.DeviceKey, gpu.Free));
    }

    [Fact]
    public async Task AReloadNeverCreditsAnEarlierRunnersDeviceAllocation()
    {
        AudioRuntime runtime = new(new MemoryPolicy { VramLimit = "60", VramReserve = "40" });
        using IBackend device = DispatchProxy.Create<IBackend, AudioDevice>();
        AudioDevice gpu = (AudioDevice)device;
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob job = new(cache, "runner", static () => 60);
        (bool Cached, long ForecastBytes, long? HeldBytes) cold = runtime.PreviewWeights(job)!.Value;
        Assert.False(cold.Cached);
        Assert.Equal(60L, cold.ForecastBytes);
        Assert.Null(cold.HeldBytes);

        using MemoryStream first = await runtime.RunAsync(device, job, ct => cache.GetOrLoadAsync(job.Key, _ =>
        {
            gpu.Free = 40;
            return Task.FromResult(new MemoryStream());
        }, ct), CancellationToken.None);
        Assert.Equal(60L, runtime.PreviewWeights(job)!.Value.HeldBytes);
        Assert.True(cache.Unload(job.Key));
        gpu.Free = 100;
        using MemoryStream replacement = new();
        await Assert.ThrowsAsync<InvalidDataException>(() => runtime.RunAsync<int>(device, job, async ct =>
        {
            await cache.GetOrLoadAsync(job.Key, _ => Task.FromResult(replacement), ct);
            gpu.Total = 0;
            throw new InvalidDataException("failed with no post-run telemetry");
        }, CancellationToken.None));
        gpu.Total = 100;
        Assert.Null(runtime.PreviewWeights(job)!.Value.HeldBytes);
        gpu.Free = 40;
        await Assert.ThrowsAsync<OutOfVramException>(() =>
            runtime.RunAsync(device, job, _ => Task.FromResult(1), CancellationToken.None));
    }

    private sealed class ProbeLease(AudioRuntime runtime, IAudioRunnerCache cache) : AudioRunnerLease(runtime, cache, "runner");

    /// <summary>Local device readings in bytes. No native context is opened.</summary>
    public class AudioDevice : DispatchProxy
    {
        internal long Total { get; set; } = 100;
        internal long Free { get; set; } = 100;
        internal Func<object?>? OnTrim { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(61027),
            "get_DeviceKey" => "cuda:61027",
            "GetVramInfo" => (Free, Total),
            "TrimMemoryPool" => OnTrim?.Invoke(),
            "FreeActivations" or "FreeAllDeviceMemory" or "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
