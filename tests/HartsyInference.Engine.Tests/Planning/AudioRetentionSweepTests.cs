using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>A GPU audio job can reach the general pressure sweep after its own host reservation.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class AudioRetentionSweepTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SwitchAndRetryPreserveKeptAndPinnedRunners(bool retry)
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioAdmissionTests.AudioDevice gpu = (AudioAdmissionTests.AudioDevice)device;
        gpu.Total = gpu.Free = 64L << 30;
        AudioRuntime runtime = new() { HostRoomProbe = static () => 64L << 30 };
        using MemoryStream kept = new(), pinned = new(), idle = new();
        await KeepAsync(runtime, device, kept);
        await runtime.Tts.GetOrLoadAsync("pinned", _ => Fake(pinned), CancellationToken.None);
        using IDisposable pin = runtime.Tts.Pin("pinned");
        await runtime.Tts.GetOrLoadAsync("idle", _ => Fake(idle), CancellationToken.None);

        if (!retry) gpu.Free = 0;
        int attempts = 0;
        AudioJob incoming = new(runtime.DeFormer, "local")
        {
            ReadProfile = static () => new AudioLoadProfile(100, 0, 0, 0),
            HostWindow = new AudioHostWindow(static () => new HostMemoryReading(1000, 500, 500),
                static profile => profile with { ForwardWorkspaceBytes = 20 }, supportsGpu: true),
        };
        await runtime.RunWithLoadAsync(device, incoming, (_, loaded) =>
        {
            loaded();
            attempts++;
            Assert.True(kept.CanRead);
            Assert.True(pinned.CanRead);
            if (retry && attempts == 1)
            {
                Assert.True(idle.CanRead);
                throw new OutOfVramException("Smallest plan.") { RetryCannotHelp = true };
            }
            Assert.False(idle.CanRead);
            return Task.FromResult(0);
        }, CancellationToken.None);

        Assert.Equal(retry ? 2 : 1, attempts);
        Assert.True(runtime.Tts.IsResident("kept"));
        Assert.True(runtime.Tts.IsResident("pinned"));
        Assert.False(runtime.Tts.IsResident("idle"));
        runtime.UnloadAll();
        Assert.False(kept.CanRead);
        Assert.False(pinned.CanRead);
    }

    [Fact]
    public async Task KeptRunnerAloneCannotJustifyRetryButExplicitUnloadStillWorks()
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioRuntime runtime = new() { HostRoomProbe = static () => 64L << 30 };
        using MemoryStream kept = new();
        await KeepAsync(runtime, device, kept);
        int attempts = 0;
        await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync<int>(device, new(runtime.DeFormer, "local"), _ =>
        {
            attempts++;
            throw new OutOfVramException("Smallest plan.") { RetryCannotHelp = true };
        }, CancellationToken.None));
        Assert.Equal(1, attempts);
        Assert.True(kept.CanRead);

        AudioJob unload = new(runtime.Tts, "kept") { Memory = new MemoryPolicy { Retention = "unload" } };
        await runtime.RunAsync(device, unload, _ => Task.FromResult(0), CancellationToken.None);
        Assert.False(kept.CanRead);
        Assert.False(runtime.Tts.IsResident("kept"));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RejectedColdAdmissionLeavesNoProfileDeviceCreditOrHostLease(bool stream)
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        ((AudioAdmissionTests.AudioDevice)device).Free = 59;
        AudioRuntime runtime = new() { HostRoomProbe = static () => 64L << 30 };
        AudioJob job = new(runtime.Tts, "changed-file:123")
        {
            Memory = new MemoryPolicy { VramLimit = "100" },
            ReadProfile = static () => new AudioLoadProfile(0, 10, 60, 0),
            HostWindow = Window(500),
        };
        async Task Run()
        {
            if (stream)
            {
                await foreach (int item in runtime.RunStreamAsync<int>(device, job,
                    _ => throw new InvalidOperationException("Unexpected stream."), CancellationToken.None))
                    Assert.Fail($"Unexpected item {item}.");
            }
            else
            {
                await runtime.RunAsync<int>(device, job, _ => throw new InvalidOperationException("Unexpected load."),
                    CancellationToken.None);
            }
        }
        await Assert.ThrowsAsync<OutOfVramException>(Run);
        Assert.False(runtime.Tts.IsResident(job.Key));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        Assert.Equal(100L, MemoryReservation.Available(device.DeviceKey, 100));

        // An independently published runner has no inventory and must not inherit the refused forecast.
        using MemoryStream storage = new();
        await runtime.Tts.GetOrLoadAsync(job.Key, _ => Fake(storage), CancellationToken.None);
        (bool Cached, long ForecastBytes, long? HeldBytes) preview =
            runtime.PreviewWeights(new AudioJob(runtime.Tts, job.Key), out AudioLoadProfile? profile)!.Value;
        Assert.Null(profile);
        Assert.Equal(0L, preview.ForecastBytes);
        Assert.Null(preview.HeldBytes);
        runtime.UnloadAll();
    }

    [Fact]
    public async Task RefusedWarmWindowPreservesTheUnprojectedRunnerInventory()
    {
        using IBackend device = DispatchProxy.Create<IBackend, AudioAdmissionTests.AudioDevice>();
        AudioRuntime runtime = new() { HostRoomProbe = static () => 64L << 30 };
        using MemoryStream storage = new();
        AudioLoadProfile weights = new(0, 10, 60, 0);
        AudioJob job = new(runtime.Tts, "warm") { ReadProfile = () => weights, HostWindow = Window(500) };
        await runtime.RunAsync(device, job, ct => runtime.Tts.GetOrLoadAsync(job.Key, _ => Fake(storage), ct),
            CancellationToken.None);
        AudioJob refusal = job with { Memory = new MemoryPolicy { Retention = "unload" }, HostWindow = Window(19) };
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            runtime.RunAsync(device, refusal, _ => Task.FromResult(0), CancellationToken.None));

        (bool Cached, long ForecastBytes, long? HeldBytes) preview =
            runtime.PreviewWeights(new AudioJob(runtime.Tts, job.Key), out AudioLoadProfile? profile)!.Value;
        Assert.True(preview.Cached);
        Assert.Same(weights, profile);
        Assert.Equal(60L, preview.ForecastBytes);
        Assert.True(storage.CanRead);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        runtime.UnloadAll();
    }

    [Fact]
    public async Task CleanupFailureAfterUnloadDoesNotProtectTheNextRunnerAtTheSameKey()
    {
        using IBackend device = DispatchProxy.Create<IBackend, CleanupFailureDevice>();
        AudioRuntime runtime = new() { HostRoomProbe = static () => 64L << 30 };
        using MemoryStream kept = new(), replacement = new();
        await KeepAsync(runtime, device, kept);
        ((CleanupFailureDevice)device).Fail = true;
        AudioJob unload = new(runtime.Tts, "kept") { Memory = new MemoryPolicy { Retention = "unload" } };
        await runtime.RunAsync(device, unload, _ => Task.FromResult(0), CancellationToken.None);
        Assert.False(kept.CanRead);

        ((CleanupFailureDevice)device).Fail = false;
        await runtime.Tts.GetOrLoadAsync(unload.Key, _ => Fake(replacement), CancellationToken.None);
        await runtime.RunAsync(device, new AudioJob(runtime.DeFormer, "next"), _ => Task.FromResult(0), CancellationToken.None);
        Assert.False(replacement.CanRead);
        Assert.False(runtime.Tts.IsResident(unload.Key));
    }

    private static AudioHostWindow Window(long room) => new(() => new HostMemoryReading(1000, room, 500),
        static profile => profile with { ForwardWorkspaceBytes = 20 }, supportsGpu: true);

    public class CleanupFailureDevice : AudioAdmissionTests.AudioDevice
    {
        internal bool Fail { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            Fail && targetMethod?.Name == "FreeActivations" ? throw new InvalidOperationException("Cleanup failed.")
                : base.Invoke(targetMethod, args);
    }

    private static Task KeepAsync(AudioRuntime runtime, IBackend device, MemoryStream storage)
    {
        AudioJob job = new(runtime.Tts, "kept") { Memory = new MemoryPolicy { Retention = "keep" } };
        return runtime.RunAsync(device, job, ct => runtime.Tts.GetOrLoadAsync(job.Key, _ => Fake(storage), ct),
            CancellationToken.None);
    }

    private static Task<ITtsRunner> Fake(MemoryStream storage) =>
        Task.FromResult<ITtsRunner>(new TtsRunner(24000, static (_, _) => [], storage));
}
