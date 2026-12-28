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

    private static Task KeepAsync(AudioRuntime runtime, IBackend device, MemoryStream storage)
    {
        AudioJob job = new(runtime.Tts, "kept") { Memory = new MemoryPolicy { Retention = "keep" } };
        return runtime.RunAsync(device, job, ct => runtime.Tts.GetOrLoadAsync(job.Key, _ => Fake(storage), ct),
            CancellationToken.None);
    }

    private static Task<ITtsRunner> Fake(MemoryStream storage) =>
        Task.FromResult<ITtsRunner>(new TtsRunner(24000, static (_, _) => [], storage));
}
