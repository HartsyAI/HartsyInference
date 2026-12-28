using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Duo;
using HartsyInference.Engine.Tests.PlacementChecks;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>Music admission with a fake runner. No model files or device drivers are needed.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MusicMemoryTests
{
    private static ModelSpec Spec(string family) => new() { Requested = family, Modality = Modality.Music };

    private static MusicRequest Request(MemoryPolicy? memory = null) => new() { Prompt = "test", Memory = memory };

    private sealed class Runner : IMusicRunner
    {
        public int SampleRate => 8000;
        internal int Calls { get; private set; }
        internal bool Disposed { get; private set; }

        public MusicAudio Synthesize(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        {
            Calls++;
            return MusicAudio.Mono([0.5f, -0.5f]);
        }

        public ScorePlanResult? PlanScore(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel) => null;
        public ScorePlanResult? Budget(MusicRequest request) => null;
        public void Dispose() => Disposed = true;
    }

    [Theory]
    [InlineData("musicgen")]
    [InlineData("stableaudio")]
    public async Task CpuRechecksWarmPolicyAndReleasesOnlyAfterAcceptedRun(string family)
    {
        using InferenceEngine engine = new("cpu");
        engine.MusicInternal.MusicGenInventoryReader = static () => null;
        Runner runner = new();
        int loads = 0;
        ((MusicService)engine.Music).RunnerLoader = (_, _, _, _) =>
        {
            loads++;
            return Task.FromResult<IMusicRunner>(runner);
        };
        ModelSpec spec = Spec(family);
        await engine.Music.GenerateAsync(spec, Request());
        MusicRequest capped = Request(new MemoryPolicy { RamLimit = "1GiB", Retention = "unload" });
        NotSupportedException preview = Assert.Throws<NotSupportedException>(() => engine.Music.Validate(spec, capped));
        NotSupportedException actual = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Music.GenerateAsync(spec, capped));
        Assert.Contains("host", preview.Message);
        Assert.Equal(preview.Message, actual.Message);
        Assert.False(runner.Disposed);
        Assert.Equal(1, runner.Calls);

        await engine.Music.GenerateAsync(spec, Request(new MemoryPolicy
        {
            RamReserve = "0", VramReserve = "8GiB", VramLimit = "1", Retention = "unload", Prefetch = "off",
        }));
        Assert.Equal(1, loads);
        Assert.Equal(2, runner.Calls);
        Assert.True(runner.Disposed);
    }

    [Fact]
    public void EngineRestrictionsSurviveRequestOverrides()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions
        {
            Memory = new MemoryPolicy { RamReserve = "1", CpuFallback = "off" },
        });
        Assert.Throws<ArgumentException>(() => engine.Music.Validate(Spec("musicgen"), Request(new MemoryPolicy { CpuFallback = "on" })));
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec("musicgen"), Request(new MemoryPolicy { RamReserve = "0" })));
    }

    [Fact]
    public void CpuAndPrimaryRestrictionsAreAppliedToTheEngineDevice()
    {
        using InferenceEngine engine = new("cpu");
        Assert.Throws<ArgumentException>(() => engine.Music.Validate(Spec("stableaudio"), Request(new MemoryPolicy { CpuCompute = "off" })));
        Assert.Throws<ArgumentException>(() => engine.Music.Validate(Spec("musicgen"), Request(new MemoryPolicy { PrimaryDevice = "cuda:1" })));
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec("musicgen"), Request(new MemoryPolicy { StorageOffload = "off" })));
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec("musicgen"), Request(new MemoryPolicy { Prefetch = "on" })));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task GpuMusicDoesNotUseFolderSizeAsAHardBound(bool engineCap)
    {
        DuoTrackingDevice device = new(new CpuBackend(), DeviceKind.Cuda(0));
        MemoryPolicy cap = new() { VramLimit = "64GiB" };
        using InferenceEngine engine = new(device.Backend, "cpu", new EngineOptions { Memory = engineCap ? cap : null });
        ((MusicService)engine.Music).RunnerLoader = (_, _, _, _) => throw new InvalidOperationException("Unexpected load");
        MemoryPolicy zero = new() { RamReserve = "0", VramReserve = "0" };
        ModelSpec spec = Spec("stableaudio");
        if (!engineCap) engine.Music.Validate(spec, Request(zero));
        MusicRequest request = Request(engineCap ? zero : cap);
        NotSupportedException preview = Assert.Throws<NotSupportedException>(() => engine.Music.Validate(spec, request));
        Assert.Contains("VRAM", preview.Message);
        NotSupportedException run = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Music.GenerateAsync(spec, request));
        Assert.Equal(preview.Message, run.Message);
    }

    [Fact]
    public void ShardsAreCheckedOnlyForLoadersThatUseThem()
    {
        DuoTrackingDevice device = new(new CpuBackend(), DeviceKind.Cuda(0));
        using InferenceEngine engine = new(device.Backend, "cpu", new EngineOptions
        {
            Placement = new PlacementConfig { ShardDevices = ["cuda:0", "cuda:99"] },
        });
        MusicRequest request = Request(new MemoryPolicy { Devices = ["cuda:0"] });
        engine.Music.Validate(Spec("musicgen"), request);
        Assert.Throws<ArgumentException>(() => engine.Music.Validate(Spec("yue"), request));
        Assert.Throws<ArgumentException>(() => engine.Music.Validate(Spec("yue"), Request(new MemoryPolicy { MultiGpu = "off" })));
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec("musicgen"), Request(new MemoryPolicy { Mode = "split" })));
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec("yue"), Request(new MemoryPolicy { CpuOffload = "off" })));
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec("yue"), Request(new MemoryPolicy { VramReserve = "1" })));
    }
}
