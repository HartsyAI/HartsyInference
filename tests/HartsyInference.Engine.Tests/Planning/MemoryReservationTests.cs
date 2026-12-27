using System.Reflection;
using System.Runtime.CompilerServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class MemoryReservationTests
{
    [Fact]
    public void ConfiguredLimitIncludesTheDeficitAndAnExactThreshold()
    {
        string message = MemoryReservation.LimitReason("Host RAM", 3L << 30, 512L << 20);
        Assert.Contains("3.00 GiB", message);
        Assert.Contains("512.00 MiB", message);
        Assert.Contains("2.50 GiB", message);
        Assert.Contains($"{3L << 30:N0} bytes", message);
    }

    [Fact]
    public void FailedMultiDeviceClaimLeavesEveryResourceUnchanged()
    {
        string first = Guid.NewGuid().ToString();
        string second = Guid.NewGuid().ToString();
        using MemoryReservation held = MemoryReservation.Acquire([new MemoryClaim(second, 60, 100)]);
        Assert.Throws<OutOfVramException>(() => MemoryReservation.Acquire(
            [new MemoryClaim(first, 50, 100), new MemoryClaim(second, 41, 100)]));
        Assert.Equal(100L, MemoryReservation.Available(first, 100));
        Assert.Equal(40L, MemoryReservation.Available(second, 100));
    }

    [Fact]
    public void AMeasuredAllocationStopsCountingAgainstTheNextFreeReading()
    {
        string resource = Guid.NewGuid().ToString();
        using MemoryReservation held = MemoryReservation.Acquire([new MemoryClaim(resource, 75, 100)]);
        held.Materialized(resource, 45);
        Assert.Equal(25L, MemoryReservation.Available(resource, 55));
        using MemoryReservation sibling = MemoryReservation.Acquire([new MemoryClaim(resource, 25, 55)]);
        held.Dispose();
        held.Dispose();
        Assert.Equal(30L, MemoryReservation.Available(resource, 55));
    }

    [Fact]
    public void ChangedFreeMemoryIsRecheckedWithoutDoubleChargingTheHolder()
    {
        string resource = Guid.NewGuid().ToString();
        using MemoryReservation a = MemoryReservation.Acquire([new MemoryClaim(resource, 55, 100)]);
        using MemoryReservation b = MemoryReservation.Acquire([new MemoryClaim(resource, 35, 100)]);
        a.Recheck(resource, 90);
        Assert.Throws<OutOfVramException>(() => a.Recheck(resource, 89));
        b.Dispose();
        a.Recheck(resource, 55);
    }

    [Fact]
    public void OnlyCompetingHostClaimsThatPreventAnOtherwisePossibleFitAreTransient()
    {
        using MemoryReservation first = MemoryReservation.Acquire([new MemoryClaim("host", 60, 100)]);
        OutOfHostMemoryException busy = Assert.Throws<OutOfHostMemoryException>(() =>
            MemoryReservation.Acquire([new MemoryClaim("host", 41, 100)]));
        Assert.True(busy.BlockedByReservation);
        using MemoryReservation second = MemoryReservation.Acquire([new MemoryClaim("host", 40, 100)]);
        Assert.True(Assert.Throws<OutOfHostMemoryException>(() => second.Recheck("host", 40)).BlockedByReservation);
        Assert.False(Assert.Throws<OutOfHostMemoryException>(() => second.Recheck("host", 39)).BlockedByReservation);
        first.Dispose();
        second.Recheck("host", 40);
    }

    [Fact]
    public void ASharedPoolIsChargedOnceForAllOfItsConsumers()
    {
        string pool = Guid.NewGuid().ToString();
        Assert.Throws<OutOfVramException>(() => MemoryReservation.Acquire(
            [new MemoryClaim(pool, 40, 70), new MemoryClaim(pool, 40, 100)]));
        Assert.Equal(70L, MemoryReservation.Available(pool, 70));
        using MemoryReservation held = MemoryReservation.Acquire([new MemoryClaim(pool, 40, null), new MemoryClaim(pool, 30, 70)]);
        Assert.Equal(0L, MemoryReservation.Available(pool, 70));
        Assert.Null(MemoryReservation.Available(pool, null));
    }

    [Fact]
    public void CancellationAndFailureReturnPendingBytes()
    {
        string resource = Guid.NewGuid().ToString();
        Assert.Throws<OperationCanceledException>(() => MemoryReservation.Acquire(
            [new MemoryClaim(resource, 10, 10)], new CancellationToken(canceled: true)));
        Assert.Throws<InvalidOperationException>((Action)(() =>
        {
            using MemoryReservation held = MemoryReservation.Acquire([new MemoryClaim(resource, 10, 10)]);
            throw new InvalidOperationException("injected construction failure");
        }));
        Assert.Equal(10L, MemoryReservation.Available(resource, 10));
    }

    [Fact]
    public async Task ConcurrentAdmissionsCannotPromiseTheSameBytesTwice()
    {
        string resource = Guid.NewGuid().ToString();
        MemoryReservation?[] winners = new MemoryReservation?[16];
        try
        {
            await Task.WhenAll(Enumerable.Range(0, winners.Length).Select(index => Task.Run(() =>
            {
                try
                {
                    winners[index] = MemoryReservation.Acquire([new MemoryClaim(resource, 11, 100)]);
                }
                catch (OutOfVramException rejected)
                {
                    Assert.True(rejected.RetryCannotHelp);
                }
            })));
            Assert.Equal(9, winners.Count(static lease => lease is not null));
            Assert.Equal(1L, MemoryReservation.Available(resource, 100));
        }
        finally
        {
            foreach (MemoryReservation? lease in winners) lease?.Dispose();
        }
        Assert.Equal(100L, MemoryReservation.Available(resource, 100));
    }

    [Fact]
    public void LiveRoomSelectsStreamingWhenTheResidentPeakOnlyFitsThePhysicalCard()
    {
        string resource = Guid.NewGuid().ToString();
        MemoryPolicy policy = new();
        MemoryEstimate estimate = new()
        {
            FamilyId = "test",
            Accuracy = MemoryEstimateAccuracy.Recipe,
            Phases = [new MemoryPhase(MemoryComponent.Denoiser, 80, 10, 30, Streamable: true)],
        };
        MemoryFit Fit(long room)
        {
            long capacity = RecipeMemoryAdmission.Capacity(100, policy, resource, room);
            return MemoryFitJudge.Judge(estimate, VramPolicy.For(VramTier.Auto), true, capacity, capacity, static _ => true);
        }

        Assert.Equal(MemoryFitVerdict.Resident, Fit(100).Verdict);
        using MemoryReservation sibling = MemoryReservation.Acquire([new MemoryClaim(resource, 25, 100)]);
        Assert.Equal(MemoryFitVerdict.Streamed, Fit(100).Verdict);
        Assert.Equal(MemoryFitVerdict.Infeasible, Fit(60).Verdict);
        // Acquisition rechecks the raw reading exactly once, so the final 40 bytes fit.
        using MemoryReservation held = MemoryReservation.Acquire([new MemoryClaim(resource, 40, 65)]);
        Assert.Equal(0L, RecipeMemoryAdmission.Capacity(100, policy, resource, 65));
    }

    [Fact]
    public void StoragePermissionControlsWhetherReclaimableCgroupPagesCanBeUsedForLoad()
    {
        HostMemoryReading cgroup = new(100, 20, null) { AnonymousRoomBytes = 60 };
        Assert.Equal(60L, cgroup.LoadRoom(allowStorage: true));
        Assert.Equal(20L, cgroup.LoadRoom(allowStorage: false));
        Assert.Equal(20L, (cgroup with { AnonymousRoomBytes = null }).LoadRoom(allowStorage: true));
        Assert.Equal(0L, (cgroup with { AnonymousRoomBytes = 0 }).LoadRoom(allowStorage: true));
    }

    [Fact]
    public void ComponentOnCpuCannotSilentlyDisableGpuLimits()
    {
        PlacementConfig placement = new() { VaeDevice = "cpu" };
        MemoryPolicy policy = new() { VramLimit = "1GiB" };
        Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.ValidatePlacement(policy, "cuda:0", placement));
    }

    [Fact]
    public void ExplicitRecipeRestrictionsApplyToCachedAndFreshGenerationLevers()
    {
        MemoryPolicy engine = new() { CpuOffload = "off", VramReserve = "3GiB" };
        MemoryPolicy request = new() { Retention = "unload", Prefetch = "off", VramReserve = "1GiB" };
        VramOverrides? policy = RecipeMemoryAdmission.Overrides(engine, request, null);
        Assert.NotNull(policy);
        Assert.Equal(LeverState.Off, policy.WeightStreaming);
        Assert.Equal(LeverState.Off, policy.ActivationOffload);
        Assert.Equal(0, policy.PrefetchAhead);
        Assert.Equal(3L << 30, policy.HeadroomBytes);
        Assert.Equal(LeverState.On, policy.FreeAfterGeneration);
        Assert.Throws<ArgumentException>(() => RecipeMemoryAdmission.Overrides(engine, request,
            new VramOverrides { WeightStreaming = LeverState.On }));
    }

    [Fact]
    public async Task BreakingVideoStreamReleasesTheProducerReservationBeforeThePipelineLease()
    {
        string resource = Guid.NewGuid().ToString();
        TaskCompletionSource<long?> remaining = new(TaskCreationOptions.RunContinuationsAsynchronously);
        using StreamingPipeline pipeline = new();
        PipelineLease lease = new("test", _ => remaining.TrySetResult(MemoryReservation.Available(resource, 100)));
        VideoEffectiveSettings settings = new()
        {
            Width = 1, Height = 1, Frames = 2, Fps = 1, Steps = 1, CfgScale = 1, Seed = 1,
            ReferenceSizing = VideoReferenceSizing.Native, LockedFields = VideoLockedFields.None,
        };
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(10));
        await foreach (VideoFrame frame in VideoFrameStream.Produce(pipeline, new VideoRequest { Prompt = "" }, settings, null,
            lease, ct => MemoryReservation.Acquire([new MemoryClaim(resource, 35, 100)], ct), timeout.Token))
        {
            Assert.Equal(0, frame.Index);
            Assert.Equal(65L, MemoryReservation.Available(resource, 100));
            break;
        }
        Assert.Equal(100L, await remaining.Task.WaitAsync(timeout.Token));
    }

    private sealed class StreamingPipeline : IVideoRecipePipeline
    {
        public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel) => throw new NotSupportedException();

        public async IAsyncEnumerable<VideoFrame> GenerateFramesAsync(VideoRequest request, VideoEffectiveSettings settings,
            IProgress<StepPreview>? progress, [EnumeratorCancellation] CancellationToken cancel)
        {
            yield return new VideoFrame { Width = 1, Height = 1, Rgb = [0, 0, 0], Index = 0 };
            await Task.Delay(Timeout.InfiniteTimeSpan, cancel);
        }

        public void Dispose() { }
    }

    [Fact]
    public void MissingDeviceRoomIsDistinctFromACompletelyUsedCard()
    {
        IBackend missing = DispatchProxy.Create<IBackend, GateBackend>();
        Assert.Null(RecipeMemoryAdmission.DeviceRoom(missing, new MemoryPolicy(), 0));
        Assert.Equal(0L, RecipeMemoryAdmission.Capacity(100, new MemoryPolicy(), "cuda:12345", 0));
        Assert.Equal(100L, RecipeMemoryAdmission.Capacity(100, new MemoryPolicy(), "cuda:12345", null));
    }

    [Fact]
    public async Task RepeatingOneGpuCannotSatisfyAForcedAudioSplit()
    {
        AudioRuntime runtime = new(new MemoryPolicy { Mode = "split" });
        IBackend gpu = DispatchProxy.Create<IBackend, GateBackend>();
        AudioJob job = new(runtime.Mdx, "duplicate-stage");
        await Assert.ThrowsAsync<NotSupportedException>(() => runtime.RunAsync(gpu, job, static _ => Task.FromResult(7),
            CancellationToken.None, [gpu]));
    }

    [Fact]
    public async Task CancelledAudioGateWaitDoesNotLeakItsEngineLock()
    {
        if (EngineKnobs.SameGpuConcurrent.Value) return;
        AudioRuntime runtime = new();
        AudioJob job = new(runtime.Mdx, "gate-cancel");
        IBackend gpu = DispatchProxy.Create<IBackend, GateBackend>();
        using CancellationTokenSource cancelled = new();
        using (DeviceGate.AcquireForCudaOrdinal(GateBackend.Ordinal))
        {
            Task<int> blocked = runtime.RunAsync(gpu, job, static _ => Task.FromResult(7), cancelled.Token);
            Assert.False(blocked.IsCompleted);
            cancelled.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => blocked);
        }
        using CpuBackend cpu = new();
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(5));
        Assert.Equal(7, await runtime.RunAsync(cpu, job, static _ => Task.FromResult(7), timeout.Token));
    }

    [Fact]
    public async Task UnloadAfterAudioGenerationPreservesPinnedRunners()
    {
        using CpuBackend cpu = new();
        AudioRuntime runtime = new(new MemoryPolicy { Retention = "unload" });
        AudioRunnerCache<MemoryStream> cache = new("test");
        AudioJob job = new(cache, "channel");
        Task<MemoryStream> Run(CancellationToken cancel) => cache.GetOrLoadAsync(job.Key, _ => Task.FromResult(new MemoryStream()), cancel);
        using (cache.Pin(job.Key))
        {
            MemoryStream leased = await runtime.RunAsync(cpu, job, Run, CancellationToken.None);
            Assert.True(leased.CanRead);
            Assert.True(cache.IsResident(job.Key));
        }
        MemoryStream released = await runtime.RunAsync(cpu, job, Run, CancellationToken.None);
        Assert.False(released.CanRead);
        Assert.False(cache.IsResident(job.Key));
    }

    [Fact]
    public async Task AudioEffectsRespectDisabledCpuFallback()
    {
        using CpuBackend cpu = new();
        IBackend gpu = DispatchProxy.Create<IBackend, GateBackend>();
        int attempts = 0;
        await Assert.ThrowsAsync<OutOfVramException>(() => FxService.WithCpuFallbackAsync<int>(gpu, cpu, device =>
        {
            attempts++;
            Assert.Same(gpu, device);
            throw new OutOfVramException(4096, 0);
        }, CancellationToken.None, new MemoryPolicy { CpuFallback = "off" }));
        Assert.Equal(1, attempts);
    }

    [Fact]
    public async Task AudioPolicyCanDisableRetryBeforeAnyOutput()
    {
        using CpuBackend cpu = new();
        AudioRuntime runtime = new(new MemoryPolicy { AllowFallback = false });
        int attempts = 0;
        await Assert.ThrowsAsync<OutOfVramException>(() => runtime.RunAsync<int>(cpu, new AudioJob(runtime.Mdx, "retry-policy"), _ =>
        {
            attempts++;
            throw new OutOfVramException(4096, 0);
        }, CancellationToken.None));
        Assert.Equal(1, attempts);
    }

    [Fact]
    public void UnpinnedEngineSelectsAnAllowedDeviceWithoutChangingExplicitOrdinals()
    {
        MemoryPolicy policy = MemoryPolicy.Resolve(null, new MemoryPolicy { Devices = ["cuda:2", "cuda:1", "vulkan:3"] });
        Assert.Equal("cuda:2", MemoryDevices.Primary("auto", policy));
        Assert.Equal("cuda:1", MemoryDevices.Primary("cuda:1", policy));
        Assert.Equal("vulkan:3", MemoryDevices.Primary("vulkan", policy));
        Assert.Throws<ArgumentException>(() => MemoryDevices.Primary("cuda:0", policy));
        Assert.Throws<ArgumentException>(() => MemoryDevices.Primary("cpu", policy with { CpuCompute = "off" }));
    }

    [Theory]
    [InlineData("cuda")]
    [InlineData("vulkan")]
    public void ExplicitZeroOrdinalIsNeverRetargetedByAnAllowList(string backend)
    {
        EngineOptions options = new() { Memory = new MemoryPolicy { Devices = [$"{backend}:2", $"{backend}:0"] } };
        using InferenceEngine engine = new(backend, 0, options);
        Assert.Equal($"{backend}:0", engine.BackendSelector);
        options.Memory = new MemoryPolicy { Devices = [$"{backend}:2"] };
        Assert.Throws<ArgumentException>(() => new InferenceEngine(backend, 0, options));
    }

    [Fact]
    public void SecondaryComponentCannotBypassAllowedDevices()
    {
        PlacementConfig placement = new() { VaeDevice = "cuda:1" };
        MemoryPolicy policy = MemoryPolicy.Resolve(new MemoryPolicy { Devices = ["cuda:0"] }, null);
        Assert.Throws<ArgumentException>(() => RecipeMemoryAdmission.ValidatePlacement(policy, "cuda:0", placement));
    }

    /// <summary>A synthetic ordinal that never opens a device context.</summary>
    public class GateBackend : DispatchProxy
    {
        internal const int Ordinal = 61005;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            targetMethod?.Name == "get_Device" ? DeviceKind.Cuda(Ordinal) : throw new NotSupportedException(targetMethod?.Name);
    }
}
