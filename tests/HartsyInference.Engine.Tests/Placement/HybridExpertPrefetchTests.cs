using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Runs actual admission and eviction against an immediate-completion device cache.</summary>
public sealed class HybridExpertPrefetchTests : IDisposable
{
    private readonly List<Tensor> _weights = [];
    private readonly TestCache _cache = new();

    [Fact]
    public void DisabledPrefetchSkipsColdSeedingAndWarmAdmissionsWithoutRemovingExistingHits()
    {
        using MoeExpertOffload offload = Create(new NullRunner());
        MemoryPolicy disabled = MemoryPolicy.Resolve(new MemoryPolicy { Prefetch = "off" }, null);
        ExpertOffloadSetup.ApplyPrefetch(offload, disabled);
        offload.Seed([(0, 4)], 4);
        offload.AfterLayer([new ExpertKey(0, 0)]);
        Assert.Empty(_weights);
        Assert.Equal(0, _cache.Stats.Prefetches);

        ExpertOffloadSetup.ApplyPrefetch(offload, MemoryPolicy.Resolve(null, null));
        offload.AfterLayer([new ExpertKey(0, 0)]);
        Assert.Equal(1, _cache.Stats.ResidentExperts);

        ExpertOffloadSetup.ApplyPrefetch(offload, MemoryPolicy.Resolve(null, disabled));
        offload.AfterLayer([new ExpertKey(0, 1)]);
        Assert.Equal(1, _cache.Stats.Prefetches);
        Assert.Equal(1, _cache.Stats.ResidentExperts);
        _cache.Release(_cache.Acquire([new ExpertKey(0, 0)]));
        Assert.Equal(1, _cache.Stats.Hits);
    }

    [Fact]
    public void DeviceOnlyExecutionStillUploadsTheRequestedExpert()
    {
        using MoeExpertOffload offload = Create(null);
        ExpertOffloadSetup.ApplyPrefetch(offload, new MemoryPolicy { Prefetch = "off" });
        ExpertKey key = new(0, 2);
        List<ExpertKey> admitted = [];
        Assert.Equal(1, offload.AdmitNow([key], admitted));
        Assert.Equal(key, Assert.Single(admitted));
        Assert.Equal(1, _cache.Stats.ResidentExperts);
    }

    [Fact]
    public void EachWarmStageHonorsTheResolvedPolicyAndResumesAdmissionsWhenAllowed()
    {
        using TestCache second = new();
        using MoeExpertOffload firstStage = Create(new NullRunner());
        using MoeExpertOffload secondStage = Create(new NullRunner(), second);
        TextDeviceSlot slot = new();
        slot.ExpertOffloads.AddRange([firstStage, secondStage]);
        MemoryPolicy server = new() { Prefetch = "off" };
        TextService.ApplyExpertPrefetch(slot, MemoryPolicy.Resolve(server, new() { Prefetch = "auto" }));
        foreach (MoeExpertOffload stage in slot.ExpertOffloads)
        {
            stage.Seed([(0, 4)], 4);
            stage.AfterLayer([new ExpertKey(0, 0)]);
            Assert.Equal(0, stage.CacheBase.Stats.Prefetches);
        }
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(server, new() { Prefetch = "on" }));
        TextService.ApplyExpertPrefetch(slot, MemoryPolicy.Resolve(null, null));
        foreach (MoeExpertOffload stage in slot.ExpertOffloads)
        {
            stage.AfterLayer([new ExpertKey(0, 0)]);
            Assert.Equal(1, stage.CacheBase.Stats.Prefetches);
        }
    }

    [Fact]
    public void ForcedPrefetchNeedsAnExecutableExpertCacheDuringSearchAndReuse()
    {
        MemoryPolicy enabled = new() { Prefetch = "on" };
        TextRequest request = new() { Messages = [], Memory = enabled, Placement = "auto" };
        TextPlacement offload = new(TextPlacementMode.Offload, true, ["cuda:0"], 1L << 30, 1, 2, "Fits") { CpuExperts = true };
        TextPlacement split = offload with
        {
            Mode = TextPlacementMode.Split, Devices = ["cuda:0", "cuda:1"],
            Qwen4Stages = new([], [true, false], [1L << 30, 0], [], [], 0),
        };
        foreach (TextPlacement valid in new[] { offload, split })
        {
            Assert.Same(valid, ExpertOffloadSetup.CheckPrefetch(valid, enabled));
            TextService.ValidateReuse(valid, enabled, request);
        }
        foreach (TextPlacement unsupported in new[]
        {
            offload with { Mode = TextPlacementMode.Gpu }, offload with { CpuExperts = false },
            offload with { ExpertBudgetBytes = 1 }, split with { Qwen4Stages = null },
        })
        {
            Assert.False(ExpertOffloadSetup.CheckPrefetch(unsupported, enabled, autoCandidate: true).Feasible);
            Assert.Throws<NotSupportedException>(() => ExpertOffloadSetup.CheckPrefetch(unsupported, enabled));
            Assert.Throws<NotSupportedException>(() => TextService.ValidateReuse(unsupported, enabled, request));
            Assert.Same(unsupported, ExpertOffloadSetup.CheckPrefetch(unsupported, new() { Prefetch = "off" }));
        }
        Assert.False(TextService.ScheduledRouteAllowed(request, false));
        Assert.False(TextService.ScheduledRouteAllowed(request with { Memory = new() { Prefetch = "off" } }, false));
        Assert.True(TextService.ScheduledRouteAllowed(request with { Memory = null }, false));
    }

    [Fact]
    public void ForcedPrefetchIsRejectedForHostOnlyAndUnprofiledRoutes()
    {
        TextRequest request = new() { Messages = [], Memory = new() { Prefetch = "on" } };
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate("model.gguf", "llama", "cpu", [], 1, request));
        Assert.Throws<NotSupportedException>(() => GgufRouteAdmission.Validate("model.gguf", "nanbeige", "cuda:0", [], 1, request));
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        Assert.Throws<NotSupportedException>(() => service.ResolveAuto(AppContext.BaseDirectory, request, preview: true));
        Assert.Throws<NotSupportedException>(() => service.ResolveAuto(AppContext.BaseDirectory, request, preview: false));
    }

    [Fact]
    public void DensePreloadChecksCancellationBetweenGroupsInOneBackendCall()
    {
        using CancellationTokenSource cancel = new();
        using IBackend backend = DispatchProxy.Create<IBackend, UploadBackend>();
        UploadBackend uploads = (UploadBackend)backend;
        uploads.AfterGroup = cancel.Cancel;
        OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
            ExpertOffloadSetup.PreloadDense(backend, [[], [], []], cancel.Token));
        Assert.Equal(cancel.Token, error.CancellationToken);
        Assert.Equal(1, uploads.Groups);
        Assert.Throws<OperationCanceledException>(() => ExpertOffloadSetup.PreloadDense(backend, [[]], cancel.Token));
        Assert.Equal(1, uploads.Calls);
    }

    [Fact]
    public void InterruptedSplitDrainsTheSeededStageAndReleasesEveryBackendOnce()
    {
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        IBackend previous = DispatchProxy.Create<IBackend, UploadBackend>();
        IBackend current = DispatchProxy.Create<IBackend, UploadBackend>();
        ((UploadBackend)previous).OnDispose = () =>
        {
            if (_cache.Drained) ((UploadBackend)previous).DrainedBeforeClose = true;
            throw new InvalidOperationException("stage cleanup failed");
        };
        TextDeviceSlot slot = new() { Backend = current, ExtraStageBackends = [previous] };
        MoeExpertOffload offload = Create(new NullRunner());
        slot.ExpertOffloads.Add(offload);
        offload.Seed([(0, 4)], 2);

        service.RollbackQwen4Split(slot);
        service.RollbackQwen4Split(slot);
        Assert.Empty(slot.ExpertOffloads);
        Assert.Equal(2, _cache.Evictions);
        Assert.True(((UploadBackend)previous).DrainedBeforeClose);
        Assert.Equal(1, ((UploadBackend)previous).Disposals);
        Assert.Equal(1, ((UploadBackend)current).Disposals);
        Assert.Null(slot.Backend);
        Assert.Null(slot.ExtraStageBackends);
    }

    public class UploadBackend : DispatchProxy
    {
        internal Action? AfterGroup { get; set; }
        internal Action? OnDispose { get; set; }
        internal bool DrainedBeforeClose { get; set; }
        internal bool Retaining { get; private set; } = true;
        internal int Calls { get; private set; }
        internal int Groups { get; private set; }
        internal int Disposals { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_CacheWeightCasts": return Retaining;
                case "set_CacheWeightCasts": Retaining = (bool)args![0]!; return null;
                case nameof(IBackend.PreloadWeightGroups):
                    Calls++;
                    foreach (IReadOnlyList<Tensor> _ in (IEnumerable<IReadOnlyList<Tensor>>)args![0]!)
                    {
                        Groups++;
                        AfterGroup?.Invoke();
                    }
                    return null;
                case nameof(IDisposable.Dispose):
                    Disposals++;
                    OnDispose?.Invoke();
                    return null;
                default: throw new InvalidOperationException(targetMethod?.Name);
            }
        }
    }

    [Fact]
    public void CancellationWithinOneLayerStopsBeforeAnotherUploadAndDisposalDrainsThePartialSeed()
    {
        using CancellationTokenSource cancel = new();
        _cache.OnUpload = cancel.Cancel;
        using (MoeExpertOffload offload = Create(new NullRunner()))
        {
            Assert.Throws<OperationCanceledException>(() => offload.Seed([(0, 4)], 4, cancel.Token));
            Assert.Equal(1, _cache.Stats.ResidentExperts);
            Assert.Equal(1, _cache.Stats.Prefetches);
        }
        Assert.Equal(1, _cache.Evictions);
        Assert.True(_cache.Drained);
    }

    private MoeExpertOffload Create(IExpertHostRunner? host, TestCache? cache = null)
    {
        MoeExpertOffload offload = new(cache ?? _cache, host, new DecayedLfuHysteresisPolicy(0.99, 0.25));
        offload.RegisterLayer(0, 4, key => new ExpertWeights(key, Matrix(), Matrix(), Matrix()));
        return offload;

        ExpertMatrix Matrix()
        {
            Tensor tensor = new(new TensorShape(2, 2), DType.F32);
            _weights.Add(tensor);
            return new ExpertMatrix(tensor);
        }
    }

    public void Dispose()
    {
        _cache.Dispose();
        foreach (Tensor tensor in _weights) tensor.Dispose();
    }

    private sealed class NullRunner : IExpertHostRunner
    {
        public void Run(ExpertProgram program, ExpertKey key, ReadOnlySpan<float> x, int rows, Span<float> y) => y.Clear();
    }

    private sealed class TestCache() : ExpertCacheBase(4096)
    {
        internal Action? OnUpload { get; set; }
        internal int Evictions { get; private set; }
        internal bool Drained { get; private set; }

        protected override object? BeginUpload(ExpertWeights weights)
        {
            OnUpload?.Invoke();
            return null;
        }

        protected override void AwaitUpload(object pending) { }
        protected override void Evict(ExpertWeights weights) => Evictions++;
        protected override object RecordFence() => 1;
        protected override bool IsFenceDone(object fence) => true;
        protected override void WaitFence(object fence) { }
        protected override void DestroyFence(object fence) { }
        protected override void Drain() => Drained = true;
    }
}
