using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Real GGUF mapping and tensor partitioning, with injected rank and communicator failures.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class TensorParallelLoadTests
{
    private static readonly TextRequest Request = new() { Messages = [], CacheWeightCasts = false };

    internal sealed class RecordingComm(int rankCount) : ICollectiveComm
    {
        internal string TransportName { get; init; } = "host-staged";
        internal Exception? TransportError { get; init; }
        internal Exception? DisposeError { get; init; }
        internal int Disposals { get; private set; }
        public int RankCount => rankCount;
        public string Transport => TransportError is null ? TransportName : throw TransportError;

        public void Dispose()
        {
            Disposals++;
            if (DisposeError is not null) throw DisposeError;
        }

        public void AllReduceSum(IReadOnlyList<Tensor> buffers) => throw new NotSupportedException();
        public void AllGather(IReadOnlyList<Tensor> sendBuffers, IReadOnlyList<Tensor> recvBuffers) => throw new NotSupportedException();
        public void AllToAll(IReadOnlyList<Tensor> sendBuffers, IReadOnlyList<Tensor> recvBuffers, long[,] elementCounts) =>
            throw new NotSupportedException();
    }

    public class Rank : DispatchProxy
    {
        internal static Rank Create() => (Rank)DispatchProxy.Create<IBackend, Rank>();
        internal Exception? DisposeError { get; set; }
        internal Action? AfterFirstUpload { get; set; }
        internal List<Tensor> Uploads { get; } = [];
        internal bool SourcesAliveAtTeardown { get; private set; }
        internal int Disposals { get; private set; }
        private bool _casts = true;

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_CacheWeightCasts": return _casts;
                case "set_CacheWeightCasts": _casts = (bool)args![0]!; return null;
                case nameof(IBackend.PreloadWeights):
                    foreach (Tensor weight in (IEnumerable<Tensor>)args![0]!)
                    {
                        Uploads.Add(weight);
                        if (Uploads.Count == 1) AfterFirstUpload?.Invoke();
                    }
                    return null;
                case nameof(IDisposable.Dispose):
                    Disposals++;
                    SourcesAliveAtTeardown = Uploads.All(t => t.AsReadOnlySpan<float>().Length > 0);
                    if (DisposeError is not null) throw DisposeError;
                    return null;
                default: throw new NotSupportedException(targetMethod?.Name);
            }
        }
    }

    [Theory]
    [InlineData("open")]
    [InlineData("connect")]
    [InlineData("preload")]
    [InlineData("publish")]
    public void FailureReleasesEveryAcquiredPartAndPreservesTheOriginalException(string fault)
    {
        using CpuReplacementTests.Fixture fixture = new(separateHead: false, allFloat: true, checkpointOnly: true);
        long before = MmapHandle.LiveMappedBytes;
        Rank first = Rank.Create(), last = Rank.Create();
        first.DisposeError = new InvalidOperationException("rank teardown");
        OutOfMemoryException primary = new("injected " + fault);
        RecordingComm comm = new(2)
        {
            TransportError = fault == "publish" ? primary : null,
            DisposeError = new InvalidOperationException("communicator teardown"),
        };
        if (fault == "preload") last.AfterFirstUpload = () => throw primary;
        IBackend Open(string key)
        {
            if (key == "first") return (IBackend)first;
            if (fault == "open") throw primary;
            return (IBackend)last;
        }
        Assert.Same(primary, Assert.Throws<OutOfMemoryException>(() =>
            TextService.LoadTensorParallel(fixture.Slot, fixture.Path, Request, ["first", "last"], Open,
                _ => fault == "connect" ? throw primary : comm, default)));

        Assert.Equal(1, first.Disposals);
        Assert.Equal(fault == "open" ? 0 : 1, last.Disposals);
        Assert.Equal(fault is "preload" or "publish" ? 1 : 0, comm.Disposals);
        if (fault == "preload") Assert.Single(last.Uploads);
        if (fault is "preload" or "publish")
        {
            Assert.NotEmpty(first.Uploads);
            Assert.True(first.SourcesAliveAtTeardown);
            Assert.True(last.SourcesAliveAtTeardown);
            AssertReleased(first, last);
        }
        AssertEmpty(fixture.Slot, before);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CancellationDuringEitherRankUploadPreventsHandoff(bool cancelFirst)
    {
        using CpuReplacementTests.Fixture fixture = new(separateHead: true, allFloat: true, checkpointOnly: true);
        long before = MmapHandle.LiveMappedBytes;
        using CancellationTokenSource cancellation = new();
        Rank first = Rank.Create(), last = Rank.Create();
        RecordingComm comm = new(2);
        (cancelFirst ? first : last).AfterFirstUpload = cancellation.Cancel;
        OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
            TextService.LoadTensorParallel(fixture.Slot, fixture.Path, Request, ["first", "last"],
                key => (IBackend)(key == "first" ? first : last), _ => comm, cancellation.Token));
        Assert.Equal(cancellation.Token, error.CancellationToken);
        Assert.Equal(cancelFirst, last.Uploads.Count == 0);
        Assert.Equal(1, first.Disposals);
        Assert.Equal(1, last.Disposals);
        Assert.Equal(1, comm.Disposals);
        AssertReleased(first, last);
        AssertEmpty(fixture.Slot, before);
    }

    [Fact]
    public void CompleteLoadTransfersOwnershipToTheSlot()
    {
        using CpuReplacementTests.Fixture fixture = new(separateHead: false, allFloat: true, checkpointOnly: true);
        long before = MmapHandle.LiveMappedBytes;
        Rank first = Rank.Create(), last = Rank.Create();
        RecordingComm comm = new(2);
        TextDeviceSlot slot = fixture.Slot;
        TextService.LoadTensorParallel(slot, fixture.Path, Request, ["first", "last"],
            key => (IBackend)(key == "first" ? first : last), _ => comm, default);
        try
        {
            Assert.Equal(fixture.Path, slot.LoadedPath);
            Assert.Same(first, slot.Backend);
            Assert.Same(last, Assert.Single(slot.ExtraStageBackends!));
            Assert.Same(comm, slot.TpComm);
            Assert.False(slot.CacheWeightCastsApplied);
            Assert.NotNull(slot.Pipeline);
            Assert.NotNull(slot.TpCheckpoint);
            Assert.Equal(2, slot.TpTransformer!.Degree);
            Assert.NotEmpty(first.Uploads);
            Assert.NotEmpty(last.Uploads);
            Assert.Equal(0, comm.Disposals + first.Disposals + last.Disposals);
            Assert.Equal(before + new FileInfo(fixture.Path).Length, MmapHandle.LiveMappedBytes);
        }
        finally
        {
            slot.TpComm?.Dispose();
            slot.Backend?.Dispose();
            slot.Backend = null;
            slot.ExtraStageBackends?[0].Dispose();
            slot.TpTransformer?.Dispose();
            slot.TpCheckpoint?.Dispose();
        }
        AssertReleased(first, last);
        Assert.Equal(before, MmapHandle.LiveMappedBytes);
    }

    [Fact]
    public void EveryFailedPartitionAllocationReleasesWidenedInputsAndRankCopies()
    {
        using CpuReplacementTests.Fixture fixture = new(separateHead: false, allFloat: true, checkpointOnly: true);
        using GgufLanguageModel.TpCheckpoint checkpoint = GgufLanguageModel.LoadForTensorParallel(fixture.Path);
        using CpuBackend first = new(), last = new();
        using HostStagedComm comm = new(2);
        TpPlacement placement = new([first, last], comm);
        TransformerConfig config = checkpoint.Config with { AttentionBias = true, RmsNormAddOne = true };
        using Tensor norm = new(new TensorShape(config.HiddenSize), DType.F16);
        using Tensor query = new(new TensorShape(config.QDim), DType.F16);
        using Tensor kv = new(new TensorShape(config.KvDim), DType.F16);
        norm.AsSpan<Half>().Fill((Half)0.5f);
        query.AsSpan<Half>().Fill((Half)2f);
        kv.AsSpan<Half>().Fill((Half)3f);
        const string prefix = "model.layers.0.self_attn.";
        Dictionary<string, Tensor> weights = new(checkpoint.Weights)
        {
            ["model.norm.weight"] = norm,
            [prefix + "q_proj.bias"] = query,
            [prefix + "k_proj.bias"] = kv,
            [prefix + "v_proj.bias"] = kv,
        };
        void Load()
        {
            using TensorParallelTransformer tp = new(config, placement);
            tp.LoadWeights(weights, "model");
            Assert.Equal(1.5f, tp.EnumerateRankWeights(0).First().AsReadOnlySpan<float>()[0]);
            Assert.Equal(3f, tp.EnumerateRankWeights(1).Last().AsReadOnlySpan<float>()[0]);
        }

        int events = TraceCopies(Load);
        Assert.True(events > 0);
        for (int at = 1; at <= events; at++) TraceCopies(Load, at);

        // A widened bias can also fail validation before the first destination exists.
        using Tensor odd = new(new TensorShape(3), DType.F16);
        odd.AsSpan<Half>().Fill((Half)4f);
        weights[prefix + "q_proj.bias"] = odd;
        TraceCopies(() => Assert.Throws<ArgumentException>(Load));
        Assert.Equal((Half)4f, odd.AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)0.5f, norm.AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)2f, query.AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)3f, kv.AsReadOnlySpan<Half>()[0]);
        Assert.All(checkpoint.Weights.Values, weight => Assert.False(weight.AsReadOnlySpan<float>().IsEmpty));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedForwardReleasesAllRankTemporariesWithoutAdvancingCaches(bool qkNorm)
    {
        using CpuReplacementTests.Fixture fixture = new(separateHead: false, allFloat: true, checkpointOnly: true);
        using GgufLanguageModel.TpCheckpoint checkpoint = GgufLanguageModel.LoadForTensorParallel(fixture.Path);
        using CpuBackend first = new(), last = new();
        using HostStagedComm comm = new(2);
        TransformerConfig config = checkpoint.Config with { QkNorm = qkNorm };
        using Tensor norm = new(new TensorShape(config.HeadDim), DType.F32);
        norm.AsSpan<float>().Fill(1f);
        Dictionary<string, Tensor> weights = new(checkpoint.Weights)
        {
            ["model.layers.0.self_attn.q_norm.weight"] = norm,
            ["model.layers.0.self_attn.k_norm.weight"] = norm,
        };
        using TensorParallelTransformer tp = new(config, new TpPlacement([first, last], comm));
        tp.LoadWeights(weights, "model");
        int Forward(int failAt)
        {
            KvCache[] caches = tp.CreateKvCaches();
            return TraceCopies(() =>
            {
                try { tp.ForwardTp([0], 0, caches).Dispose(); }
                finally
                {
                    // Appends can allocate cache pages lazily. Include their release in the trace.
                    int[] lengths = caches.Select(cache => cache.CurrentLength).ToArray();
                    foreach (KvCache cache in caches) cache.Dispose();
                    Assert.All(lengths, length => Assert.Equal(failAt == 0 ? 1 : 0, length));
                }
            }, failAt);
        }

        int total = Forward(0);
        // Cover creation and first host write separately, including every rank partial,
        // head permutation, cache copy, residual addition and final normalization.
        Assert.True(total > 0);
        for (int at = 1; at <= total; at++) Forward(at);
        Assert.Equal(1f, norm.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void FailedLogitProjectionReleasesOutputAndPreservesHiddenState()
    {
        using CpuReplacementTests.Fixture fixture = new(separateHead: false, allFloat: true, checkpointOnly: true);
        using GgufLanguageModel.TpCheckpoint checkpoint = GgufLanguageModel.LoadForTensorParallel(fixture.Path);
        using CpuBackend first = new(), last = new();
        using HostStagedComm comm = new(2);
        using TensorParallelTransformer tp = new(checkpoint.Config, new TpPlacement([first, last], comm));
        tp.LoadWeights(checkpoint.Weights, "model");
        using Tensor hidden = new(new TensorShape(1, 1, checkpoint.Config.HiddenSize), DType.F32);
        hidden.AsSpan<float>().Fill(1f);
        void Project() => tp.ProjectLogits(hidden, 1).Dispose();
        int total = TraceCopies(Project);
        Assert.True(total >= 2);
        for (int at = 1; at <= total; at++) TraceCopies(Project, at);
        Assert.Equal(1f, hidden.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void UnsafeSliceGeometryIsRejectedBeforeAnyCopy()
    {
        using Tensor scalar = new(new TensorShape(Array.Empty<long>()), DType.F32);
        using Tensor cube = new(new TensorShape(4, 4, 2), DType.F32);
        using Tensor matrix = new(new TensorShape(4, 4), DType.F32);
        using Tensor vector = new(new TensorShape(4), DType.F32);
        using Tensor overflow = new(new TensorShape(1L << 61, 4), DType.F32);
        int events = TraceCopies(() =>
        {
            Assert.Throws<ArgumentException>(() => TensorParallelTransformer.SliceOutRows(scalar, 0, 2, "q"));
            Assert.Throws<ArgumentException>(() => TensorParallelTransformer.SliceOutRows(cube, 0, 2, "q"));
            Assert.Throws<ArgumentException>(() => TensorParallelTransformer.SliceInCols(cube, 0, 2, "o"));
            Assert.Throws<ArgumentException>(() => TensorParallelTransformer.SliceInCols(vector, 0, 2, "o"));
            Assert.Throws<ArgumentOutOfRangeException>(() => TensorParallelTransformer.SliceInCols(matrix, -1, 2, "o"));
            Assert.Throws<ArgumentOutOfRangeException>(() => TensorParallelTransformer.SliceOutRows(matrix, 2, 2, "q"));
            Assert.Throws<ArgumentOutOfRangeException>(() => TensorParallelTransformer.SliceOutRows(matrix, 0, 0, "q"));
            Assert.Throws<OverflowException>(() => TensorParallelTransformer.SliceOutRows(overflow, 0, 2, "q"));
        }, forbidCopies: true);
        Assert.Equal(0, events);
    }

    private static int TraceCopies(Action action, int failAt = 0, bool forbidCopies = false)
    {
        // Stop before unsafe memory access even if a geometry guard regresses.
        CopyProbe probe = new(forbidCopies ? 1 : failAt);
        Assert.Null(Tensor.LifetimeProbe);
        Tensor.LifetimeProbe = probe;
        try
        {
            if (failAt == 0) action();
            else Assert.Same(probe.Error, Assert.Throws<OutOfMemoryException>(action));
        }
        finally
        {
            Tensor.LifetimeProbe = null;
        }
        Assert.All(probe.Disposals.Values, count => Assert.Equal(1, count));
        return probe.Events;
    }

    private sealed class CopyProbe(int failAt) : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        internal Dictionary<Tensor, int> Disposals { get; } = new(ReferenceEqualityComparer.Instance);
        internal OutOfMemoryException Error { get; } = new("injected rank allocation failure");
        internal int Events { get; private set; }

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread) return;
            if (++Events == failAt) throw Error;
            Disposals.Add(tensor, 0);
        }

        public override void OnMaterializing(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId == _thread && ++Events == failAt) throw Error;
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId == _thread && Disposals.TryGetValue(tensor, out int count))
                Disposals[tensor] = count + 1;
        }
    }

    private static void AssertReleased(Rank first, Rank last)
    {
        foreach (Tensor weight in first.Uploads.Concat(last.Uploads))
            Assert.Throws<ObjectDisposedException>(() => { _ = weight.AsReadOnlySpan<float>().Length; });
    }

    private static void AssertEmpty(TextDeviceSlot slot, long before)
    {
        Assert.Null(slot.TpCheckpoint);
        Assert.Null(slot.TpTransformer);
        Assert.Null(slot.TpComm);
        Assert.Null(slot.Pipeline);
        Assert.Null(slot.Backend);
        Assert.Null(slot.ExtraStageBackends);
        Assert.Null(slot.CacheWeightCastsApplied);
        Assert.Null(slot.LoadedPath);
        Assert.Equal(before, MmapHandle.LiveMappedBytes);
    }
}
