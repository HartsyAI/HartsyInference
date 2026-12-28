using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;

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
