using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class GenericSplitLeaseTests
{
    private const string First = "cuda:45881";
    private const string Last = "cuda:45882";
    private const long GiB = 1L << 30;
    private static readonly LlmStagePlan[] Stages = [new(First, 0, 3), new(Last, 3, 5)];
    private static readonly TextPlacement Selected = new(TextPlacementMode.Split, true, [First, Last], 0, 6 * GiB, 7 * GiB, "split")
    {
        Stages = Stages,
        DeviceBudgets = [new(First, 6 * GiB, 7 * GiB, GiB), new(Last, 4 * GiB, 5 * GiB, GiB)],
    };

    // The caller has reserved an extra GiB of headroom on each stage, on top of the forecast.
    private static MemoryReservation Reserve() => MemoryReservation.Acquire([
        new MemoryClaim(First, 7 * GiB, 7 * GiB), new MemoryClaim(Last, 5 * GiB, 5 * GiB),
    ]);

    public class StageBackend : DispatchProxy
    {
        internal string Key { get; set; } = "";
        internal DeviceMemoryUsage Usage { get; set; }
        internal int Disposals { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_DeviceKey": return Key;
                case nameof(IBackend.GetDeviceMemoryUsage): return Usage;
                case nameof(IDisposable.Dispose):
                    Disposals++;
                    return null;
                default: throw new InvalidOperationException(targetMethod?.Name);
            }
        }
    }

    private static StageBackend Device(string key, long free)
    {
        StageBackend stage = (StageBackend)DispatchProxy.Create<IBackend, StageBackend>();
        stage.Key = key;
        stage.Usage = new DeviceMemoryUsage(free, 12 * GiB, 0, 0, 0, 0);
        return stage;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LostRoomAfterOpeningEitherStageRefusesBeforeFirstUpload(bool shrinkFirst)
    {
        StageBackend first = Device(First, 7 * GiB);
        StageBackend last = Device(Last, 5 * GiB);
        IBackend Open(string key)
        {
            if (key == First) return (IBackend)first;
            // Opening the last backend consumes room after the first one is already open.
            StageBackend smaller = shrinkFirst ? first : last;
            smaller.Usage = smaller.Usage with { FreeBytes = smaller.Usage.FreeBytes - 1 };
            return (IBackend)last;
        }
        bool preloaded = false;
        using (MemoryReservation lease = Reserve())
        {
            OutOfVramException error = Assert.Throws<OutOfVramException>(() =>
                TextService.OpenSplitStages(Stages, 5, Open, Selected, lease, default, _ => preloaded = true));
            Assert.Contains(shrinkFirst ? First : Last, error.Message);
        }
        Assert.False(preloaded);
        Assert.Equal(1, first.Disposals);
        Assert.Equal(1, last.Disposals);
        using MemoryReservation retry = Reserve();
    }

    [Fact]
    public void CountsCompetingReservationAndOnlyIdlePoolBytes()
    {
        StageBackend first = Device(First, 7 * GiB);
        StageBackend last = Device(Last, 4 * GiB);
        last.Usage = last.Usage with { PoolReservedBytes = 3 * GiB, PoolUsedBytes = 2 * GiB };
        IBackend Open(string key) => (IBackend)(key == First ? first : last);
        using MemoryReservation lease = Reserve();
        using (MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim(Last, 1, 5 * GiB + 1)]))
        {
            Assert.Throws<OutOfVramException>(() => TextService.OpenSplitStages(Stages, 5, Open, Selected,
                lease, default, _ => throw new InvalidOperationException("Unexpected preload.")));
        }
        first = Device(First, 7 * GiB);
        StageBackend next = Device(Last, 0);
        next.Usage = last.Usage;
        last = next;
        int preloaded = 0;
        LlmPlacement opened = TextService.OpenSplitStages(Stages, 5, Open, Selected, lease, default, stages => preloaded = stages.Count);
        try
        {
            Assert.Equal(2, preloaded);
            Assert.Equal(3, opened.Stages[1].StartLayer);
            Assert.Equal(0, first.Disposals);
            Assert.Equal(0, last.Disposals);
        }
        finally
        {
            foreach (LlmStage stage in opened.Stages) stage.Backend.Dispose();
        }
    }

    [Fact]
    public void LostTelemetryCannotCertifyAnUpload()
    {
        StageBackend first = Device(First, 7 * GiB);
        StageBackend last = Device(Last, -1);
        using MemoryReservation lease = Reserve();
        Assert.Throws<NotSupportedException>(() => TextService.OpenSplitStages(Stages, 5,
            key => (IBackend)(key == First ? first : last), Selected, lease, default,
            _ => throw new InvalidOperationException("Unexpected preload.")));
        Assert.Equal(1, first.Disposals);
        Assert.Equal(1, last.Disposals);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AbortedOpenOrPreloadClosesEveryCreatedBackend(bool failOpen)
    {
        StageBackend first = Device(First, 7 * GiB);
        StageBackend last = Device(Last, 5 * GiB);
        IBackend Open(string key)
        {
            if (key == First) return (IBackend)first;
            if (failOpen) throw new OperationCanceledException();
            return (IBackend)last;
        }
        using MemoryReservation lease = Reserve();
        Assert.Throws<OperationCanceledException>(() => TextService.OpenSplitStages(Stages, 5, Open, Selected,
            lease, default, _ => throw new OperationCanceledException()));
        Assert.Equal(1, first.Disposals);
        Assert.Equal(failOpen ? 0 : 1, last.Disposals);
    }
}
