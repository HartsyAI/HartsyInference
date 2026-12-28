using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Two CPU audio engines can materialize weights while another engine is sampling free RAM.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class AudioHostWindowRaceTests
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(10);
    private static readonly HostMemoryReading Room = new(500, 200, 200);

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task DelayedSampleCannotMissACompetingAllocation(bool shrinking, bool commit)
    {
        using AudioHostWindow other = new(() => Room, static weights => weights);
        other.Claim(60);
        using ManualResetEventSlim resume = new();
        TaskCompletionSource sampled = new(TaskCreationOptions.RunContinuationsAsynchronously);
        int samples = 0;
        HostMemoryReading Probe()
        {
            if (shrinking && samples == 0)
            {
                samples++;
                return Room;
            }
            if (++samples == (shrinking ? 2 : 1))
            {
                sampled.SetResult();
                Assert.True(resume.Wait(Timeout));
                return new(500, 100, 100);
            }
            return commit ? new(500, 100, 40) : new(500, 40, 100);
        }

        using (AudioHostWindow window = new(Probe, static weights => weights))
        {
            if (shrinking) window.Claim(95);
            Task work = Task.Run(() => window.Claim(80));
            try
            {
                await sampled.Task.WaitAsync(Timeout);
                await Task.Run(() => other.RetireTo(0)).WaitAsync(Timeout);
            }
            finally
            {
                resume.Set();
            }
            OutOfHostMemoryException failure = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => work.WaitAsync(Timeout));
            Assert.Equal(80, failure.RequiredBytes);
            Assert.Equal(40, failure.AvailableBytes);
            Assert.Equal(shrinking ? 3 : 2, samples);
            Assert.Equal(shrinking ? (80L, 80L) : (0L, 0L), MemoryReservation.PendingHost());
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(60, true)]
    [InlineData(61, false)]
    public void RepeatedOverlapUsesOnlyTheLastSamplesUncertainBytes(long required, bool fits)
    {
        int samples = 0;
        HostMemoryReading Probe()
        {
            samples++;
            using MemoryReservation overlapping = MemoryReservation.Acquire([new MemoryClaim("commit", 40, 200)]);
            return new(500, 61, 100);
        }
        using (AudioHostWindow window = new(Probe, static weights => weights))
        {
            if (fits)
            {
                window.Claim(required);
                Assert.Equal((required, required), MemoryReservation.PendingHost());
            }
            else
            {
                Assert.Throws<OutOfHostMemoryException>(() => window.Claim(required));
                Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            }
            Assert.Equal(3, samples);
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void MissingCommitOnRetryPreservesThePreviousSampleLessRetiredClaims()
    {
        int samples = 0;
        HostMemoryReading Probe()
        {
            if (++samples > 1) return new(500, 100, null);
            using MemoryReservation overlapping = MemoryReservation.AcquireHost(Room, 40, default);
            return new(500, 100, 100);
        }
        using AudioHostWindow window = new(Probe, static weights => weights);
        OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() => window.Claim(61));
        Assert.Equal(60, failure.AvailableBytes);
        Assert.Equal(2, samples);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void CancellationDuringResampleReleasesTheProvisionalClaim()
    {
        using CancellationTokenSource stop = new();
        int samples = 0;
        HostMemoryReading Probe()
        {
            if (++samples == 2) stop.Cancel();
            using MemoryReservation overlapping = MemoryReservation.AcquireHost(Room, 20, default);
            return Room;
        }
        using AudioHostWindow window = new(Probe, static weights => weights);
        AudioLoadProfile weights = new(0, 60, 0, 0);
        Assert.ThrowsAny<OperationCanceledException>(() => window.Begin(weights, false, null, stop.Token));
        Assert.Equal(2, samples);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }
}
