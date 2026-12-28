using HartsyInference.Core.Exceptions;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class MovieRollDecodeBudgetTests
{
    private const string Device = "cuda:movieroll-test";
    private static readonly MovieRollDecodePlan Plan = new(32, 64, 3, 4, 8, 8);

    [Fact]
    public void HandoffCountsOnlyCompetingClaimsAndMissingWeights()
    {
        using MemoryReservation old = MemoryReservation.Acquire([new(Device, 32, 300), new("other-device", 16, 100)]);
        using MemoryReservation other = MemoryReservation.Acquire([new(Device, 7, 300)]);
        // 16 of 32 bytes are already resident. Stage two frames, including history and destination.
        MovieRollDecodePlan live = Plan.Limit(null, resident: 16);
        const long room = 16 + 64 * 2 + 8 + 8 + 7;
        using (MovieRollDecodeLease decode = MovieRollRecipePipeline.ReserveDecode(Device, live, room, old, default))
        {
            Assert.Equal(2, decode.Chunk);
            Assert.Equal(0, MemoryReservation.Available(Device, room));
            Assert.Equal(84, MemoryReservation.Available("other-device", 100));
            old.Dispose();
            Assert.Equal(0, MemoryReservation.Available(Device, room));
            decode.Uploaded!(7);
            Assert.Equal(7, MemoryReservation.Available(Device, room));
        }
        Assert.Equal(room - 7, MemoryReservation.Available(Device, room));
    }

    [Fact]
    public void ExplicitPeakChargesAllWeightsEvenWhenWarm()
    {
        OutOfVramException capped = Assert.Throws<OutOfVramException>(() => Plan.Limit(111, resident: 32));
        Assert.False(InferenceEngine.NeedsVramCleanup(capped));
        Assert.Equal(112, capped.RequestedBytes);
        Assert.Equal(111, capped.AvailableBytes);
        MovieRollDecodePlan live = Plan.Limit(112, resident: 32);
        using MovieRollDecodeLease decode = MovieRollRecipePipeline.ReserveDecode(Device, live, 4096, null, default);
        Assert.Equal(1, decode.Chunk);
        Assert.Equal(0, MemoryReservation.Available(Device, 80));
    }

    [Fact]
    public void CancellationAndOneByteDeficitLeaveEarlierClaimIntact()
    {
        using MemoryReservation gate = MemoryReservation.Acquire([new(Device, 32, 128)]);
        using MemoryReservation other = MemoryReservation.Acquire([new(Device, 7, 128)]);
        Assert.Throws<OperationCanceledException>(() =>
            MovieRollRecipePipeline.ReserveDecode(Device, Plan, 119, gate, new CancellationToken(true)));
        OutOfVramException error = Assert.Throws<OutOfVramException>(() =>
            MovieRollRecipePipeline.ReserveDecode(Device, Plan, 118, gate, default));
        Assert.Equal(112, error.RequestedBytes);
        Assert.Equal(111, error.AvailableBytes);
        Assert.Equal(89, MemoryReservation.Available(Device, 128));
        using (MovieRollRecipePipeline.ReserveDecode(Device, Plan, 119, gate, default))
            Assert.Equal(0, MemoryReservation.Available(Device, 119));
        Assert.Equal(121, MemoryReservation.Available(Device, 128));
    }
}
