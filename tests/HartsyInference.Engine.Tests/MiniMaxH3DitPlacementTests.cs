using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Recipes.Video;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests;

/// <summary>Where a MiniMax-H3 request places its DiT, decided without weights from the request's own activation floor. The figures are
/// the RTX 4090 GPU-box run of 2026-12-09 (fp8 FL2VA DiT): 20.96 GB of weights, 22,408 MB free at the pre-flight, and a 39-frame
/// 992x992 request of 11,816 packed rows that the old placement kept resident and the pre-flight then refused 1,026 MB short.</summary>
public sealed class MiniMaxH3DitPlacementTests(ITestOutputHelper output)
{
    private const long Mb = 1024L * 1024;
    private const long Fp8DitBytes = 20_960_000_000L;
    private const long BoxFreeBytes = 22_408L * Mb;
    private const int BoxRows39f992 = 11_816;

    private static readonly MiniMaxH3Config Config = new();

    /// <summary>Text, keyframe and other non-target rows of the box request, carried to the other geometries.</summary>
    private static int NonTargetRows => BoxRows39f992 - MiniMaxH3SequenceBound.TargetRows(992, 992, 39);

    [Fact]
    public void TheBoxRequestNowStreamsAndItsActivationsFit()
    {
        Assert.InRange(NonTargetRows, 0, 4096);
        long floor = Floor(BoxRows39f992, BoxFreeBytes);

        // The log's own figures: a 3,447 MB floor, which does not fit beside the resident weights.
        Assert.InRange(floor / Mb, 3_300, 3_600);
        Assert.True(Fp8DitBytes + floor > BoxFreeBytes);
        Assert.True(MiniMaxH3DitPlacement.Streams(Planner(BoxFreeBytes), Fp8DitBytes, floor, alreadyResident: false));
        Assert.True(floor <= BoxFreeBytes);
    }

    [Fact]
    public void TheFullOrbitAt800x1216StreamsAndPassesTheFloor()
    {
        int rows = MiniMaxH3SequenceBound.TargetRows(800, 1216, 124) + NonTargetRows;
        long floor = Floor(rows, BoxFreeBytes);

        Assert.True(MiniMaxH3DitPlacement.Streams(Planner(BoxFreeBytes), Fp8DitBytes, floor, alreadyResident: false));
        Assert.True(floor <= BoxFreeBytes, $"{rows} rows need {floor / Mb} MB of activations; {BoxFreeBytes / Mb} MB free");
    }

    [Theory]
    [InlineData(512, 288, 39)]
    [InlineData(512, 288, 141)]
    public void ASmallRequestStillPlansResident(int width, int height, int frames)
    {
        // The 141-frame 512x288 benchmark ran fully resident on the 4090 with 24.22 GB free.
        long free = 24_220_000_000L;
        int rows = MiniMaxH3SequenceBound.TargetRows(width, height, frames) + NonTargetRows;

        Assert.False(MiniMaxH3DitPlacement.Streams(Planner(free), Fp8DitBytes, Floor(rows, free), alreadyResident: false));
    }

    [Fact]
    public void TheVramPolicyIsHonoured()
    {
        long smallFloor = Floor(MiniMaxH3SequenceBound.TargetRows(512, 288, 39) + NonTargetRows, BoxFreeBytes);
        long boxFloor = Floor(BoxRows39f992, BoxFreeBytes);

        Assert.True(MiniMaxH3DitPlacement.Streams(Planner(BoxFreeBytes, LowVramMode.ForceOn), Fp8DitBytes, smallFloor, false));
        Assert.False(MiniMaxH3DitPlacement.Streams(Planner(BoxFreeBytes, LowVramMode.ForceOff), Fp8DitBytes, boxFloor, false));
    }

    [Theory]
    [InlineData(VramTier.Aggressive, true)]
    [InlineData(VramTier.Maximum, true)]
    [InlineData(VramTier.Performance, false)]
    public void ARequestsVramTierReachesThePlanner(VramTier tier, bool streamsSmallRequest)
    {
        long smallFloor = Floor(MiniMaxH3SequenceBound.TargetRows(512, 288, 39) + NonTargetRows, BoxFreeBytes);
        long boxFloor = Floor(BoxRows39f992, BoxFreeBytes);
        // VideoService pushes the request's policy this way; the planner resolves it without being told a mode.
        using IDisposable scope = VramPolicyScope.Push(VramPolicyResolver.Expand(tier));
        VramPlanner planner = new(new FixedFreeCache(BoxFreeBytes), MiniMaxH3DitPlacement.ModelName);

        Assert.Equal(streamsSmallRequest, MiniMaxH3DitPlacement.Streams(planner, Fp8DitBytes, smallFloor, false));
        Assert.Equal(tier != VramTier.Performance, MiniMaxH3DitPlacement.Streams(planner, Fp8DitBytes, boxFloor, false));
    }

    [Fact]
    public void TheResidentStreamedBoundaryIsTheFloorBesideTheWeights()
    {
        // At the box's free memory the 141-frame 512x288 benchmark still fits resident; record its margin.
        int rows = MiniMaxH3SequenceBound.TargetRows(512, 288, 141) + NonTargetRows;
        long floor = Floor(rows, BoxFreeBytes);
        long margin = BoxFreeBytes - Fp8DitBytes - floor;
        output.WriteLine($"141f 512x288: {rows} rows, floor {floor / Mb} MB, margin {margin / Mb} MB at {BoxFreeBytes / Mb} MB free");

        Assert.Equal(margin < 0, MiniMaxH3DitPlacement.Streams(Planner(BoxFreeBytes), Fp8DitBytes, floor, false));
    }

    [Fact]
    public void DecideTakesTheFloorFromTheSameReadingItPlansWith()
    {
        (bool stream, long floor) = MiniMaxH3DitPlacement.Decide(Planner(BoxFreeBytes), BoxRows39f992, Config, BoxFreeBytes,
            sparseAttention: false, Fp8DitBytes, alreadyResident: false, backend: null);
        (bool small, _) = MiniMaxH3DitPlacement.Decide(Planner(BoxFreeBytes), MiniMaxH3SequenceBound.TargetRows(512, 288, 39) + NonTargetRows,
            Config, BoxFreeBytes, sparseAttention: false, Fp8DitBytes, alreadyResident: false, backend: null);

        Assert.True(stream);
        Assert.Equal(Floor(BoxRows39f992, BoxFreeBytes), floor);
        Assert.False(small);
    }

    [Theory]
    [InlineData(LowVramMode.Auto, false, true, false, true)]
    [InlineData(LowVramMode.Auto, false, false, false, false)]
    [InlineData(LowVramMode.Auto, true, true, false, false)]
    [InlineData(LowVramMode.Auto, false, true, true, false)]
    [InlineData(LowVramMode.ForceOff, false, true, false, false)]
    public void AResidentPlanShortAtTheCheckStreamsOnlyInTheAutomaticPolicy(LowVramMode mode, bool plannedStream, bool residentShortfall,
        bool alreadyResident, bool expected) =>
        Assert.Equal(expected, MiniMaxH3DitPlacement.ShouldStreamAfterShortfall(Planner(BoxFreeBytes, mode), plannedStream,
            residentShortfall, alreadyResident));

    [Fact]
    public void WithoutAStreamingCacheAShortResidentPlanDoesNotStream() =>
        Assert.False(MiniMaxH3DitPlacement.ShouldStreamAfterShortfall(
            new VramPlanner(null, MiniMaxH3DitPlacement.ModelName, LowVramMode.Auto), false, true, false));

    [Fact]
    public void ADitAlreadyResidentStaysResident() =>
        Assert.False(MiniMaxH3DitPlacement.Streams(Planner(BoxFreeBytes), Fp8DitBytes, Floor(BoxRows39f992, BoxFreeBytes),
            alreadyResident: true));

    [Fact]
    public void WithoutAStreamingCacheTheDitStaysResident() =>
        Assert.False(MiniMaxH3DitPlacement.Streams(new VramPlanner(null, MiniMaxH3DitPlacement.ModelName, LowVramMode.Auto),
            Fp8DitBytes, Floor(BoxRows39f992, BoxFreeBytes), alreadyResident: false));

    private static long Floor(int rows, long free) =>
        MiniMaxH3DitPlacement.FloorBytes(rows, Config, free, sparseAttention: false, backend: null);

    private static VramPlanner Planner(long freeBytes, LowVramMode mode = LowVramMode.Auto) =>
        new(new FixedFreeCache(freeBytes), MiniMaxH3DitPlacement.ModelName, mode);

    /// <summary>A device with a fixed amount free: what is available for weights is that minus the activations asked for.</summary>
    private sealed class FixedFreeCache(long freeBytes) : IStreamingWeightCache
    {
        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights) => new(1, this);

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => Math.Max(0, freeBytes - activationReserve);

        public void DrainAndReleasePool()
        {
        }
    }
}
