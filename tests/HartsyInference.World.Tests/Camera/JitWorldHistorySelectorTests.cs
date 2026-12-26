using HartsyInference.World.Memory;
using Xunit;

namespace HartsyInference.World.Tests.Camera;

public sealed class JitWorldHistorySelectorTests
{
    private const int Frames = JitWorldHistorySelector.FramesPerBlock;
    private const int BlockSize = Frames * 16;

    [Fact]
    public void AdjacentHistoryIsNeverEligibleAndRecentTiesWin()
    {
        double[] path = PathAt(0, 0, 0, 0, 0, 0, 0);
        int[][] expected = [[], [], [0], [0, 1], [1, 2], [2, 3], [3, 4]];
        for (int block = 0; block < expected.Length; block++)
            Assert.Equal(expected[block], JitWorldHistorySelector.Select(path, block));
    }

    [Fact]
    public void RevisitUsesDistantHistoryInChronologicalOrder()
    {
        double[] path = PathAt(1, 0, 9, 10, 0, 0);
        Assert.Equal(new[] { 0, 1 }, JitWorldHistorySelector.Select(path, 5));
        Assert.Equal(new[] { 0, 1 }, JitWorldHistorySelector.Select(path.AsSpan(0, 5 * BlockSize + 16), 5, 1));
    }

    [Fact]
    public void OnlyRepresentativeViewsCountAndPartialTargetsRepeatTheLastFrame()
    {
        double[] path = PathAt(0, 1, 8, 9, 0, 0);
        SetPose(path, 5 * Frames + 1, 9);
        Assert.Equal(new[] { 0, 1 }, JitWorldHistorySelector.Select(path, 5));
        Assert.Equal(new[] { 2, 3 }, JitWorldHistorySelector.Select(path, 5, 2));
        path[5 * BlockSize + 32] = double.NaN;
        Assert.Equal(new[] { 2, 3 }, JitWorldHistorySelector.Select(path, 5, 2));
    }

    [Fact]
    public void EveryTargetViewNeedsSomeCompatibleHistoryView()
    {
        double[] path = PathAt(0, 1, 8, 9, 0, 0);
        SetPose(path, 5 * Frames + 14, 0, yaw: Math.PI);
        SetPose(path, 2, 0, yaw: Math.PI);
        Assert.Equal(new[] { 0, 3 }, JitWorldHistorySelector.Select(path, 5));
        SetPose(path, 2, 0);
        Assert.Equal(new[] { 2, 3 }, JitWorldHistorySelector.Select(path, 5));
        SetPose(path, 2 * Frames + 14, 0, yaw: Math.PI);
        Assert.Equal(new[] { 0 }, JitWorldHistorySelector.Select(path, 2));
    }

    [Fact]
    public void RollChangesRankingWithoutRejectingTheView()
    {
        double[] path = PathAt(0, 0, 0, 0, 0);
        for (int i = 0; i < Frames; i++)
            SetPose(path, 2 * Frames + i, 0, roll: Math.PI);
        Assert.Equal(new[] { 0, 1 }, JitWorldHistorySelector.Select(path, 4));
        for (int i = 0; i < Frames; i++)
            SetPose(path, i, 0, yaw: Math.PI);
        Assert.Equal(new[] { 1, 2 }, JitWorldHistorySelector.Select(path, 4));
    }

    [Fact]
    public void RejectedBlocksCannotInflateTheDistanceScale()
    {
        double[] path = PathAt(0, 1, 0.7, 100, 100, 100, 0, 0);
        for (int i = 0; i < Frames; i++)
        {
            SetPose(path, 2 * Frames + i, 0.7, yaw: Math.PI / 4);
            for (int block = 3; block <= 5; block++)
                SetPose(path, block * Frames + i, 100, yaw: -Math.PI / 4);
        }
        SetPose(path, 7 * Frames + 14, 0, yaw: Math.PI / 2);
        Assert.Equal(new[] { 0, 2 }, JitWorldHistorySelector.Select(path, 7));
    }

    [Fact]
    public void UnsupportedDistanceScalesCannotSilentlyTriggerTheViewFallback()
    {
        double[] path = PathAt(1e-200, 1e-200, 1e200, 0, 0);
        Assert.Throws<ArgumentException>(() => JitWorldHistorySelector.Select(path, 4));
    }

    [Fact]
    public void InvalidBoundsAndCancellationFailBeforeSelection()
    {
        double[] path = PathAt(0, 1, 2);
        Assert.Throws<ArgumentOutOfRangeException>(() => JitWorldHistorySelector.Select(path, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitWorldHistorySelector.Select(path, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => JitWorldHistorySelector.Select(path, 0, 18));
        Assert.Throws<ArgumentException>(() => JitWorldHistorySelector.Select(path, int.MaxValue));
        Assert.Throws<ArgumentException>(() => JitWorldHistorySelector.Select(path.AsSpan(1), 0));
        Assert.Throws<ArgumentException>(() => JitWorldHistorySelector.Select(path.AsSpan(16), 2));
        Assert.Throws<OperationCanceledException>(() =>
            JitWorldHistorySelector.Select(path, 2, cancellationToken: new CancellationToken(true)));
    }

    [Theory]
    [InlineData(0, -1.0)]
    [InlineData(1, 0.5)]
    [InlineData(3, double.PositiveInfinity)]
    [InlineData(7, double.NaN)]
    [InlineData(14, 1.0)]
    [InlineData(15, 0.0)]
    public void AllSuppliedFramesThroughTheTargetMustBeRigid(int element, double value)
    {
        double[] path = PathAt(0, 1, 2);
        path[16 + element] = value;
        Assert.Throws<ArgumentException>(() => JitWorldHistorySelector.Select(path, 2));
    }

    private static double[] PathAt(params double[] positions)
    {
        double[] path = new double[positions.Length * BlockSize];
        for (int frame = 0; frame < positions.Length * Frames; frame++)
            SetPose(path, frame, positions[frame / Frames]);
        return path;
    }

    private static void SetPose(double[] path, int frame, double x, double yaw = 0, double roll = 0)
    {
        (double sy, double cy) = Math.SinCos(yaw);
        (double sr, double cr) = Math.SinCos(roll);
        ReadOnlySpan<double> pose =
        [
            cy * cr, -cy * sr, sy, x,
            sr, cr, 0, 0,
            -sy * cr, sy * sr, cy, 0,
            0, 0, 0, 1
        ];
        pose.CopyTo(path.AsSpan(frame * 16));
    }
}
