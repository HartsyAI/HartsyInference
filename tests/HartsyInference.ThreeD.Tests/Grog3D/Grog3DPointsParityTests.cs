using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>Grog3D's point side against upstream's own functions (<c>tools/parity/grog3d_points_reference.py points</c>, CPU, random views of 3 x 12 x 14 pixels, committed as
/// <c>Fixtures/grog3d_points_tiny.safetensors</c>): the unprojection into camera 0's frame with and without a gravity frame, the scene cube, which points each voxel keeps and
/// the 31 channels they become. The reference replaces the farthest-point CUDA kernel by a torch version of the same algorithm (named in the script); where a voxel is crowded,
/// the permutation upstream drew is the test's input.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DPointsParityTests
{
    private const int Views = 3, Height = 12, Width = 14;

    private readonly ITestOutputHelper _output;

    public Grog3DPointsParityTests(ITestOutputHelper output) => _output = output;

    private static (double[] Points, float[] Confidence) Observe(Grog3DFixtureFile f, string name, float[] frame = default!)
        => DepthUnprojector.Unproject(
            f.Floats("in.depth"), f.Floats("in.confidence"), f.Floats("in.extrinsics"), f.Floats("in.intrinsics"), Views, Height, Width, Grog3DRelease.ConfidenceThreshold, frame,
            roundToHalf: true);

    [Theory]
    [InlineData("plain")]
    [InlineData("frame")]
    public void Observations_MatchUpstream_WithAndWithoutAGravityFrame(string name)
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_points_tiny.safetensors");

        (double[] points, float[] confidence) = Observe(f, name, name == "frame" ? f.Floats("in.frame") : default!);

        float[] expected = f.Floats($"obs.{name}.points");
        double max = 0;
        int missing = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(float.IsNaN(expected[i]), double.IsNaN(points[i]));
            if (!float.IsNaN(expected[i]))
            {
                max = Math.Max(max, Math.Abs(points[i] - expected[i]));
            }
            else
            {
                missing++;
            }
        }

        Assert.Equal(f.Floats($"obs.{name}.confidence"), confidence);
        _output.WriteLine($"{name}: {expected.Length / 3 - missing / 3} confident points of {expected.Length / 3}, max abs diff {max:E2}");
        Assert.True(missing > 0 && missing < expected.Length, "the case must hold both confident and unconfident pixels");
        Assert.True(max < 1e-6, $"max abs diff {max:E2}");
    }

    [Fact]
    public void TheCube_MatchesUpstream()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_points_tiny.safetensors");
        (double[] points, _) = Observe(f, "plain");

        (PaddedCube cube, float[] flat) = PaddedCube.Fit(points, Grog3DRelease.CubePadding);

        float[] lo = f.Floats("cube.lo");
        Assert.Equal(lo[0], cube.LoX, 1e-6f);
        Assert.Equal(lo[1], cube.LoY, 1e-6f);
        Assert.Equal(lo[2], cube.LoZ, 1e-6f);
        Assert.Equal(f.Floats("cube.side")[0], cube.Side, 1e-6f);
        float[] expected = f.Floats("cube.points");
        Assert.Equal(expected.Length, flat.Length);
        Assert.True(expected.Zip(flat, (a, b) => Math.Abs(a - b)).Max() < 1e-6);
    }

    [Fact]
    public void ThePointsEveryVoxelKeeps_AndTheirChannels_MatchUpstream_AtTheReleaseLimits()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_points_tiny.safetensors");
        (double[] points, float[] confidence) = Observe(f, "plain");
        PaddedCube cube = PaddedCube.Fit(points, Grog3DRelease.CubePadding).Cube;
        float[] rgb = f.Floats("in.rgb");

        int[] keep = VoxelPointSelector.Select(points, confidence, cube, 4, Grog3DRelease.PointSelection);
        Grog3DPackedPoints packed = Grog3DPointPacker.Pack(points, confidence, rgb, cube, 4);

        Assert.Equal(f.Ints("pack.release.keep"), keep);
        AssertPacked(f, "release", packed);
    }

    [Fact]
    public void ACrowdedVoxel_IsThinnedByFarthestPointSampling_AsUpstreamDoesGivenItsShuffle()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_points_tiny.safetensors");
        (double[] points, float[] confidence) = Observe(f, "plain");
        PaddedCube cube = PaddedCube.Fit(points, Grog3DRelease.CubePadding).Cube;
        float[] rgb = f.Floats("in.rgb");
        VoxelSelectOptions options = new() { FpsPoints = 5, MaxPointsPerVoxel = 3, FpsMaxGroup = 40 };
        int[] first = f.Ints("pack.crowded.perm0"), second = f.Ints("pack.crowded.perm1");

        int[] keep = VoxelPointSelector.Select(points, confidence, cube, 3, options, _ => first);
        Grog3DPackedPoints packed = Grog3DPointPacker.Pack(points, confidence, rgb, cube, 3, options, _ => second);

        Assert.Equal(f.Ints("pack.crowded.keep"), keep);
        AssertPacked(f, "crowded", packed);
        Assert.All(packed.Lengths, length => Assert.True(length <= 3));
    }

    /// <summary>27 voxels of a 3^3 lattice, each holding 20000 points (above the 16384 cut), so the farthest-point sampling of every voxel runs.</summary>
    private static (double[] Points, float[] Confidence) CrowdedScene()
    {
        Random random = new(5);
        int n = 27 * 20000;
        double[] points = new double[n * 3];
        float[] confidence = new float[n];
        for (int i = 0; i < n; i++)
        {
            int voxel = i % 27;
            points[i * 3] = voxel / 9 / 3.0 + random.NextDouble() / 3.0;
            points[i * 3 + 1] = voxel / 3 % 3 / 3.0 + random.NextDouble() / 3.0;
            points[i * 3 + 2] = voxel % 3 / 3.0 + random.NextDouble() / 3.0;
            confidence[i] = (float)(1 + random.NextDouble() * 9);
        }

        return (points, confidence);
    }

    [Fact]
    public void ManyCrowdedVoxels_GiveTheSelectionOfOneThread_OnAllThreads_AndTheTimesAreReported()
    {
        (double[] points, float[] confidence) = CrowdedScene();
        PaddedCube cube = new(0, 0, 0, 1);

        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        int[] parallel = VoxelPointSelector.Select(points, confidence, cube, 3, Grog3DRelease.PointSelection, seed: 3);
        double parallelSeconds = clock.Elapsed.TotalSeconds;
        clock.Restart();
        int[] single = VoxelPointSelector.Select(points, confidence, cube, 3, Grog3DRelease.PointSelection with { MaxDegreeOfParallelism = 1 }, seed: 3);
        double singleSeconds = clock.Elapsed.TotalSeconds;

        _output.WriteLine($"{confidence.Length} points in 27 crowded voxels (release limits): {parallel.Length} kept; {parallelSeconds:F2} s on {Environment.ProcessorCount} threads, {singleSeconds:F2} s on one");
        Assert.Equal(single, parallel);
        Assert.Equal(27 * Grog3DRelease.PointSelection.MaxPointsPerVoxel, parallel.Length);
    }

    [Fact]
    public void ACancelledToken_StopsTheSelection_AndThePacker()
    {
        (double[] points, float[] confidence) = CrowdedScene();
        PaddedCube cube = new(0, 0, 0, 1);
        float[] rgb = new float[confidence.Length * 3];
        using CancellationTokenSource cancelled = new();
        cancelled.Cancel();

        Assert.Throws<OperationCanceledException>(() => VoxelPointSelector.Select(points, confidence, cube, 3, Grog3DRelease.PointSelection, seed: 3, cancellationToken: cancelled.Token));
        Assert.Throws<OperationCanceledException>(() => Grog3DPointPacker.Pack(points, confidence, rgb, cube, 3, Grog3DRelease.PointSelection, seed: 3, cancellationToken: cancelled.Token));
    }

    [Fact]
    public void TheSeededShuffle_GivesTheSameSelectionTwice_AndKeepsTheLimits()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_points_tiny.safetensors");
        (double[] points, float[] confidence) = Observe(f, "plain");
        PaddedCube cube = PaddedCube.Fit(points, Grog3DRelease.CubePadding).Cube;
        VoxelSelectOptions options = new() { FpsPoints = 5, MaxPointsPerVoxel = 3, FpsMaxGroup = 40 };

        int[] a = VoxelPointSelector.Select(points, confidence, cube, 3, options, seed: 7);
        int[] b = VoxelPointSelector.Select(points, confidence, cube, 3, options, seed: 7);

        Assert.Equal(a, b);
        Assert.Equal(a.Length, a.Distinct().Count());
    }

    private void AssertPacked(Grog3DFixtureFile f, string name, Grog3DPackedPoints packed)
    {
        Assert.Equal(f.Ints($"pack.{name}.lengths"), packed.Lengths);
        float[] expected = f.Floats($"pack.{name}.features");
        Assert.Equal(expected.Length, packed.Features.Length);
        double max = expected.Zip(packed.Features, (a, b) => (double)Math.Abs(a - b)).Max();
        _output.WriteLine($"{name}: {packed.Lengths.Sum()} points, {Trellis2PointConditioningConfig.PointFeatureChannels} channels each, max abs diff {max:E2}");
        Assert.True(max < 1e-5, $"max abs diff {max:E2}");
    }
}
