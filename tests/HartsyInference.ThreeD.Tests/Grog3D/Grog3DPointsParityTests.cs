using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Models.Grog3D;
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
        => Grog3DObservations.Compute(f.Floats("in.depth"), f.Floats("in.confidence"), f.Floats("in.extrinsics"), f.Floats("in.intrinsics"), Views, Height, Width, frame: frame);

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

        (Grog3DCube cube, float[] flat) = Grog3DCube.Fit(points);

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
        Grog3DCube cube = Grog3DCube.Fit(points).Cube;
        float[] rgb = f.Floats("in.rgb");

        int[] keep = Grog3DPointPacker.Select(points, confidence, cube, 4);
        Grog3DPackedPoints packed = Grog3DPointPacker.Pack(points, confidence, rgb, cube, 4);

        Assert.Equal(f.Ints("pack.release.keep"), keep);
        AssertPacked(f, "release", packed);
    }

    [Fact]
    public void ACrowdedVoxel_IsThinnedByFarthestPointSampling_AsUpstreamDoesGivenItsShuffle()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_points_tiny.safetensors");
        (double[] points, float[] confidence) = Observe(f, "plain");
        Grog3DCube cube = Grog3DCube.Fit(points).Cube;
        float[] rgb = f.Floats("in.rgb");
        Grog3DPackOptions options = new() { FpsPoints = 5, MaxPointsPerVoxel = 3, FpsMaxGroup = 40 };
        int[] first = f.Ints("pack.crowded.perm0"), second = f.Ints("pack.crowded.perm1");

        int[] keep = Grog3DPointPacker.Select(points, confidence, cube, 3, options, _ => first);
        Grog3DPackedPoints packed = Grog3DPointPacker.Pack(points, confidence, rgb, cube, 3, options, _ => second);

        Assert.Equal(f.Ints("pack.crowded.keep"), keep);
        AssertPacked(f, "crowded", packed);
        Assert.All(packed.Lengths, length => Assert.True(length <= 3));
    }

    [Fact]
    public void TheSeededShuffle_GivesTheSameSelectionTwice_AndKeepsTheLimits()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_points_tiny.safetensors");
        (double[] points, float[] confidence) = Observe(f, "plain");
        Grog3DCube cube = Grog3DCube.Fit(points).Cube;
        Grog3DPackOptions options = new() { FpsPoints = 5, MaxPointsPerVoxel = 3, FpsMaxGroup = 40 };

        int[] a = Grog3DPointPacker.Select(points, confidence, cube, 3, options, seed: 7);
        int[] b = Grog3DPointPacker.Select(points, confidence, cube, 3, options, seed: 7);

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
