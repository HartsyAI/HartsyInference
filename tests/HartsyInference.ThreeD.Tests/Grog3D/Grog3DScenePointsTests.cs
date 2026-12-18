using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.Vision.VggtOmega;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>VGGT-Omega's prediction turned into what the flows read: the confident points, the cube over them and the points packed per voxel of both lattices.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DScenePointsTests
{
    private const int Size = 32;

    /// <summary>One view of a fronto-parallel wall at <paramref name="depth"/> seen by a pinhole of focal length <paramref name="focal"/> centred on the image; the left half is
    /// confident (raw confidence 5), the right half not (1.5, under the threshold).</summary>
    private static (VggtOmegaPrediction Prediction, float[] Pixels) Wall(float depth, float focal, bool leftOnly)
    {
        float[] depthMap = new float[Size * Size], confidence = new float[Size * Size];
        for (int y = 0; y < Size; y++)
        {
            for (int x = 0; x < Size; x++)
            {
                depthMap[y * Size + x] = depth;
                confidence[y * Size + x] = !leftOnly || x < Size / 2 ? 5f : 1.5f;
            }
        }

        float[] identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
        float[] intrinsics = [focal, 0, Size / 2f, 0, focal, Size / 2f, 0, 0, 1];
        float[] pixels = new float[3 * Size * Size];
        Array.Fill(pixels, 0.5f);
        return (new VggtOmegaPrediction(1, Size, Size, depthMap, confidence, identity, intrinsics, new float[2048]), pixels);
    }

    [Fact]
    public void TheCube_CoversTheConfidentPoints_WithTheTrainingPadding()
    {
        (VggtOmegaPrediction prediction, float[] pixels) = Wall(2f, 32f, leftOnly: true);
        Grog3DScenePoints points = Grog3DScenePoints.Build(prediction, pixels);

        // x spans (0 - 16)/32 * 2 = -1 to (15 - 16)/32 * 2 = -0.0625; y spans -1 to 0.9375: the larger extent is y's 1.9375.
        Assert.Equal(Size * Size / 2, points.ConfidentPoints);
        Assert.Equal(1.9375f * 1.04f, points.Cube.Side, 1e-3f);
        Assert.True(points.Cube.LoX <= -1f && points.Cube.LoY <= -1f && points.Cube.LoZ < 2f);
    }

    [Fact]
    public void BothLattices_HoldEveryConfidentPoint_UpToTheirPerVoxelCaps()
    {
        (VggtOmegaPrediction prediction, float[] pixels) = Wall(2f, 32f, leftOnly: true);
        Grog3DScenePoints points = Grog3DScenePoints.Build(prediction, pixels);

        Assert.Equal(Grog3DRelease.StructureResolution * Grog3DRelease.StructureResolution * Grog3DRelease.StructureResolution, points.Structure.Lengths.Length);
        Assert.Equal(Grog3DRelease.GeometryResolution * Grog3DRelease.GeometryResolution * Grog3DRelease.GeometryResolution, points.Geometry.Lengths.Length);
        // few points per voxel here, so none is dropped
        Assert.Equal(points.ConfidentPoints, points.Structure.Lengths.Sum());
        Assert.Equal(points.ConfidentPoints, points.Geometry.Lengths.Sum());
        Assert.Equal(points.ConfidentPoints * 31, points.Geometry.Features.Length);
    }

    [Fact]
    public void ThePointsColours_AreThePhotosColours_InThePointsPixelOrder()
    {
        (VggtOmegaPrediction prediction, float[] pixels) = Wall(2f, 32f, leftOnly: false);
        int plane = Size * Size;
        for (int i = 0; i < plane; i++)
        {
            pixels[i] = 0.25f;               // red
            pixels[plane + i] = 0.5f;        // green
            pixels[2 * plane + i] = 0.75f;   // blue
        }

        Grog3DScenePoints points = Grog3DScenePoints.Build(prediction, pixels);
        for (int row = 0; row < points.Geometry.Features.Length; row += 31 * 53)
        {
            Assert.Equal(0.25f, points.Geometry.Features[row], 1e-6f);
            Assert.Equal(0.5f, points.Geometry.Features[row + 1], 1e-6f);
            Assert.Equal(0.75f, points.Geometry.Features[row + 2], 1e-6f);
        }
    }

    [Fact]
    public void ASceneWithoutAConfidentPixel_IsRefusedWithAMessageAboutTheOverlap()
    {
        (VggtOmegaPrediction prediction, float[] pixels) = Wall(2f, 32f, leftOnly: false);
        Array.Fill(prediction.Confidence, 1.2f);
        ArgumentException refused = Assert.Throws<ArgumentException>(() => Grog3DScenePoints.Build(prediction, pixels));
        Assert.Contains("confident", refused.Message);
    }

    [Fact]
    public void PixelsThatDoNotMatchThePrediction_AreRefused()
    {
        (VggtOmegaPrediction prediction, float[] pixels) = Wall(2f, 32f, leftOnly: false);
        Assert.Throws<ArgumentException>(() => Grog3DScenePoints.Build(prediction, pixels.AsSpan(1)));
    }
}
