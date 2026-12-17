using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.RegularExpressions;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Io;
using HartsyInference.ThreeD.Models.Grog3D;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

public sealed class Grog3DGlbTests
{
    private static Mesh Triangle() => new()
    {
        Vertices = [0.5f, -0.25f, 1.5f, 1f, 0f, 2f, 0f, 0.75f, 1.25f],
        Indices = [0, 1, 2],
    };

    [Fact]
    [Trait("Category", "Unit")]
    public void YUpFromCamera_TurnsTheSceneAboutX_AndIsAProperRotation()
    {
        Vector3 turned = Vector3.Transform(new Vector3(0.5f, -0.25f, 1.5f), Grog3DGlb.YUpFromCamera);

        Assert.Equal(new Vector3(0.5f, 0.25f, -1.5f), turned);
        Assert.Equal(1f, Grog3DGlb.YUpFromCamera.GetDeterminant());
    }

    [Fact]
    [Trait("Category", "Unit")]
    public void Write_KeepsTheScale_AndOneRootNodeTurnsTheSceneUpright()
    {
        Mesh mesh = Triangle();

        byte[] glb = Grog3DGlb.Write(mesh);

        Assert.Equal(mesh.Vertices, GlbReader.Parse(GlbWriter.Write(mesh)).Vertices);
        Assert.Equal([0.5f, 0.25f, -1.5f, 1f, 0f, -2f, 0f, -0.75f, -1.25f], GlbReader.Parse(glb).Vertices);
        string json = Encoding.UTF8.GetString(glb);
        Assert.Contains(GlbFrame.NodeName, json);
        Match matrix = Regex.Match(json, "\"matrix\":\\[([^\\]]*)\\]");
        Assert.True(matrix.Success);
        float[] values = matrix.Groups[1].Value.Split(',').Select(v => float.Parse(v, CultureInfo.InvariantCulture)).ToArray();
        Assert.Equal(new float[] { 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1 }, values);
    }
}
