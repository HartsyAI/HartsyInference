using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Tests;

/// <summary>Sparse tracks travel as ordinary numbers, including occluded estimates.</summary>
public sealed class VisionPointTrackTests
{
    [Fact]
    public void PointsKeepOrderAndScoresWithoutObjectMasks()
    {
        VisionResult result = new()
        {
            PointTracks =
            [
                new(7, 0, 3, -1.25f, 10.5f, 0.1f, 0.625f, 0.75f),
                new(7, 1, 0, 18.5f, 11.5f, 0.9f, 0.875f, 0.25f),
            ],
        };
        JsonElement body = JsonSerializer.SerializeToElement(VisionWire.Result(result), new JsonSerializerOptions(JsonSerializerDefaults.Web));
        Assert.Equal(JsonValueKind.Null, body.GetProperty("tracks").ValueKind);
        Assert.Equal(0.5, body.GetProperty("conventions").GetProperty("pixelCenter").GetDouble());
        JsonElement points = body.GetProperty("pointTracks");
        Assert.Equal(2, points.GetArrayLength());
        Assert.Equal(7, points[0].GetProperty("objectId").GetInt32());
        Assert.Equal(0, points[0].GetProperty("queryIndex").GetInt32());
        Assert.Equal(3, points[0].GetProperty("queryFrame").GetInt32());
        Assert.Equal(-1.25f, points[0].GetProperty("x").GetSingle());
        Assert.Equal(10.5f, points[0].GetProperty("y").GetSingle());
        Assert.Equal(0.1f, points[0].GetProperty("visibility").GetSingle());
        Assert.Equal(0.625f, points[0].GetProperty("confidence").GetSingle());
        Assert.Equal(0.75f, points[0].GetProperty("motion").GetSingle());
        Assert.Equal(1, points[1].GetProperty("queryIndex").GetInt32());
        Assert.Equal(0, points[1].GetProperty("queryFrame").GetInt32());
    }
}
