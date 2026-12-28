using System.Text.Json;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>Point-only frames still need a sidecar, with no mask files.</summary>
public sealed class VisionPointTrackTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-point-tracks-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    [Fact]
    public async Task StreamKeepsTimestampsAndQueryIdentity()
    {
        Assert.Equal(2, await VisionOutputWriter.WriteFramesAsync(Frames(), _folder, CancellationToken.None));
        using JsonDocument index = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(_folder, "frames.json")));
        JsonElement second = index.RootElement[1];
        Assert.Equal(0.0625, second.GetProperty("timestampSeconds").GetDouble());
        Assert.Equal("frame-00001.result.json", Assert.Single(second.GetProperty("files").EnumerateArray()).GetString());
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(_folder, "frame-00001.result.json")));
        Assert.False(doc.RootElement.TryGetProperty("tracks", out _));
        JsonElement point = Assert.Single(doc.RootElement.GetProperty("pointTracks").EnumerateArray());
        Assert.Equal(9, point.GetProperty("objectId").GetInt32());
        Assert.Equal(1.5f, point.GetProperty("x").GetSingle());
        Assert.Equal(0.125f, point.GetProperty("motion").GetSingle());
    }

    private static async IAsyncEnumerable<VisionFrameResult> Frames()
    {
        await Task.Yield();
        for (int i = 0; i < 2; i++)
        {
            yield return new VisionFrameResult
            {
                Index = i,
                TimestampSeconds = i / 16.0,
                SourceIndex = i,
                Result = new VisionResult { PointTracks = [new(9, 0, 0, i + 0.5f, 3.5f, 0.75f, 0.5f, 0.125f)] },
            };
        }
    }
}
