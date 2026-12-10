using System.Text.Json;
using HartsyInference.Engine.Features.DuoIntent;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The Intent rows land in a run folder as the Realization's <c>DuoRunFiles</c> reads them: <c>sharedText</c> and each block's
/// <c>bodyText</c>, float32 rows, with the manifest's other fields (steps, shift, noise) kept.</summary>
public sealed class DuoIntentRunRowsTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "duo-intent-rows-" + Guid.NewGuid().ToString("N"));

    [Fact]
    public void Write_NamesTheRowsAndKeepsTheRestOfTheManifest()
    {
        Directory.CreateDirectory(_dir);
        File.WriteAllText(Path.Combine(_dir, "manifest.json"),
            """{"steps": 4, "shift": 5.0, "referenceImage": "p.png", "blocks": [{"noiseVideo": "n0.f32", "noiseAudio": "a0.f32"}]}""");
        float[] shared = [.. Enumerable.Range(0, 3 * 4).Select(i => (float)i)];
        float[][] bodies = [[1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11, 12]];
        DuoIntentRunRows.Write(_dir, shared, bodies, width: 4);

        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(_dir, "manifest.json")));
        JsonElement root = doc.RootElement;
        Assert.Equal(4, root.GetProperty("steps").GetInt32());
        Assert.Equal("p.png", root.GetProperty("referenceImage").GetString());
        Assert.Equal(DuoIntentRunRows.SharedFile, root.GetProperty("sharedText").GetString());
        JsonElement[] blocks = [.. root.GetProperty("blocks").EnumerateArray()];
        Assert.Equal(2, blocks.Length);
        Assert.Equal("n0.f32", blocks[0].GetProperty("noiseVideo").GetString());
        Assert.Equal(DuoIntentRunRows.BodyFile(1), blocks[1].GetProperty("bodyText").GetString());
        Assert.Equal(shared, Read(DuoIntentRunRows.SharedFile));
        Assert.Equal(bodies[1], Read(DuoIntentRunRows.BodyFile(1)));
    }

    [Fact]
    public void Write_RefusesPartialRows() =>
        Assert.Throws<ArgumentException>(() => DuoIntentRunRows.Write(_dir, [1, 2, 3], [[1, 2, 3, 4]], width: 4));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private float[] Read(string file)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(_dir, file));
        float[] values = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }
}
