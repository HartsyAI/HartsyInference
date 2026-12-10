using System.Text.Json;
using System.Text.Json.Nodes;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>Writes the Intent's rows into a Duo run folder in the shape the Realization reads (<c>DuoRunFiles</c>): <c>sharedText</c> and each
/// block's <c>bodyText</c>, little-endian float32 row-major, named in <c>manifest.json</c>. Other manifest fields are kept.</summary>
public static class DuoIntentRunRows
{
    public const string SharedFile = "intent_shared.f32";

    /// <summary>The body file of block <paramref name="block"/>.</summary>
    public static string BodyFile(int block) => $"intent_body_{block:D4}.f32";

    /// <summary>Writes <paramref name="shared"/> and one body per block, and names them in the folder's manifest (created when absent; its
    /// <c>blocks</c> list grows to the body count, and an existing block keeps its noise entries).</summary>
    /// <exception cref="ArgumentException">A row array is not whole rows of <paramref name="width"/>.</exception>
    public static void Write(string folder, float[] shared, IReadOnlyList<float[]> bodies, int width)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        ArgumentNullException.ThrowIfNull(shared);
        ArgumentNullException.ThrowIfNull(bodies);
        ArgumentOutOfRangeException.ThrowIfLessThan(width, 1);
        if (!BitConverter.IsLittleEndian) throw new NotSupportedException("The run files are little-endian float32; this host is big-endian.");
        if (shared.Length == 0 || shared.Length % width != 0)
            throw new ArgumentException($"The shared rows must be whole rows of {width}.", nameof(shared));
        if (bodies.Any(b => b.Length == 0 || b.Length % width != 0))
            throw new ArgumentException($"Each body must be whole rows of {width}.", nameof(bodies));
        Directory.CreateDirectory(folder);
        string manifestPath = Path.Combine(folder, "manifest.json");
        JsonObject manifest = File.Exists(manifestPath)
            ? JsonNode.Parse(File.ReadAllText(manifestPath)) as JsonObject ?? throw new InvalidDataException($"{manifestPath} is not a JSON object.")
            : [];
        WriteFloats(Path.Combine(folder, SharedFile), shared);
        manifest["sharedText"] = SharedFile;
        JsonArray blocks = manifest["blocks"] as JsonArray ?? [];
        manifest["blocks"] = blocks;
        for (int k = 0; k < bodies.Count; k++)
        {
            WriteFloats(Path.Combine(folder, BodyFile(k)), bodies[k]);
            while (blocks.Count <= k) blocks.Add(new JsonObject());
            JsonObject block = blocks[k] as JsonObject ?? throw new InvalidDataException($"{manifestPath}: block {k} is not an object.");
            block["bodyText"] = BodyFile(k);
        }
        File.WriteAllText(manifestPath, manifest.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    private static void WriteFloats(string path, float[] values)
    {
        byte[] bytes = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(path, bytes);
    }
}
