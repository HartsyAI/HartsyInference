using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace HartsyInference.Audio.Tests.Notation;

/// <summary>The reference answers for the score corpus, read from Fixtures/AbcScore/cases.json.gz.</summary>
internal static class AbcScoreFixture
{
    private static readonly Lazy<JsonElement> Data = new(Load);

    internal static JsonElement Root => Data.Value;

    internal static IEnumerable<JsonElement> Cases => Root.GetProperty("cases").EnumerateArray();

    internal static JsonElement Case(int id) => Root.GetProperty("cases")[id];

    private static JsonElement Load()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "AbcScore", "cases.json.gz");
        using FileStream file = File.OpenRead(path);
        using GZipStream zip = new GZipStream(file, CompressionMode.Decompress);
        return JsonDocument.Parse(zip).RootElement.Clone();
    }

    /// <summary>The first 16 hex digits of the SHA-256 of the UTF-8 text, as the dump script writes them.</summary>
    internal static string Hash(string text) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text)))[..16].ToLowerInvariant();

    internal static bool Has(JsonElement element, string name) => element.TryGetProperty(name, out _);
}
