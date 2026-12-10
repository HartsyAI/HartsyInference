using System.Buffers.Binary;
using System.Net.Http.Headers;
using System.Text.Json;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>Every BiRefNet row's published safetensors header: the rows of one backbone hold the same tensor names with the same shapes, so one
/// checkpoint of each backbone stands for the others. Reads only the headers, over HTTP ranges.</summary>
[Trait("Network", "Real")]
public sealed class BiRefNetHeaderTests
{
    private static readonly Dictionary<string, int> TensorCounts = new() { ["Swin-L"] = 754, ["Swin-T"] = 586, ["DINOv3 ViT-L/16"] = 664, ["DINOv3 ViT-S+/16"] = 508 };

    [Fact]
    public async Task EveryRowHasTheShapesOfItsBackbone()
    {
        using HttpClient http = new();
        Dictionary<string, Dictionary<string, string>> byBackbone = [];
        foreach (string id in BiRefNetCatalog.Ids)
        {
            CatalogEntry row = ModelCatalog.Find(id)!;
            string backbone = row.DisplayName.Split(", ")[^1];
            Dictionary<string, string> shapes = await ShapesAsync(http, row.Assets[0]);
            Assert.Equal(TensorCounts[backbone], shapes.Count);
            if (!byBackbone.TryAdd(backbone, shapes)) Assert.Equal(byBackbone[backbone], shapes);
        }
        Assert.Equal(TensorCounts.Keys.Order(StringComparer.Ordinal), byBackbone.Keys.Order(StringComparer.Ordinal));
    }

    private static async Task<Dictionary<string, string>> ShapesAsync(HttpClient http, ModelAsset asset)
    {
        string url = $"https://huggingface.co/{asset.Repo}/resolve/main/{asset.RepoPath}";
        long length = BinaryPrimitives.ReadInt64LittleEndian(await RangeAsync(http, url, 0, 7));
        using JsonDocument header = JsonDocument.Parse(await RangeAsync(http, url, 8, 8 + length - 1));
        return header.RootElement.EnumerateObject().Where(p => p.Name != "__metadata__")
            .ToDictionary(p => p.Name, p => p.Value.GetProperty("shape").GetRawText().Replace(" ", ""), StringComparer.Ordinal);
    }

    private static async Task<byte[]> RangeAsync(HttpClient http, string url, long from, long to)
    {
        using HttpRequestMessage request = new(HttpMethod.Get, url) { Headers = { Range = new RangeHeaderValue(from, to) } };
        using HttpResponseMessage response = await http.SendAsync(request);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadAsByteArrayAsync();
    }
}
