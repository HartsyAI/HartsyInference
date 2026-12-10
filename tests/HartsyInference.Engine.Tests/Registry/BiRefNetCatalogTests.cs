using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The BiRefNet rows download only their own checkpoint and reach the BiRefNet network in both cutout modes.</summary>
public sealed class BiRefNetCatalogTests
{
    [Theory]
    [InlineData("birefnet-matting", "ZhengPeng7/BiRefNet-matting", "model.safetensors", "Vision/BiRefNet-matting", "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb")]
    [InlineData("birefnet", "Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", "Vision/BiRefNet", "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154")]
    [InlineData("birefnet-lucida", "Comfy-Org/BiRefNet", "background_removal/lucida.safetensors", "Vision/BiRefNet-lucida", "a43e3dd84cbe84db76bd2015ef8f7034c9503c50d9b56fa2155803b69bd2f408")]
    [InlineData("birefnet-v2-dis5k", "Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_dis5k_bf16.safetensors", "Vision/BiRefNet-v2", "173c6334faa6e6622a08fbc7ecc69187ccf797323006be9cd51aae31d85a18e1")]
    [InlineData("birefnet-v2-lite-dis5k", "Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_lite_dis5k_bf16.safetensors", "Vision/BiRefNet-v2", "a48ac78f2032585406560961102e9a217d424c80649ebc737a42d5c09dbc212a")]
    [InlineData("birefnet-v2-cod", "Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_cod_bf16.safetensors", "Vision/BiRefNet-v2", "ed154cac39f6b67e54da65934902d79d15c414bdd056cb57e03cae8bbc256842")]
    [InlineData("birefnet-v2-hrsod", "Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_hrsod_bf16.safetensors", "Vision/BiRefNet-v2", "4381665909516655f8c9c12b0182e044f0f24824a6a2ef0ec70ce34c8c6e0ee0")]
    public void EachRowListsItsOwnCheckpointOnlyWithItsPin(string id, string repo, string file, string folder, string sha256)
    {
        CatalogEntry entry = ModelCatalog.Find(id)!;

        Assert.Equal(id, entry.Id);
        Assert.Equal(Modality.Vision, entry.Modality);
        Assert.True(entry.CliDrivable);
        ModelAsset asset = Assert.Single(entry.Assets);
        Assert.Equal((repo, file, folder, sha256), (asset.Repo, asset.RepoPath, asset.TargetSubdir, asset.Sha256));
    }

    /// <summary>A row is Verified only when its own file was compared with upstream on real weights; docs/Checklists/PARITY_VERIFICATION.md holds the figures.</summary>
    [Fact]
    public void OnlyTheRowsComparedWithUpstreamAreVerified()
    {
        string[] compared = ["birefnet", "birefnet-512", "birefnet-dynamic", "birefnet-hr", "birefnet-lite", "birefnet-lite-2k", "birefnet-lucida", "birefnet-matting",
            "birefnet-v2-dis5k", "birefnet-v2-lite-dis5k"];
        string[] headerOnly =
        [
            "birefnet-cod", "birefnet-dis5k", "birefnet-dynamic-matting", "birefnet-hr-matting", "birefnet-hrsod", "birefnet-legacy", "birefnet-lite-matting", "birefnet-portrait",
            "birefnet-v2-cod", "birefnet-v2-hrsod",
        ];

        Assert.Equal(compared, WithStatus(ModelStatus.Verified));
        Assert.Equal(headerOnly, WithStatus(ModelStatus.ValidationPending));

        static IEnumerable<string> WithStatus(ModelStatus status) =>
            BiRefNetCatalog.Ids.Where(id => ModelCatalog.Find(id)!.Status == status).Order(StringComparer.Ordinal);
    }

    [Theory]
    [InlineData("birefnet", 1024, 1024)]
    [InlineData("birefnet-512", 512, 512)]
    [InlineData("birefnet-hr", 2048, 2048)]
    [InlineData("birefnet-hr-matting", 2048, 2048)]
    [InlineData("birefnet-lite", 1024, 1024)]
    [InlineData("birefnet-lite-2k", 2560, 1440)]
    [InlineData("birefnet-dynamic", 640, 416)]
    [InlineData("birefnet-v2-dis5k", 1024, 1024)]
    [InlineData("birefnet-dynamic-matting", 640, 416)]
    public void EachRowRunsAtTheSizeItsCardNames(string id, int width, int height)
    {
        Assert.Equal((width, height), BiRefNetCatalog.InputSizeOf(id).For(640, 427));
    }

    [Fact]
    public void EveryRowIsInTheCatalogWithItsOwnFileAndPin()
    {
        CatalogEntry[] rows = [.. BiRefNetCatalog.Ids.Select(id => ModelCatalog.Find(id)!)];

        Assert.Equal(20, rows.Length);
        Assert.All(rows, row => Assert.Equal(64, Assert.Single(row.Assets).Sha256!.Length));
        Assert.Equal(20, rows.Select(row => (row.Assets[0].TargetSubdir, row.Assets[0].FileName)).Distinct().Count());
        Assert.Equal(20, rows.Select(row => row.Assets[0].Sha256).Distinct().Count());
    }

    [Theory]
    [InlineData("birefnet", VisionMode.Matting)]
    [InlineData("birefnet-lucida", VisionMode.Matting)]
    [InlineData("birefnet-v2-dis5k", VisionMode.Matting)]
    [InlineData("birefnet", VisionMode.BackgroundRemoval)]
    [InlineData("birefnet-matting", VisionMode.BackgroundRemoval)]
    public async Task AMissingCheckpointIsNamedByItsOwnRow(string id, VisionMode mode)
    {
        using InferenceEngine engine = new("cpu");

        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(() => engine.Vision.RunAsync(Spec(id), Request(mode)));

        Assert.Contains($"resolved to the '{id}' family", missing.Message);
    }

    [Fact]
    public async Task MattingOnAnotherModelIsRefusedByName()
    {
        using InferenceEngine engine = new("cpu");

        NotSupportedException refused = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Vision.RunAsync(Spec("rmbg"), Request(VisionMode.Matting)));

        Assert.Contains("rmbg", refused.Message);
    }

    private static ModelSpec Spec(string id) => new() { Requested = id, Modality = Modality.Vision, Catalog = ModelCatalog.Find(id) };

    private static VisionRequest Request(VisionMode mode) => new() { Mode = mode, Image = new ImageData { Rgb = new byte[8 * 8 * 3], Width = 8, Height = 8 } };
}
