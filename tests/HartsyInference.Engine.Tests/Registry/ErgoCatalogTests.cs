using System.Text.RegularExpressions;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Registry;

public sealed class ErgoCatalogTests
{
    private static readonly Regex Commit = new("^[0-9a-f]{40}$", RegexOptions.Compiled);
    private static readonly Regex Sha256 = new("^[0-9a-f]{64}$", RegexOptions.Compiled);

    [Fact]
    public void Ergo_IsAStructuralTextRowThatIsNotCliDrivable_AndOffersNoDownload()
    {
        CatalogEntry? entry = ModelCatalog.Find("ergo");

        Assert.NotNull(entry);
        Assert.Equal(Modality.Text, entry.Modality);
        Assert.Equal(ModelStatus.Structural, entry.Status);
        Assert.False(entry.CliDrivable);
        Assert.Equal("Amazon-FMR/Ergo", entry.HuggingFaceRepo);
        Assert.Empty(entry.Assets);
    }

    [Fact]
    public void Ergo_IsPinnedToACommit_WithEveryShardHashed()
    {
        CatalogShardSet source = Assert.Single(ModelCatalog.Find("ergo")!.Variants).Source;

        Assert.Matches(Commit, source.Revision);
        Assert.Equal("746d7568105afa62f08e88f7632cef007897e1be", source.Revision);
        Assert.Equal(65, source.FileCount);
        Assert.Equal(626_061_868_552, source.TotalBytes);
        IReadOnlyList<string> files = source.AllFiles();
        Assert.Contains("model-00065-of-00065.safetensors", files);
        foreach (string file in files.Where(f => f.EndsWith(".safetensors", StringComparison.Ordinal) || f is "tokenizer.json"))
        {
            Assert.True(source.Sha256ByFile.TryGetValue(file, out string? hash), $"{file} has no sha256");
            Assert.Matches(Sha256, hash!);
        }
        Assert.All(source.SupportFiles, f => Assert.True(source.Sha256ByFile.ContainsKey(f), $"{f} has no sha256"));
        Assert.Contains("LICENSE.md", source.SupportFiles);
    }

    [Fact]
    public void Ergo_CarriesItsLicenseAndTheUnsupportedVariantsInTheRow()
    {
        CatalogVariant variant = Assert.Single(ModelCatalog.Find("ergo")!.Variants);

        Assert.Contains("Amazon Ergo Open-Weights License", variant.Notes);
        Assert.Contains("US$20M", variant.Notes);
        Assert.Contains("Acceptable Use Policy", variant.Notes);
        Assert.Contains("Ergo-mxfp8", variant.Notes);
        Assert.Contains("Ergo-dspark", variant.Notes);
    }
}
