using System.Text.RegularExpressions;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Registry;

public sealed class UnlimitedSvgCatalogTests
{
    private static readonly Regex Sha256 = new("^[0-9a-f]{64}$", RegexOptions.Compiled);

    [Fact]
    public void UnlimitedSvg_IsACliDrivableTextEntryPinnedToACommit()
    {
        CatalogEntry? entry = ModelCatalog.Find("unlimited-svg");

        Assert.NotNull(entry);
        Assert.Equal(Modality.Text, entry.Modality);
        Assert.True(entry.CliDrivable);
        Assert.True(entry.LoadsFromFolder);
        CatalogVariant variant = Assert.Single(entry.Variants);
        Assert.Equal("cc45db73d62f570bc36e40fbee094ef09b132a2f", variant.Source.Revision);
        Assert.Equal("baidu/Unlimited-SVG", variant.Source.Repo);
        Assert.True(variant.Components.HasFlag(CatalogComponents.Vision));
        Assert.Contains("MIT", variant.Notes);
    }

    [Fact]
    public void UnlimitedSvg_EveryFileCarriesAHash_AndTheAssetsMatchTheVariant()
    {
        CatalogEntry entry = ModelCatalog.Find("unlimited-svg")!;
        CatalogShardSet source = entry.Variants[0].Source;

        Assert.All(source.AllFiles(), file => Assert.Matches(Sha256, source.Sha256ByFile[file]));
        Assert.All(entry.Assets, asset => Assert.Matches(Sha256, asset.Sha256!));
        Assert.All(entry.Assets, asset => Assert.Equal(source.TargetSubdir, asset.TargetSubdir));
        Assert.All(entry.Assets, asset => Assert.Equal(source.Sha256ByFile[asset.RepoPath], asset.Sha256));
    }

    [Fact]
    public void FlattenOnWhite_CompositesACoveragePlaneOntoWhite_AndLeavesAnOpaqueImageAlone()
    {
        byte[] rgb = [0, 0, 0, 200, 100, 0, 10, 20, 30];
        ImageData opaque = new() { Rgb = rgb, Width = 3, Height = 1 };
        Assert.Same(rgb, DeepseekOcrRuntime.FlattenOnWhite(opaque));

        ImageData translucent = opaque with { Alpha = [0, 128, 255] };
        byte[] flat = DeepseekOcrRuntime.FlattenOnWhite(translucent);
        Assert.Equal([255, 255, 255, 227, 177, 127, 10, 20, 30], flat);
    }
}
