using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Registry;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music.Stages;

/// <summary>A fact that is reported as skipped, not passed, unless the legacy decoder and the checkpoint are on this machine; only their headers are read.</summary>
internal sealed class RealYue2HeadersFactAttribute : FactAttribute
{
    internal const string Legacy = @"E:\Models\yue2\vae\YuE2-Vae-legacy\model.safetensors";
    internal const string Checkpoint = @"E:\Models\yue2\checkpoints\yue2_3b_bf16.safetensors";

    public RealYue2HeadersFactAttribute()
    {
        if (!File.Exists(Legacy) || !File.Exists(Checkpoint))
        {
            Skip = $"SKIPPED: {Legacy} and {Checkpoint} are not both here; the header comparison on the real files did not run.";
        }
    }
}

/// <summary>The decoder choice: how a name or a file becomes a decoder, and that the legacy decoder is the file the catalog pins.</summary>
public sealed class Yue2DecoderTests
{
    private static MusicConstraints Constraints => MusicRecipeRegistry.Resolve("yue2")!.Constraints;

    private static Dictionary<string, Tensor> Weights(params (string Name, long[] Shape)[] tensors)
        => tensors.ToDictionary(t => t.Name, t => new Tensor(new TensorShape(t.Shape), DType.F32), StringComparer.Ordinal);

    [Fact]
    public void TheSameNamesAndShapesAreTheSameDecoder()
    {
        using Tensor a = new(new TensorShape(2, 3), DType.F32);
        using Tensor b = new(new TensorShape(2, 3), DType.F32);

        string? problem = Yue2DecoderCache.Compare("x.safetensors", new Dictionary<string, Tensor> { ["w"] = a }, new Dictionary<string, Tensor> { ["w"] = b });

        Assert.Null(problem);
    }

    [Theory]
    [InlineData(@"C:\private\folder\vae.safetensors")]
    [InlineData(@"/private/folder/vae.safetensors")]
    [InlineData(@"\\host\private\folder/vae.safetensors")]
    public void AFileWithAMissingExtraOrReshapedTensorIsRefusedAndNamesTheFileAndTheTensor(string path)
    {
        Dictionary<string, Tensor> expected = Weights(("a", [2, 3]), ("b", [4]));
        Dictionary<string, Tensor> missing = Weights(("a", [2, 3]));
        Dictionary<string, Tensor> extra = Weights(("a", [2, 3]), ("b", [4]), ("c", [1]));
        Dictionary<string, Tensor> reshaped = Weights(("a", [2, 3]), ("b", [5]));
        try
        {
            string? problem = Yue2DecoderCache.Compare(path, expected, missing);
            Assert.Contains("missing 'b'", problem);
            Assert.Contains("'vae.safetensors'", problem);
            Assert.DoesNotContain("private", problem);
            Assert.Contains("extra 'c'", Yue2DecoderCache.Compare("vae.safetensors", expected, extra));
            string? shape = Yue2DecoderCache.Compare("vae.safetensors", expected, reshaped);
            Assert.Contains("'b'", shape);
            Assert.Contains("vae.safetensors", shape);
        }
        finally
        {
            foreach (Dictionary<string, Tensor> set in new[] { expected, missing, extra, reshaped }) foreach (Tensor tensor in set.Values) tensor.Dispose();
        }
    }

    [Fact]
    public void TheStandardNameAnEmptyNameAndNoNameAllMeanTheCheckpointsOwnDecoder()
    {
        Assert.Equal((null, null), MusicDecoderChoice.Parse(null, Constraints));
        Assert.Equal((null, null), MusicDecoderChoice.Parse("", Constraints));
        Assert.Equal((null, null), MusicDecoderChoice.Parse("  ", Constraints));
        Assert.Equal((null, null), MusicDecoderChoice.Parse("Standard", Constraints));
    }

    [Fact]
    public void ALegacyNameIsTheFamilysListedDecoderInAnyCaseAndAFileIsItsFullPath()
    {
        string file = Path.GetTempFileName();
        try
        {
            Assert.Equal(("legacy", null), MusicDecoderChoice.Parse("LEGACY", Constraints));
            (string? name, string? path) = MusicDecoderChoice.Parse(file, Constraints);
            Assert.Null(name);
            Assert.Equal(Path.GetFullPath(file), path);
        }
        finally
        {
            File.Delete(file);
        }
    }

    [Fact]
    public void AnythingElseIsRefusedWithTheChoices()
    {
        ArgumentException error = Assert.Throws<ArgumentException>(() => MusicDecoderChoice.Parse("sharp", Constraints));

        Assert.Contains("'sharp'", error.Message);
        Assert.Contains("standard", error.Message);
        Assert.Contains("legacy", error.Message);
    }

    [Fact]
    public void TheLegacyDecoderIsAnAssetOfTheCatalogPinnedToOneCommitAndOneHash()
    {
        CatalogEntry entry = ModelCatalog.All.Single(e => e.Id == "yue2-vae-legacy");

        ModelAsset asset = Assert.Single(entry.Assets);
        Assert.Equal("m-a-p/YuE2-Vae-legacy", asset.Repo);
        Assert.Equal("model.safetensors", asset.RepoPath);
        Assert.Equal("d0585a9cdbb36e8b6930046974500ad7078317ca", asset.Revision);
        Assert.Equal("b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044", asset.Sha256);
        Assert.Equal(Yue2LegacyVae.Sha256, asset.Sha256);
        Assert.Equal(530_512_720L, Yue2LegacyVae.Size);
        Assert.False(entry.CliDrivable);
    }

    [Fact]
    public void TheFamilyListsTheLegacyDecoderAndTheThreeStages()
    {
        Assert.Equal(["legacy"], Constraints.Decoders);
        Assert.Equal(["semantic", "acoustic", "decode"], Constraints.Stages);
    }

    [RealYue2HeadersFact]
    [Trait("Category", "RealWeights")]
    public void TheLegacyFilesTensorsAreTheCheckpointsVaeTensorsByNameAndShape()
    {
        SafeTensorHeader legacy = SafeTensorHeaderReader.Read(RealYue2HeadersFactAttribute.Legacy);
        SafeTensorHeader checkpoint = SafeTensorHeaderReader.Read(RealYue2HeadersFactAttribute.Checkpoint);

        Dictionary<string, TensorShape> inCheckpoint = checkpoint.Tensors.Where(t => t.Key.StartsWith("vae.", StringComparison.Ordinal))
            .ToDictionary(t => t.Key["vae.".Length..], t => t.Value.Shape, StringComparer.Ordinal);

        Assert.Equal(435, legacy.Tensors.Count);
        Assert.Equal([.. inCheckpoint.Keys.Order()], [.. legacy.Tensors.Keys.Order()]);
        Assert.All(legacy.Tensors, t => Assert.Equal(inCheckpoint[t.Key], t.Value.Shape));
    }
}
