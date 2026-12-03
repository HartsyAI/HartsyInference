using System.IO.Compression;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Ergo;

/// <summary>Key, shape and dtype checks against the real safetensors header inventories of the two Ergo checkpoints (headers only, no tensor data).</summary>
public sealed class ErgoWeightMapTests
{
    private const string Mxfp4Revision = "746d7568105afa62f08e88f7632cef007897e1be";
    private const string Bf16Revision = "173c7520f36aca27fd694aeb5835c42b1a182827";

    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", name);

    private static ErgoHfConfig Config(string variant) => ErgoHfConfig.Load(Fixture($"{variant}.config.json"));

    private static JsonDocument Document(string variant)
    {
        using FileStream file = File.OpenRead(Fixture($"{variant}.tensors.json.gz"));
        using GZipStream gzip = new(file, CompressionMode.Decompress);
        return JsonDocument.Parse(gzip);
    }

    private static List<CheckpointTensorInfo> Tensors(string variant)
    {
        using JsonDocument document = Document(variant);
        List<CheckpointTensorInfo> list = [];
        foreach (JsonElement row in document.RootElement.GetProperty("tensors").EnumerateArray())
        {
            long[] shape = [.. row[2].EnumerateArray().Select(static e => e.GetInt64())];
            list.Add(new CheckpointTensorInfo(row[0].GetString()!, row[1].GetString()!, shape, row[3].GetInt64()));
        }
        return list;
    }

    [Theory]
    [InlineData("mxfp4", 1149, 126)]
    [InlineData("bf16", 1149, 0)]
    public void RealInventory_MapsEveryKeyShapeAndDtype(string variant, int mapped, int scaleCompanions)
    {
        List<CheckpointTensorInfo> tensors = Tensors(variant);

        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config(variant), tensors);

        coverage.RequireComplete();
        Assert.Equal(mapped, coverage.Keys.Mapped);
        Assert.Equal(scaleCompanions, coverage.Keys.ScaleCompanions);
        Assert.Equal(tensors.Count, coverage.Keys.Total);
        Assert.Equal(tensors.Count, ErgoWeightMap.ExpectedKeys(Config(variant)).Count);
    }

    [Theory]
    [InlineData("mxfp4", Mxfp4Revision, 1275, 625_993_710_592L)]
    [InlineData("bf16", Bf16Revision, 1149, 2_215_668_481_024L)]
    public void InventoryProvenance_IsPinned(string variant, string revision, int tensors, long bytes)
    {
        using JsonDocument document = Document(variant);

        Assert.Equal(revision, document.RootElement.GetProperty("revision").GetString());
        Assert.Equal(tensors, document.RootElement.GetProperty("tensors").GetArrayLength());
        Assert.Equal(bytes, document.RootElement.GetProperty("tensors").EnumerateArray().Sum(static r => r[3].GetInt64()));
    }

    [Fact]
    public void Mxfp4LayerSizes_MatchTheShardsOnTheHub()
    {
        Dictionary<string, long> byLayer = [];
        foreach (CheckpointTensorInfo t in Tensors("mxfp4"))
        {
            string key = t.Name.StartsWith("layers.", StringComparison.Ordinal) ? t.Name.Split('.')[1] : "top";
            byLayer[key] = byLayer.GetValueOrDefault(key) + t.Bytes;
        }

        Assert.Equal(12_884_934_656L, byLayer["top"]);
        Assert.Equal(1_375_929_344L, byLayer["0"]);
        Assert.All(Enumerable.Range(1, 63), i => Assert.Equal(9_710_045_184L, byLayer[i.ToString(System.Globalization.CultureInfo.InvariantCulture)]));
    }

    [Fact]
    public void OutputIsBf16AndEmbeddingIsF32()
    {
        Dictionary<string, CheckpointTensorInfo> byName = Tensors("mxfp4").ToDictionary(static t => t.Name, StringComparer.Ordinal);

        Assert.Equal("BF16", byName["output.weight"].DType);
        Assert.Equal("F32", byName["tok_embeddings.weight"].DType);
        Assert.Equal(262144L * 8192 * 4, byName["tok_embeddings.weight"].Bytes);
        Assert.Equal(262144L * 8192 * 2, byName["output.weight"].Bytes);
    }

    [Fact]
    public void Bf16Inventory_AgainstTheMxfp4Layout_IsRejected()
    {
        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config("mxfp4"), Tensors("bf16"));

        Assert.NotEmpty(coverage.Keys.Missing);
        Assert.Contains("layers.1.feed_forward.up_proj_scale", coverage.Keys.Missing);
        Assert.NotEmpty(coverage.DtypeMismatches);
        Assert.Throws<InvalidDataException>(coverage.RequireComplete);
    }

    [Fact]
    public void Mxfp4Inventory_AgainstTheBf16Layout_IsRejected()
    {
        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config("bf16"), Tensors("mxfp4"));

        Assert.Contains("layers.1.feed_forward.up_proj_scale", coverage.Keys.Unmapped);
        Assert.NotEmpty(coverage.ShapeMismatches);
        Assert.Throws<InvalidDataException>(coverage.RequireComplete);
    }

    [Fact]
    public void MissingKey_IsReported()
    {
        List<CheckpointTensorInfo> tensors = Tensors("mxfp4");
        tensors.RemoveAll(static t => t.Name == "layers.7.feed_forward.router_bias");

        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config("mxfp4"), tensors);

        Assert.Equal(["layers.7.feed_forward.router_bias"], coverage.Keys.Missing);
        Assert.Throws<InvalidDataException>(coverage.RequireComplete);
    }

    [Fact]
    public void UnknownAndDuplicateKeys_AreUnmapped()
    {
        List<CheckpointTensorInfo> tensors = Tensors("mxfp4");
        tensors.Add(new CheckpointTensorInfo("layers.3.attention.rotary_emb.inv_freq", "F32", [64], 256));
        tensors.Add(tensors[0]);

        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config("mxfp4"), tensors);

        Assert.Equal(2, coverage.Keys.Unmapped.Count);
        Assert.Contains("layers.3.attention.rotary_emb.inv_freq", coverage.Keys.Unmapped);
        Assert.Contains(tensors[0].Name, coverage.Keys.Unmapped);
    }

    [Fact]
    public void OneTransposedExpertStack_IsAShapeMismatch()
    {
        List<CheckpointTensorInfo> tensors = Tensors("bf16");
        int i = tensors.FindIndex(static t => t.Name == "layers.9.feed_forward.down_proj");
        tensors[i] = tensors[i] with { Shape = [256, 8192, 4096] };

        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config("bf16"), tensors);

        Assert.Single(coverage.ShapeMismatches);
        Assert.Contains("layers.9.feed_forward.down_proj", coverage.ShapeMismatches[0]);
    }

    [Fact]
    public void WrongDtype_IsReported()
    {
        List<CheckpointTensorInfo> tensors = Tensors("mxfp4");
        int i = tensors.FindIndex(static t => t.Name == "layers.2.post_ffn_residual.scale");
        tensors[i] = tensors[i] with { DType = "BF16" };

        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config("mxfp4"), tensors);

        Assert.Equal(["layers.2.post_ffn_residual.scale is BF16, expected F32"], coverage.DtypeMismatches);
    }

    [Theory]
    [InlineData("mxfp4.config.json", "898f80bc1fd903ea427308eba3c1f0a67bc30f6e58cf31455ccbdf76ec9538f5")]
    [InlineData("bf16.config.json", "f57d7aae41634f1348aa973799d6309adbf6a3073ea2999b1618c805c86c243b")]
    [InlineData("generation_config.json", "7d7096774bbf2ee16b5b4ed86703a2a5baa982dd18e7301eca438123da2ffe36")]
    [InlineData("tokenizer_config.json", "de4a4da1aa15630d853359abaae977b0dc5c1566b97b0925eacdc03942e2b627")]
    [InlineData("chat_template.jinja", "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a")]
    public void CommittedAssets_MatchTheHashesOfThePinnedRepositories(string file, string sha256)
    {
        string text = File.ReadAllText(Fixture(file)).Replace("\r\n", "\n", StringComparison.Ordinal);

        string actual = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

        Assert.Equal(sha256, actual);
    }

    [Fact]
    public void ATensorWhoseByteCountDisagreesWithItsShapeAndDtype_IsReported()
    {
        List<CheckpointTensorInfo> tensors = Tensors("mxfp4");
        int at = tensors.FindIndex(static t => t.Name == "layers.1.attention.wqkv.weight");
        tensors[at] = tensors[at] with { Bytes = tensors[at].Bytes - 2 };

        ErgoWeightCoverage coverage = ErgoWeightMap.Check(Config("mxfp4"), tensors);

        Assert.Contains(coverage.ShapeMismatches, static m => m.Contains("layers.1.attention.wqkv.weight", StringComparison.Ordinal) && m.Contains("bytes", StringComparison.Ordinal));
        Assert.Throws<InvalidDataException>(coverage.RequireComplete);
    }
}
