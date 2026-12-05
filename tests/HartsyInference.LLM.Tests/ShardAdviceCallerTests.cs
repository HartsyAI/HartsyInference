using HartsyInference.Core.Tensors;
using HartsyInference.LLM.DeepSeekV41;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.LLM.Kimi;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>Which loaders map their shards <c>MADV_RANDOM</c> (the sparse-expert readers) and which do not, and how the MiniMax-M3 loader reads:
/// converted weights in file order through owned copies, to the same bytes as producing them from the mapping. The advice checked is the one
/// requested, which only Linux applies.</summary>
public sealed class ShardAdviceCallerTests : IDisposable
{
    private const string TextPrefix = "language_model.";
    private const string EngramTable = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "hartsy-advice-llm-" + Guid.NewGuid().ToString("N"));

    public ShardAdviceCallerTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private void SaveOne(string fileName)
    {
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal) { ["a.weight"] = new Tensor(new TensorShape(4, 8), DType.BF16) };
        SafeTensorsWriter.Save(Path.Combine(_dir, fileName), tensors);
        foreach (Tensor t in tensors.Values) t.Dispose();
    }

    private static void AssertMappedWith(ShardedSafeTensorSet set, bool adviseRandom)
    {
        List<SafeTensorShard> mapped = [.. set.Shards.Where(static shard => shard.IsMapped)];
        Assert.NotEmpty(mapped);
        Assert.All(mapped, shard => Assert.Equal(adviseRandom, shard.AdvisedRandom));
    }

    [Fact]
    public void KimiMapsItsShardsForSparseExpertReads()
    {
        const string shard = "model-00001-of-00001.safetensors";
        SaveOne(shard);
        File.WriteAllText(Path.Combine(_dir, "model.safetensors.index.json"), "{\"weight_map\":{\"a.weight\":\"" + shard + "\"}}");

        using KimiK31CheckpointWeights weights = KimiK31CheckpointWeights.Open(_dir);
        using Tensor view = weights.Read("a.weight");
        AssertMappedWith(weights.Set, adviseRandom: true);
    }

    [Fact]
    public void BlockFp8CheckpointsMapTheirShardsForSparseExpertReads()
    {
        SaveOne("model.safetensors");

        using BlockFp8CheckpointWeights weights = BlockFp8CheckpointWeights.Open(_dir, "test");
        using Tensor view = weights.Read("a.weight");
        AssertMappedWith(weights.Checkpoint.Set, adviseRandom: true);
    }

    [Fact]
    public void ErgoMapsItsShardsForSparseExpertReads()
    {
        using ErgoHfLoader loader = ErgoHfLoader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", "tiny", "mxfp4"));
        AssertMappedWith(loader.Shards, adviseRandom: true);
    }

    [Fact]
    public void ErgoLayerRangeLoadsMapTheirShardsForSparseExpertReads()
    {
        using ErgoHfLoader loader = ErgoHfLoader.LoadLayers(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", "tiny", "mxfp4"), 0, 1);
        AssertMappedWith(loader.Shards, adviseRandom: true);
    }

    [Fact]
    public void DeepSeekV41OpensItsShardsForSparseExpertReads()
    {
        // No DeepSeek-V4.1 fixture exists; this pins the options Open passes to OpenIndex.
        ShardSetOptions options = DeepSeekV41Checkpoint.ShardOptions(["engram.safetensors"], QuantFlavor.Official);
        Assert.True(options.AdviseRandom);
        Assert.Equal(["engram.safetensors"], options.PreadOnlyShards);
    }

    [Fact]
    public void Hy4FlashMapsItsTablesForRowReadsWithOrWithoutAnIndex()
    {
        string data = Hy4FlashData();
        using (Hy4FlashCheckpoint files = Hy4FlashCheckpoint.Open(data))
        {
            using Tensor table = files.Read(EngramTable);
            AssertMappedWith(files.Set, adviseRandom: true);
        }

        const string shard = "model-00001-of-00001.safetensors";
        File.Copy(Path.Combine(data, "config.json"), Path.Combine(_dir, "config.json"));
        File.Copy(Path.Combine(data, "weights.safetensors"), Path.Combine(_dir, shard));
        List<string> names;
        using (ShardedSafeTensorSet probe = ShardedSafeTensorSet.OpenFiles([Path.Combine(_dir, shard)]))
            names = [.. probe.Inventory.Keys];
        File.WriteAllText(Path.Combine(_dir, "model.safetensors.index.json"),
            System.Text.Json.JsonSerializer.Serialize(new Dictionary<string, Dictionary<string, string>>
            {
                ["weight_map"] = names.ToDictionary(static name => name, static _ => shard, StringComparer.Ordinal),
            }));
        using Hy4FlashCheckpoint indexed = Hy4FlashCheckpoint.Open(_dir);
        using Tensor indexedTable = indexed.Read(EngramTable);
        AssertMappedWith(indexed.Set, adviseRandom: true);
    }

    private static string Hy4FlashData()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir is not null && !Directory.Exists(Path.Combine(dir, "tests", "python-reference", "hy4_flash", "data", "bf16")))
            dir = Path.GetDirectoryName(dir);
        return dir is null
            ? throw new DirectoryNotFoundException("tests/python-reference/hy4_flash/data/bf16 not found.")
            : Path.Combine(dir, "tests", "python-reference", "hy4_flash", "data", "bf16");
    }

    [Fact]
    public void MiniMaxM3KeepsStoredWeightsAsViewsOfAMappingWithReadahead()
    {
        MiniMaxM3TinyCheckpoint.Write(_dir);
        HfQuantCheckpoint? opened = null;

        using MiniMaxM3HfLoader loader = MiniMaxM3HfLoader.Load(_dir, DType.F32, 0, checkpoint => opened = checkpoint);
        Assert.NotNull(opened);
        AssertMappedWith(opened.Set, adviseRandom: false);
        Assert.All(loader.Weights.Values, static weight => Assert.False(weight.OwnsMemory));
    }

    [Theory]
    [InlineData("BF16")]
    [InlineData("Q8_0")]
    public unsafe void MiniMaxM3ConvertsInFileOrderFromOwnedCopiesToTheSameBytes(string typeName)
    {
        DType weightType = typeName == "BF16" ? DType.BF16 : DType.Q8_0;
        MiniMaxM3TinyCheckpoint.Write(_dir);
        List<(long Offset, int Bytes)> reads = [];

        using MiniMaxM3HfLoader loader = MiniMaxM3HfLoader.Load(_dir, weightType, 0,
            checkpoint => checkpoint.Set.ReadObserver = (_, offset, bytes) => reads.Add((offset, bytes)));

        // The oracle: every weight produced straight from the mapping, as the loader did before.
        using HfQuantCheckpoint oracle = HfQuantCheckpoint.Open(_dir);
        int compared = 0;
        long converted = 0;
        foreach ((string name, HfQuantWeight w) in oracle.Weights)
        {
            if (!name.StartsWith(TextPrefix, StringComparison.Ordinal)) continue;
            string engineName = MiniMaxM3HfLoader.EngineName(name[TextPrefix.Length..]);
            bool matrix = w.Shape.Rank == 2 && !engineName.EndsWith("mlp.gate.weight", StringComparison.Ordinal);
            DType type = matrix && (!weightType.IsQuantized || w.Shape[1] % weightType.BlockElementCount == 0) ? weightType : DType.F32;
            using Tensor expected = oracle.Produce(name, type);
            Tensor actual = loader.Weights[engineName];
            Assert.Equal(expected.DType, actual.DType);
            Assert.Equal(expected.Shape, actual.Shape);
            long bytes = expected.DType.ComputeByteCount(expected.ElementCount);
            Assert.True(new ReadOnlySpan<byte>(expected.DataPointer, checked((int)bytes)).SequenceEqual(new ReadOnlySpan<byte>(actual.DataPointer, (int)bytes)),
                $"'{name}' as {type.Name} differs from producing it from the mapping");
            bool kept = w.Storage == HfWeightStorage.Plain && w.StoredDType == type;
            Assert.Equal(!kept, actual.OwnsMemory);
            // The fixture stores plain unstacked weights only, so a converted weight's source is its own bytes in the stored dtype.
            Assert.Equal(HfWeightStorage.Plain, w.Storage);
            Assert.Null(w.StackedSource);
            if (!kept) converted += w.StoredDType.ComputeByteCount(w.Shape.ElementCount);
            compared++;
        }

        Assert.Equal(loader.Weights.Count, compared);
        Assert.True(converted > 0, "the fixture converts no weight at this type");
        // One shard: every converted weight's bytes read once, front to back.
        Assert.Equal(converted, reads.Sum(static r => (long)r.Bytes));
        for (int i = 1; i < reads.Count; i++)
            Assert.True(reads[i].Offset >= reads[i - 1].Offset + reads[i - 1].Bytes, $"read {i} at {reads[i].Offset} goes back");
    }
}
