using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The PLE layer's shape contract, checked against the real 35B-A3B text config (copied as a fixture, values only). The layer
/// writes <c>ngram_heads × table width</c> values into one embedding of <c>ple_embed_dim</c>; the real qwen4exp GGUF stores the per-head
/// width (128) under its embedding key, so the total must come from the table. No weights are read: the table is shapes and buffers only.</summary>
public sealed class Qwen4PleRealShapeTests
{
    private static readonly string FixtureDir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Fact]
    public void RealConfig_TableWidthTimesHeads_IsThePleEmbedDim()
    {
        Qwen4Config cfg = RealConfig();
        Assert.Equal(2048, cfg.PleEmbedDim);
        Assert.Equal(16, (cfg.NgramSize - 1) * cfg.HeadsPerNgram);
        Assert.NotNull(BuildLayer(cfg, tableWidth: 128));
    }

    [Fact]
    public void GgufKeyWithThePerHeadWidth_IsCorrectedFromTheTable()
    {
        // The GGUF on disk declares embedding_length_per_layer_input = 128; the table rows are 128 wide.
        Qwen4Config fromKey = RealConfig() with { PleEmbedDim = 128 };
        Qwen4Config corrected = Qwen4GgufWeights.WithPleTotal(fromKey, tableWidth: 128);
        Assert.Equal(2048, corrected.PleEmbedDim);
        Assert.NotNull(BuildLayer(corrected, tableWidth: 128));
    }

    [Fact]
    public void WidthNotTimesHeadsIntoTheEmbedDim_IsStillRefused()
    {
        Qwen4Config mismatched = RealConfig() with { PleEmbedDim = 128 };
        Assert.Throws<InvalidDataException>(() => BuildLayer(mismatched, tableWidth: 128));
    }

    [Fact]
    public void TinyFixtureLayout_IsUnchanged()
    {
        Qwen4Config tiny = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(FixtureDir, "tiny_ple", "model", "config.json")));
        int heads = (tiny.NgramSize - 1) * tiny.HeadsPerNgram;
        int width = tiny.PleEmbedDim / heads;
        Assert.Equal(tiny.PleEmbedDim, Qwen4GgufWeights.WithPleTotal(tiny, width).PleEmbedDim);
        Assert.NotNull(BuildLayer(tiny, width));
    }

    private static Qwen4Config RealConfig() =>
        Qwen4Config.FromJson(File.ReadAllText(Path.Combine(FixtureDir, "real_35b_a3b_text_config.json")));

    /// <summary>Builds the PLE layer the config names, over a table of <paramref name="tableWidth"/> columns and shape-only buffers.</summary>
    private static Qwen4PleLayer BuildLayer(Qwen4Config cfg, long tableWidth)
    {
        int layer = cfg.PleLayers.First();
        string prefix = $"model.language_model.layers.{layer}.ple.";
        string ek = prefix + "ple_embedding.";
        string shard = ek + "ngram_embedding.shard_0.weight";
        int heads = (cfg.NgramSize - 1) * cfg.HeadsPerNgram;
        ShapeOnlyTable table = new(rows: 4096, width: (int)tableWidth, shardKey: shard, buffers: new Dictionary<string, long[]>(StringComparer.Ordinal)
        {
            [ek + "layer_multipliers"] = new long[cfg.NgramSize],
            [ek + "ngram_heads_vocab_sizes"] = new long[heads],
            [ek + "ngram_heads_offsets"] = new long[heads],
        });
        Dictionary<string, IRowTable> fileOf = new(StringComparer.Ordinal)
        {
            [ek + "layer_multipliers"] = table,
            [ek + "ngram_heads_vocab_sizes"] = table,
            [ek + "ngram_heads_offsets"] = table,
            [shard] = table,
        };
        Dictionary<string, float[]> w = new(StringComparer.Ordinal)
        {
            [prefix + "key_proj.weight"] = [],
            [prefix + "value_proj.weight"] = [],
            [prefix + "norm_key.weight"] = [],
            [prefix + "norm_query.weight"] = [],
            [prefix + "norm_conv.weight"] = [],
            [prefix + "conv1d.weight"] = [],
        };
        return Qwen4PleLayer.Create(cfg, layer, w, fileOf);
    }

    /// <summary>Shapes and integer buffers only; no row is ever read.</summary>
    private sealed class ShapeOnlyTable(int rows, int width, string shardKey, Dictionary<string, long[]> buffers) : IRowTable
    {
        public int[] ShapeOf(string key) => key == shardKey ? [rows, width] : throw new KeyNotFoundException($"No shape for '{key}'.");

        public long[] ReadI64(string key) => buffers.TryGetValue(key, out long[]? values) ? values : throw new KeyNotFoundException(key);

        public float[] ReadRowsF32(string key, long firstRow, int rowCount, out int rowWidth) =>
            throw new NotSupportedException("ShapeOnlyTable serves shapes and buffers, not rows.");
    }
}
