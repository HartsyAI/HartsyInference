using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The PLE width on the real 35B-A3B header, through the production path: metadata to <see cref="Qwen4GgufConfig.Read"/>, the table
/// wiring in <see cref="Qwen4GgufWeights.PleRows"/>, and <see cref="Qwen4PleLayer.Create"/>. The fixture is the metadata keys the reader and the
/// table wiring consume, copied from the real shard. The per-head key on disk is 128; the table rows are 128 wide and there are 16 heads.</summary>
public sealed class Qwen4PleRealShapeTests
{
    private static readonly string FixtureDir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    /// <summary>The real table has 160,003,584 rows; the shape test only needs a small table of the same width.</summary>
    private const int TableRows = 4096;

    [Fact]
    public void PerHeadKeyAt128_WithTableWidth128_BuildsThe2048WidePleLayer()
    {
        GgufMetadata meta = LoadMetadata();
        Assert.Equal(128, meta.GetInteger("qwen4exp.embedding_length_per_layer_input"));

        Qwen4Config cfg = Qwen4GgufConfig.Read(meta, vocabSize: 248320, pleTableWidth: 128);

        Assert.Equal(16, cfg.PleHeads);
        Assert.Equal(2048, cfg.PleEmbedDim);
        using Tensor table = new(new TensorShape(TableRows, 128), DType.F32);
        Dictionary<string, IRowTable> rows = Qwen4GgufWeights.PleRows(meta, table, cfg);
        Qwen4PleLayer layer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], PleWeights(cfg), rows);
        Assert.NotNull(layer);
    }

    [Fact]
    public void PleLayers_WithoutATableWidth_AreRefused()
    {
        Assert.Throws<InvalidDataException>(() => Qwen4GgufConfig.Read(LoadMetadata(), vocabSize: 248320, pleTableWidth: 0));
    }

    [Fact]
    public void EmbedDimThatIsNotHeadsTimesWidth_IsStillRefusedByTheLayer()
    {
        GgufMetadata meta = LoadMetadata();
        Qwen4Config cfg = Qwen4GgufConfig.Read(meta, vocabSize: 248320, pleTableWidth: 128);
        using Tensor table = new(new TensorShape(TableRows, 128), DType.F32);
        Dictionary<string, IRowTable> rows = Qwen4GgufWeights.PleRows(meta, table, cfg);
        Qwen4Config mismatched = cfg with { PleEmbedDim = 128 };
        Assert.Throws<InvalidDataException>(() => Qwen4PleLayer.Create(mismatched, mismatched.PleLayers[0], PleWeights(mismatched), rows));
    }

    /// <summary>The GGUF metadata the fixture holds, read through the same accessors the loader uses.</summary>
    internal static GgufMetadata LoadMetadata()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(FixtureDir, "real_35b_a3b_ple_metadata.json")));
        GgufMetadata meta = new();
        foreach (JsonProperty p in doc.RootElement.EnumerateObject())
            meta.Add("qwen4exp." + p.Name, ToValue(p.Name, p.Value));
        return meta;
    }

    private static object ToValue(string name, JsonElement v) => v.ValueKind switch
    {
        JsonValueKind.Array when v.EnumerateArray().All(static e => e.ValueKind is JsonValueKind.True or JsonValueKind.False) =>
            v.EnumerateArray().Select(static e => e.GetBoolean()).ToArray(),
        JsonValueKind.Array when name is "ple.layer_multipliers" or "ple.head_offsets" or "ple.head_vocab_sizes" =>
            v.EnumerateArray().Select(static e => e.GetInt64()).ToArray(),
        JsonValueKind.Array => v.EnumerateArray().Select(static e => e.GetInt32()).ToArray(),
        _ => v.TryGetInt32(out int i) ? (object)i : (object)v.GetSingle(),
    };

    /// <summary>The PLE layer's float weights. Create only stores them, so the test gives empty arrays: it checks shapes, not values.</summary>
    private static Dictionary<string, float[]> PleWeights(Qwen4Config cfg)
    {
        string prefix = $"model.language_model.layers.{cfg.PleLayers[0]}.ple.";
        return new Dictionary<string, float[]>(StringComparer.Ordinal)
        {
            [prefix + "key_proj.weight"] = [],
            [prefix + "value_proj.weight"] = [],
            [prefix + "norm_key.weight"] = [],
            [prefix + "norm_query.weight"] = [],
            [prefix + "norm_conv.weight"] = [],
            [prefix + "conv1d.weight"] = [],
        };
    }
}
