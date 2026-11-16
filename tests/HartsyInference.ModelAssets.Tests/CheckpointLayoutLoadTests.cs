using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>Which files <see cref="SafeTensorsShardLoader.LoadCheckpoint"/> reads for each folder layout: the merged
/// single file wins, then the index's shards, then a glob. Synthetic F32 files, one tensor each, so the tensor names
/// show exactly what was loaded.</summary>
public sealed class CheckpointLayoutLoadTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "hartsy-layout-" + Guid.NewGuid().ToString("N"));

    public CheckpointLayoutLoadTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [Fact]
    public void SingleFileLoadsAloneEvenWhenShardsAndIndexSitBesideIt()
    {
        WriteSafetensors(Path.Combine(_dir, "model.safetensors"), "single.weight");
        WriteSafetensors(Path.Combine(_dir, "model-00001-of-00002.safetensors"), "shard.a");
        WriteSafetensors(Path.Combine(_dir, "model-00002-of-00002.safetensors"), "shard.b");
        WriteIndex(new Dictionary<string, string> { ["shard.a"] = "model-00001-of-00002.safetensors", ["shard.b"] = "model-00002-of-00002.safetensors" });

        using SafeTensorsShardLoader loader = new();
        string layout = loader.LoadCheckpoint(_dir);

        Assert.Equal("single", layout);
        Assert.Equal(["single.weight"], loader.TensorNames.OrderBy(n => n, StringComparer.Ordinal).ToArray());
    }

    [Fact]
    public void IndexShardsLoadWhenThereIsNoSingleFile()
    {
        WriteSafetensors(Path.Combine(_dir, "model-00001-of-00002.safetensors"), "shard.a");
        WriteSafetensors(Path.Combine(_dir, "model-00002-of-00002.safetensors"), "shard.b");
        WriteIndex(new Dictionary<string, string> { ["shard.a"] = "model-00001-of-00002.safetensors", ["shard.b"] = "model-00002-of-00002.safetensors" });

        using SafeTensorsShardLoader loader = new();
        string layout = loader.LoadCheckpoint(_dir);

        Assert.Equal("index", layout);
        Assert.Equal(["shard.a", "shard.b"], loader.TensorNames.OrderBy(n => n, StringComparer.Ordinal).ToArray());
    }

    [Fact]
    public void IndexNamingAMissingShardFailsInsteadOfLoadingAPartialSet()
    {
        WriteSafetensors(Path.Combine(_dir, "model-00001-of-00002.safetensors"), "shard.a");
        WriteIndex(new Dictionary<string, string> { ["shard.a"] = "model-00001-of-00002.safetensors", ["shard.b"] = "model-00002-of-00002.safetensors" });

        using SafeTensorsShardLoader loader = new();

        Assert.Throws<FileNotFoundException>(() => loader.LoadCheckpoint(_dir));
    }

    [Fact]
    public void WithoutSingleFileOrIndexEverySafetensorsInTheFolderLoads()
    {
        WriteSafetensors(Path.Combine(_dir, "vibevoice-1_5b_bf16-00001-of-00002.safetensors"), "a");
        WriteSafetensors(Path.Combine(_dir, "vibevoice-1_5b_bf16-00002-of-00002.safetensors"), "b");

        using SafeTensorsShardLoader loader = new();
        string layout = loader.LoadCheckpoint(_dir);

        Assert.Equal("glob", layout);
        Assert.Equal(["a", "b"], loader.TensorNames.OrderBy(n => n, StringComparer.Ordinal).ToArray());
    }

    /// <summary>Writes a one-tensor F32 safetensors file: a u64 header length, the JSON header, then the data.</summary>
    private static void WriteSafetensors(string path, string tensorName)
    {
        byte[] data = new byte[sizeof(float)];
        Dictionary<string, object> header = new()
        {
            [tensorName] = new Dictionary<string, object>
            {
                ["dtype"] = "F32",
                ["shape"] = new[] { 1 },
                ["data_offsets"] = new[] { 0, data.Length },
            },
        };
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
        using FileStream stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((long)json.Length));
        stream.Write(json);
        stream.Write(data);
    }

    private void WriteIndex(Dictionary<string, string> weightMap)
    {
        string json = JsonSerializer.Serialize(new Dictionary<string, object> { ["weight_map"] = weightMap });
        File.WriteAllText(Path.Combine(_dir, "model.safetensors.index.json"), json, Encoding.UTF8);
    }
}
