using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>A llama.cpp split GGUF loads every part when the first part is the entry point, and a missing part fails with the missing file names.</summary>
public sealed class GgufSplitLoaderTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "gguf-split-" + Guid.NewGuid().ToString("N"));

    public GgufSplitLoaderTests() => Directory.CreateDirectory(_root);

    [Fact]
    public void Load_FirstSplitPart_LoadsTensorsFromEveryPart()
    {
        string directory = Path.Combine(_root, "complete");
        Directory.CreateDirectory(directory);
        string first = WritePart(directory, index: 1, count: 2, "one.weight", 1f, tensorCount: 2);
        WritePart(directory, index: 2, count: 2, "two.weight", 2f, tensorCount: 2);

        using GgufLoader loader = new();
        loader.Load(first);

        Assert.Equal(2, loader.Descriptors.Count);
        Assert.Contains(loader.Descriptors.Values, descriptor => descriptor.Part == 0);
        Assert.Contains(loader.Descriptors.Values, descriptor => descriptor.Part == 1);
        using Tensor one = loader.GetTensor("one.weight");
        using Tensor two = loader.GetTensor("two.weight");
        Assert.Equal(1f, one.AsReadOnlySpan<float>()[0]);
        Assert.Equal(2f, two.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void PlanningProbeChecksEachShardAndNeverKeepsAFileHandle()
    {
        string first = WritePart(_root, 1, 2, "one.weight", 1f, 2);
        string second = WritePart(_root, 2, 2, "two.weight", 2f, 2);
        DateTime stamp = File.GetLastWriteTimeUtc(second);
        using (GgufLoader original = new())
        {
            original.Load(first, reuseHeaders: true);
            original.Descriptors["two.weight"].Part = 99;
            original.Metadata.Add("general.architecture", "mutated");
        }
        using (GgufLoader repeated = new())
        {
            repeated.Load(first, reuseHeaders: true);
            Assert.Equal(1, repeated.Descriptors["two.weight"].Part);
            Assert.Equal("test", repeated.Metadata.GetString("general.architecture"));
        }

        File.Delete(second);
        WritePart(_root, 2, 2, "new.weight", 3f, 2);
        File.SetLastWriteTimeUtc(second, stamp);
        using GgufLoader changed = new();
        changed.Load(first, reuseHeaders: true);
        Assert.False(changed.Descriptors.ContainsKey("two.weight"));
        using Tensor newWeight = changed.GetTensor("new.weight");
        Assert.Equal(3f, newWeight.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void Load_MissingSplitPart_ThrowsAnActionableError()
    {
        string directory = Path.Combine(_root, "missing");
        Directory.CreateDirectory(directory);
        string first = WritePart(directory, index: 1, count: 2, "one.weight", 1f, tensorCount: 1);

        using GgufLoader loader = new();
        UnsupportedModelException error = Assert.Throws<UnsupportedModelException>(() => loader.Load(first));

        Assert.Contains("incomplete", error.Message, StringComparison.Ordinal);
        Assert.Contains("split-model-00002-of-00002.gguf", error.Message, StringComparison.Ordinal);
    }

    private static string WritePart(string directory, int index, int count, string tensorName, float value, int tensorCount)
    {
        string path = Path.Combine(directory, $"split-model-{index:D5}-of-{count:D5}.gguf");
        using Tensor tensor = new(new TensorShape(1), DType.F32);
        tensor.AsSpan<float>()[0] = value;
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", "test");
        writer.SetMetadata("split.count", (ulong)count);
        writer.SetMetadata("split.no", (ulong)(index - 1));
        writer.SetMetadata("split.tensors.count", (ulong)tensorCount);
        writer.AddTensor(tensorName, tensor);
        writer.Flush();
        return path;
    }

    public void Dispose()
    {
        if (Directory.Exists(_root))
            Directory.Delete(_root, recursive: true);
    }
}
