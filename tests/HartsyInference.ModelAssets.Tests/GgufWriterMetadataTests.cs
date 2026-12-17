using Xunit;
using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The writer's metadata cases. A file of the value kinds it wrote before <c>long[]</c> was added is the same bytes: the digest below was taken on <c>main</c> (before the
/// <c>long[]</c> case) and on this branch, and both gave it.</summary>
public sealed class GgufWriterMetadataTests : IDisposable
{
    private const string PreLongArrayDigest = "0DA941F00F0A7FAEDE2A3CE93F3C938DEE3A3B77D215B1826A75AE2EEDA3300B";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "gguf-meta-" + Guid.NewGuid().ToString("N"));

    public GgufWriterMetadataTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void AFileWithoutLongArrays_IsByteIdenticalToWhatMainWrote()
    {
        string path = Path.Combine(_dir, "a.gguf");
        using (GgufWriter writer = new(path))
        {
            writer.SetMetadata("general.architecture", "test");
            writer.SetMetadata("a.u32", 7u);
            writer.SetMetadata("a.i32", -3);
            writer.SetMetadata("a.f32", 1.5f);
            writer.SetMetadata("a.bool", true);
            writer.SetMetadata("a.u64", 9UL);
            writer.SetMetadata("a.strs", new[] { "x", "yz" });
            writer.SetMetadata("a.ints", new[] { 1, 2, 3 });
            writer.SetMetadata("a.uints", new[] { 4u, 5u });
            writer.SetMetadata("a.floats", new[] { 0.5f, 2f });
            writer.SetMetadata("a.bools", new[] { true, false });
            writer.AddTensor("w", Filled(2, 3));
            writer.Flush();
        }

        string digest = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));
        Assert.True(digest == PreLongArrayDigest, "digest " + digest);
    }

    [Fact]
    public void ALongArray_IsWrittenAsInt64Values_AndReadBack()
    {
        string path = Path.Combine(_dir, "b.gguf");
        using (GgufWriter writer = new(path))
        {
            writer.SetMetadata("general.architecture", "test");
            writer.SetMetadata("a.longs", new long[] { 1, 1L << 40 });
            writer.AddTensor("w", Filled(1, 2));
            writer.Flush();
        }

        using GgufLoader loader = new();
        loader.Load(path);

        Assert.True(loader.Metadata.TryGetValue("a.longs", out object? value));
        Assert.Equal(new long[] { 1, 1L << 40 }, Assert.IsType<long[]>(value));
    }

    private static Tensor Filled(params int[] dims)
    {
        Tensor t = new(new TensorShape([.. dims.Select(static d => (long)d)]), DType.F32);
        Span<float> data = t.AsSpan<float>();
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = i + 1;
        }
        return t;
    }
}
