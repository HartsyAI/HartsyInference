using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>How the quant cache converter reads its source and writes the cache: each shard once in ascending file order, in large chunks,
/// into owned copies, at most <see cref="GgufWriter.ProduceAhead"/> tensors ahead of a cache written front to back, holding tensor for
/// tensor what the converter wrote before. Synthetic checkpoints, no weights.</summary>
public sealed class HfQuantWeightCacheReadOrderTests : IDisposable
{
    private const string Shard0 = "model-00001-of-00002.safetensors";
    private const string Shard1 = "model-00002-of-00002.safetensors";
    private static readonly DateTime FixedWriteTime = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);
    private static readonly Dictionary<string, object> Identity = new() { ["hartsy.test.version"] = 1 };

    // Big enough that a tensor spans several read chunks (16 MiB) and leaves a short tail.
    private static readonly TensorShape Big = new(2048, 4352);
    private static readonly TensorShape Small = new(64, 256);

    /// <summary>The smallest read a spinning disk streams at near full speed.</summary>
    private const int MinimumReadBytes = 4 << 20;

    /// <summary>SHA-256 of the cache the converter wrote for <see cref="Layout"/> at 72e843b89, when it converted in ordinal name order
    /// straight from the mapping; <see cref="WriteOracle"/> must reproduce it.</summary>
    private const string OldConverterCacheSha256 = "C6F92B5A1B11CBBCDA442C3848C628DA4647B65B3590CD8ACC115528BDDCEFC0";

    // E4M3 codes with exact values.
    private static readonly byte[] Fp8Codes = [0x38, 0x40, 0x30, 0xB8, 0x40, 0x38, 0xB8, 0x30];

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "hartsy-readorder-" + Guid.NewGuid().ToString("N"));

    public HfQuantWeightCacheReadOrderTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>Each shard's insertion (file) order differs from the ordinal name order the old converter used: layers.10 sorts before
    /// layers.2, as in a real 64-layer checkpoint.</summary>
    private static readonly (string Shard, string Name, bool IsBig)[] Layout =
    [
        (Shard0, "m.layers.2.mlp.weight", true),
        (Shard0, "m.layers.0.mlp.weight", false),
        (Shard0, "m.layers.0.norm.weight", false),
        (Shard0, "m.layers.11.mlp.weight", false),
        (Shard0, "m.layers.1.mlp.weight", true),
        (Shard0, "m.layers.10.mlp.weight", false),
        (Shard1, "m.layers.9.mlp.weight", false),
        (Shard1, "m.layers.3.mlp.weight", true),
        (Shard1, "m.layers.30.mlp.weight", false),
        (Shard1, "m.layers.4.mlp.weight", false),
        (Shard1, "m.lm_head.weight", false),
    ];

    private IReadOnlyList<string> WriteCheckpoint()
    {
        int seed = 0;
        List<string> files = [];
        foreach (IGrouping<string, (string Shard, string Name, bool IsBig)> shard in Layout.GroupBy(l => l.Shard))
        {
            Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
            foreach ((string _, string name, bool isBig) in shard)
                tensors[name] = Values(name.EndsWith("norm.weight", StringComparison.Ordinal) ? new TensorShape(256) : isBig ? Big : Small, ++seed);
            files.Add(Save(shard.Key, tensors));
        }
        return files;
    }

    private string Save(string fileName, Dictionary<string, Tensor> tensors)
    {
        string path = Path.Combine(_dir, fileName);
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor t in tensors.Values) t.Dispose();
        // The cache records each shard's write time; pin it so the cache bytes are reproducible.
        File.SetLastWriteTimeUtc(path, FixedWriteTime);
        return path;
    }

    private static Tensor Values(TensorShape shape, int seed)
    {
        using Tensor f32 = new(shape, DType.F32);
        Span<float> span = f32.AsSpan<float>();
        // Integer arithmetic only, so the values (and the recorded cache hash) are the same on every platform's libm.
        for (int i = 0; i < span.Length; i++) span[i] = (int)((uint)(i * 2654435761u + (uint)seed * 40503u) % 2001u - 1000) / 256f;
        return f32.CastTo(DType.BF16);
    }

    private static Tensor Fp8(int rows, int cols)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F8E4M3);
        Span<byte> bytes = t.AsSpan<byte>();
        for (int i = 0; i < bytes.Length; i++) bytes[i] = Fp8Codes[(i * 7 + i / cols) % Fp8Codes.Length];
        return t;
    }

    /// <summary>Q8_0 for every matrix but the head, which casts to F32; the norm stays as stored and is borrowed.</summary>
    private static DType Target(HfQuantWeight w) =>
        w.Shape.Rank != 2 ? w.StoredDType : w.Name.EndsWith("lm_head.weight", StringComparison.Ordinal) ? DType.F32 : DType.Q8_0;

    [Fact]
    public void SourceIdentity_OfRegularFiles_IsEachShardsNameLengthAndWriteTime()
    {
        // The stamp every existing quant cache records: following links must leave it byte-identical for files that are not links.
        IReadOnlyList<string> files = WriteCheckpoint();
        using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles(files);
        string expected = string.Join(';', files.Select(f =>
        {
            FileInfo info = new(f);
            return string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{info.Name}:{info.Length}:{info.LastWriteTimeUtc.Ticks}");
        }));
        Assert.Equal(expected, checkpoint.SourceIdentity);
    }

    private static string NewCache(IReadOnlyList<string> files, string cache, int produceAhead, Action<ShardedSafeTensorSet>? observe = null)
    {
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles(files);
        observe?.Invoke(checkpoint.Set);
        (IReadOnlyDictionary<string, Tensor> _, IDisposable owner) = HfQuantWeightCache.Load(checkpoint, Target, cache, "test", "[test]",
            identity: Identity, produceAhead: produceAhead);
        owner.Dispose();
        return cache;
    }

    /// <summary>The converter as it was at 72e843b89: weights in ordinal name order, each produced straight from the mapping.</summary>
    private static string WriteOracle(IReadOnlyList<string> files, string cache)
    {
        using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles(files);
        GgufQuantError error = new();
        List<HfQuantWeight> converted = [.. checkpoint.Weights.Values.Where(w => !(w.Storage == HfWeightStorage.Plain && Target(w) == w.StoredDType))
            .OrderBy(w => w.Name, StringComparer.Ordinal)];
        // In the order the old converter added them: the source first, then the caller's identity.
        Dictionary<string, object> metadata = new(StringComparer.Ordinal) { ["hartsy.cache.source"] = checkpoint.SourceIdentity };
        foreach (KeyValuePair<string, object> kv in Identity) metadata[kv.Key] = kv.Value;
        using GgufLoader loader = GgufQuantCache.Open(cache, () => converted.Select(w =>
            new GgufCacheEntry(w.Name, w.Shape, Target(w), () => checkpoint.Produce(w.Name, Target(w), error))), "test", "[test]", metadata);
        return cache;
    }

    private static unsafe void AssertSameTensors(string expectedPath, string actualPath)
    {
        using GgufLoader expected = new(), actual = new();
        expected.Load(expectedPath);
        actual.Load(actualPath);
        static IEnumerable<string> Entries(GgufLoader loader) => loader.Metadata.Keys.Order(StringComparer.Ordinal)
            .Select(key => $"{key}={(loader.Metadata.TryGetValue(key, out object? value) ? Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture) : null)}");
        Assert.Equal(Entries(expected), Entries(actual));
        Assert.Equal(expected.Descriptors.Keys.Order(StringComparer.Ordinal), actual.Descriptors.Keys.Order(StringComparer.Ordinal));
        foreach (string name in expected.Descriptors.Keys)
        {
            using Tensor tensor = expected.GetTensor(name), other = actual.GetTensor(name);
            Assert.Equal(tensor.DType, other.DType);
            Assert.Equal(tensor.Shape, other.Shape);
            long bytes = tensor.DType.ComputeByteCount(tensor.ElementCount);
            Assert.True(new ReadOnlySpan<byte>(tensor.DataPointer, checked((int)bytes)).SequenceEqual(new ReadOnlySpan<byte>(other.DataPointer, (int)bytes)),
                $"'{name}' differs");
        }
    }

    /// <summary>Every tensor of the cache (and its metadata) is byte-for-byte what the old converter wrote; only the tensor order in the
    /// file changed, to the source order. The oracle is pinned to the old converter's recorded output.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void TheCacheHoldsTheOldConvertersTensorsInSourceOrder(int produceAhead)
    {
        IReadOnlyList<string> files = WriteCheckpoint();
        string oracle = WriteOracle(files, Path.Combine(_dir, "oracle", "test.gguf"));
        Assert.Equal(OldConverterCacheSha256, Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(oracle))));
        string cache = NewCache(files, Path.Combine(_dir, "_gguf-cache", "test.gguf"), produceAhead);
        AssertSameTensors(oracle, cache);

        using GgufLoader loader = new();
        loader.Load(cache);
        string[] byOffset = [.. loader.Descriptors.Values.OrderBy(d => d.RelativeOffset).Select(d => d.Name)];
        string[] sourceOrder = [.. Layout.Where(l => !l.Name.EndsWith("norm.weight", StringComparison.Ordinal)).Select(l => l.Name)];
        Assert.Equal(sourceOrder, byOffset);
    }

    /// <summary>A cache the old converter left (laid out by name) still matches and is mapped, not rebuilt: no version changed.</summary>
    [Fact]
    public void ANameOrderedCacheFromBeforeIsReused()
    {
        IReadOnlyList<string> files = WriteCheckpoint();
        string cache = WriteOracle(files, Path.Combine(_dir, "_gguf-cache", "test.gguf"));
        DateTime written = File.GetLastWriteTimeUtc(cache);
        byte[] before = File.ReadAllBytes(cache);
        NewCache(files, cache, produceAhead: 2);
        Assert.Equal(written, File.GetLastWriteTimeUtc(cache));
        Assert.Equal(before, File.ReadAllBytes(cache));
    }

    /// <summary>Every read the converter issues goes through <see cref="ShardedSafeTensorSet.ReadCopy"/>: shards in index order, each one
    /// front to back with no byte read twice, and every read but a tensor's last a full <see cref="ShardedSafeTensorSet.ReadChunkBytes"/>
    /// (at least <see cref="MinimumReadBytes"/>).</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void TheSourceIsReadOnceInAscendingOrderInLargeChunks(int produceAhead)
    {
        List<(int Shard, long Offset, int Bytes)> reads = [];
        NewCache(WriteCheckpoint(), Path.Combine(_dir, "_gguf-cache", "observed.gguf"), produceAhead,
            set => set.ReadObserver = (shard, offset, bytes) => { lock (reads) reads.Add((shard.Index, offset, bytes)); });

        Assert.True(ShardedSafeTensorSet.ReadChunkBytes >= MinimumReadBytes);
        AssertAscending(reads);
        // Every converted byte is read exactly once (the norm is borrowed as stored, not read).
        long converted = Layout.Where(l => !l.Name.EndsWith("norm.weight", StringComparison.Ordinal))
            .Sum(l => (l.IsBig ? Big : Small).ElementCount * 2);
        Assert.Equal(converted, reads.Sum(r => (long)r.Bytes));
        // A read shorter than a chunk only ends a tensor, so the big tensors read in full chunks plus one tail each.
        long bigBytes = Big.ElementCount * 2;
        Assert.Equal(Layout.Count(l => l.IsBig) * (bigBytes / ShardedSafeTensorSet.ReadChunkBytes),
            reads.Count(r => r.Bytes == ShardedSafeTensorSet.ReadChunkBytes));
        Assert.Equal(Layout.Length - 1, reads.Count(r => r.Bytes < ShardedSafeTensorSet.ReadChunkBytes));
    }

    private static void AssertAscending(List<(int Shard, long Offset, int Bytes)> reads)
    {
        Assert.Equal(reads.Select(r => r.Shard).Order(), reads.Select(r => r.Shard));
        foreach (IGrouping<int, (int Shard, long Offset, int Bytes)> shard in reads.GroupBy(r => r.Shard))
        {
            (int _, long Offset, int Bytes)[] list = [.. shard];
            for (int i = 1; i < list.Length; i++) Assert.True(list[i].Offset >= list[i - 1].Offset + list[i - 1].Bytes, $"shard {shard.Key} read {i} goes back");
        }
    }

    /// <summary>A quantized weight's companions are read with it: an FP8 weight with its per-row scale, beside a plain weight. Every byte of
    /// every tensor the conversion uses is read once, front to back, and the cache matches the old converter's tensor for tensor.</summary>
    [Fact]
    public void AnFp8WeightsScaleIsReadWithIt()
    {
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal)
        {
            ["a.weight"] = Fp8(64, 512),
            ["a.weight_scale"] = Values(new TensorShape(64, 1), 7),
            ["b.weight"] = Values(new TensorShape(32, 256), 8),
            ["c.weight"] = Fp8(32, 256),
            ["c.weight_scale"] = Values(new TensorShape(32, 1), 9),
        };
        string[] files = [Save("model.safetensors", tensors)];
        List<(int Shard, long Offset, int Bytes)> reads = [];
        string cache = NewCache(files, Path.Combine(_dir, "_gguf-cache", "fp8.gguf"), produceAhead: 2,
            set => set.ReadObserver = (shard, offset, bytes) => { lock (reads) reads.Add((shard.Index, offset, bytes)); });

        AssertAscending(reads);
        using ShardedSafeTensorSet set = ShardedSafeTensorSet.OpenFiles(files);
        long all = set.Inventory.Values.Sum(l => l.ByteLength);
        Assert.Equal(all, reads.Sum(r => (long)r.Bytes));
        Assert.Equal(set.Inventory.Count, reads.Count);
        AssertSameTensors(WriteOracle(files, Path.Combine(_dir, "oracle", "fp8.gguf")), cache);
    }

    /// <summary>The writer writes front to back (the position before each tensor only grows, and is the tensor's offset), holds at most
    /// <see cref="GgufWriter.ProduceAhead"/> tensors between their source read and their write (a read starts only once the tensor that
    /// many places earlier was produced), runs no more than that many productions at once, and reads one tensor at a time in order.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void TheWriterWritesFrontToBackAndBoundsTensorsInFlight(int produceAhead)
    {
        const int count = 12;
        string path = Path.Combine(_dir, "writer.gguf");
        List<int> readOrder = [];
        List<long> positions = [];
        int producing = 0, maxProducing = 0, reading = 0;
        bool[] produced = new bool[count];
        using (GgufWriter writer = new(path))
        {
            writer.ProduceAhead = produceAhead;
            writer.WriteObserver = positions.Add;
            for (int i = 0; i < count; i++)
            {
                int index = i;
                writer.AddTensor($"t{index}", new TensorShape(32 * (1 + index % 3)), DType.Q8_0, () =>
                {
                    int now = Interlocked.Increment(ref producing);
                    lock (produced) maxProducing = Math.Max(maxProducing, now);
                    Thread.Sleep(5);
                    Tensor t = Quantized(index);
                    lock (produced) produced[index] = true;
                    Interlocked.Decrement(ref producing);
                    return t;
                }, () =>
                {
                    Assert.Equal(1, Interlocked.Increment(ref reading));
                    lock (produced) if (index >= produceAhead) Assert.True(produced[index - produceAhead], $"read {index} ran before {index - produceAhead} was produced");
                    Thread.Sleep(2);
                    readOrder.Add(index);
                    Interlocked.Decrement(ref reading);
                });
            }
            writer.Flush();
        }
        Assert.Equal(Enumerable.Range(0, count), readOrder);
        Assert.InRange(maxProducing, 1, produceAhead);
        using GgufLoader loader = new();
        loader.Load(path);
        long dataStart = positions[0];
        Assert.Equal(Enumerable.Range(0, count).Select(i => dataStart + loader.Descriptors[$"t{i}"].RelativeOffset), positions);
        for (int i = 1; i < positions.Count; i++) Assert.True(positions[i] > positions[i - 1]);
    }

    private static Tensor Quantized(int seed)
    {
        using Tensor values = Values(new TensorShape(32 * (1 + seed % 3)), seed);
        using Tensor f32 = values.CastTo(DType.F32);
        return GgufQuantizer.Quantize(f32, DType.Q8_0);
    }
}
