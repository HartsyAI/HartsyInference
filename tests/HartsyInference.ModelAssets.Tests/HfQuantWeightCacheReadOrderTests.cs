using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>How the quant cache converter reads its source: each shard once in ascending file order, in large chunks, with a bounded
/// number of tensors in flight, and the cache it writes unchanged by that order. Synthetic two-shard BF16 checkpoint, no weights.</summary>
public sealed class HfQuantWeightCacheReadOrderTests : IDisposable
{
    private const string Shard0 = "model-00001-of-00002.safetensors";
    private const string Shard1 = "model-00002-of-00002.safetensors";
    private static readonly DateTime FixedWriteTime = new(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc);

    // Big enough that a tensor spans several read chunks (16 MiB) and leaves a short tail.
    private static readonly TensorShape Big = new(2048, 4352);
    private static readonly TensorShape Small = new(64, 256);

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "hartsy-readorder-" + Guid.NewGuid().ToString("N"));

    public HfQuantWeightCacheReadOrderTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>Each shard's insertion (file) order differs from the ordinal name order the cache lays tensors out in: layers.10 sorts
    /// before layers.2, as in a real 64-layer checkpoint.</summary>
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
            string path = Path.Combine(_dir, shard.Key);
            SafeTensorsWriter.Save(path, tensors);
            foreach (Tensor t in tensors.Values) t.Dispose();
            // The cache records each shard's write time; pin it so the cache bytes are reproducible.
            File.SetLastWriteTimeUtc(path, FixedWriteTime);
            files.Add(path);
        }
        return files;
    }

    private static Tensor Values(TensorShape shape, int seed)
    {
        using Tensor f32 = new(shape, DType.F32);
        Span<float> span = f32.AsSpan<float>();
        // Integer arithmetic only, so the values (and the recorded cache hash) are the same on every platform's libm.
        for (int i = 0; i < span.Length; i++) span[i] = (int)((uint)(i * 2654435761u + (uint)seed * 40503u) % 2001u - 1000) / 256f;
        return f32.CastTo(DType.BF16);
    }

    /// <summary>Q8_0 for every matrix but the head, which casts to F32; the norm stays as stored and is borrowed.</summary>
    private static DType Target(HfQuantWeight w) =>
        w.Shape.Rank != 2 ? w.StoredDType : w.Name.EndsWith("lm_head.weight", StringComparison.Ordinal) ? DType.F32 : DType.Q8_0;

    private string LoadCache(IReadOnlyList<string> files, int produceAhead)
    {
        string cache = Path.Combine(_dir, "_gguf-cache", $"test-{produceAhead}.gguf");
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles(files);
        (IReadOnlyDictionary<string, Tensor> _, IDisposable owner) = HfQuantWeightCache.Load(checkpoint, Target, cache, "test", "[test]",
            identity: new Dictionary<string, object> { ["hartsy.test.version"] = 1 }, produceAhead: produceAhead);
        owner.Dispose();
        return cache;
    }

    /// <summary>The cache file is byte-for-byte what the converter wrote before reads were reordered (hash recorded from the
    /// name-ordered converter), for serial and parallel production.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void TheCacheBytesDoNotDependOnTheReadOrder(int produceAhead)
    {
        string cache = LoadCache(WriteCheckpoint(), produceAhead);
        string hash = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(cache)));
        Assert.Equal(ExpectedCacheSha256, hash);
    }

    /// <summary>SHA-256 of the cache the converter wrote at 72e843b89, when it produced and read weights in ordinal name order.</summary>
    private const string ExpectedCacheSha256 = "C6F92B5A1B11CBBCDA442C3848C628DA4647B65B3590CD8ACC115528BDDCEFC0";

    /// <summary>Every read the converter issues goes through <see cref="ShardedSafeTensorSet.ReadAhead"/>: per shard the offsets only
    /// ascend, a shard is finished before the next is started, and every read but a tensor's last is a full
    /// <see cref="ShardedSafeTensorSet.ReadAheadChunkBytes"/> (at least <see cref="MinimumReadBytes"/>).</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void TheSourceIsReadOnceInAscendingOrderInLargeChunks(int produceAhead)
    {
        IReadOnlyList<string> files = WriteCheckpoint();
        string cache = Path.Combine(_dir, "_gguf-cache", "observed.gguf");
        List<(int Shard, long Offset, int Bytes)> reads = [];
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles(files);
        checkpoint.Set.ReadObserver = (shard, offset, bytes) => { lock (reads) reads.Add((shard.Index, offset, bytes)); };
        (IReadOnlyDictionary<string, Tensor> _, IDisposable owner) = HfQuantWeightCache.Load(checkpoint, Target, cache, "test", "[test]",
            produceAhead: produceAhead);
        owner.Dispose();

        Assert.True(ShardedSafeTensorSet.ReadAheadChunkBytes >= MinimumReadBytes);
        // Shards in index order, each one front to back with no overlap.
        Assert.Equal(reads.Select(r => r.Shard).Order(), reads.Select(r => r.Shard));
        foreach (IGrouping<int, (int Shard, long Offset, int Bytes)> shard in reads.GroupBy(r => r.Shard))
        {
            (int _, long Offset, int Bytes)[] list = [.. shard];
            for (int i = 1; i < list.Length; i++) Assert.True(list[i].Offset >= list[i - 1].Offset + list[i - 1].Bytes, $"shard {shard.Key} read {i} goes back");
        }
        // Every converted byte is read exactly once (the norm is borrowed as stored, not read).
        long converted = Layout.Where(l => !l.Name.EndsWith("norm.weight", StringComparison.Ordinal))
            .Sum(l => (l.IsBig ? Big : Small).ElementCount * 2);
        Assert.Equal(converted, reads.Sum(r => (long)r.Bytes));
        // A read shorter than a chunk only ends a tensor, so the big tensors read in full chunks plus one tail each.
        long bigBytes = Big.ElementCount * 2;
        int bigTensors = Layout.Count(l => l.IsBig);
        Assert.Equal(bigTensors * (bigBytes / ShardedSafeTensorSet.ReadAheadChunkBytes),
            reads.Count(r => r.Bytes == ShardedSafeTensorSet.ReadAheadChunkBytes));
        Assert.Equal(Layout.Length - 1, reads.Count(r => r.Bytes < ShardedSafeTensorSet.ReadAheadChunkBytes));
    }

    /// <summary>The writer holds at most <see cref="GgufWriter.ProduceAhead"/> tensors between their source read and their write: it reads
    /// one ahead only once the tensor that many places earlier has been produced, runs no more than that many productions at once, reads
    /// one tensor at a time in production order, and lays the file out as registered whatever the production order.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void TheWriterBoundsTensorsInFlightAndKeepsTheLayout(int produceAhead)
    {
        const int count = 12;
        string reordered = Path.Combine(_dir, "reordered.gguf"), registered = Path.Combine(_dir, "registered.gguf");
        List<int> readOrder = [];
        int producing = 0, maxProducing = 0;
        bool[] produced = new bool[count];
        int reading = 0;
        using (GgufWriter writer = new(reordered))
        {
            writer.ProduceAhead = produceAhead;
            for (int i = 0; i < count; i++)
            {
                int index = i, rank = count - 1 - i; // produced back to front
                writer.AddTensor($"t{index}", new TensorShape(32 * (1 + index % 3)), DType.Q8_0, () =>
                {
                    int now = Interlocked.Increment(ref producing);
                    lock (produced) maxProducing = Math.Max(maxProducing, now);
                    Thread.Sleep(5);
                    Tensor t = Quantized(index);
                    lock (produced) produced[rank] = true;
                    Interlocked.Decrement(ref producing);
                    return t;
                }, () =>
                {
                    Assert.Equal(1, Interlocked.Increment(ref reading));
                    lock (produced) if (rank >= produceAhead) Assert.True(produced[rank - produceAhead], $"read {rank} ran before {rank - produceAhead} was produced");
                    Thread.Sleep(2);
                    readOrder.Add(rank);
                    Interlocked.Decrement(ref reading);
                }, rank);
            }
            writer.Flush();
        }
        using (GgufWriter writer = new(registered))
        {
            for (int i = 0; i < count; i++)
            {
                int index = i;
                writer.AddTensor($"t{index}", new TensorShape(32 * (1 + index % 3)), DType.Q8_0, () => Quantized(index));
            }
            writer.Flush();
        }
        Assert.Equal(Enumerable.Range(0, count), readOrder);
        Assert.InRange(maxProducing, 1, produceAhead);
        Assert.Equal(File.ReadAllBytes(registered), File.ReadAllBytes(reordered));
    }

    private static Tensor Quantized(int seed)
    {
        using Tensor values = Values(new TensorShape(32 * (1 + seed % 3)), seed);
        using Tensor f32 = values.CastTo(DType.F32);
        return GgufQuantizer.Quantize(f32, DType.Q8_0);
    }

    /// <summary>The smallest read a spinning disk streams at near full speed.</summary>
    private const int MinimumReadBytes = 4 << 20;
}
