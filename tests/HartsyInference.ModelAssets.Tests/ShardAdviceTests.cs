using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>Which mappings are advised <c>MADV_RANDOM</c> (opt-in, off by default), and how a widened weight borrowed from a mapping is read:
/// once, into owned memory, in ascending reads of <see cref="ShardedSafeTensorSet.ReadChunkBytes"/>, widening to the same bytes as before.
/// Synthetic checkpoints; the advice is the one requested, which only Linux applies.</summary>
public sealed class ShardAdviceTests : IDisposable
{
    // Two full read chunks and a short tail.
    private const int Rows = 2056, Cols = 16384;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "hartsy-advice-" + Guid.NewGuid().ToString("N"));

    public ShardAdviceTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private string SaveSmall(string fileName)
    {
        string path = Path.Combine(_dir, fileName);
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal) { ["a.weight"] = new Tensor(new TensorShape(4, 8), DType.BF16) };
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor t in tensors.Values) t.Dispose();
        return path;
    }

    private static bool AdvisedRandom(ShardedSafeTensorSet set)
    {
        using Tensor view = set.GetTensor("a.weight");
        Assert.True(set.Shards[0].IsMapped);
        return set.Shards[0].AdvisedRandom;
    }

    [Fact]
    public void AMappingIsAdvisedRandomOnlyWhenAsked()
    {
        string path = SaveSmall("model.safetensors");

        Assert.False(new ShardSetOptions().AdviseRandom);
        using (ShardedSafeTensorSet plain = ShardedSafeTensorSet.OpenFiles([path]))
            Assert.False(AdvisedRandom(plain));
        using (ShardedSafeTensorSet sparse = ShardedSafeTensorSet.OpenFiles([path], new ShardSetOptions { AdviseRandom = true }))
            Assert.True(AdvisedRandom(sparse));
    }

    [Fact]
    public void HfQuantCheckpointPassesItsShardOptionsThrough()
    {
        SaveSmall("model.safetensors");

        using (HfQuantCheckpoint plain = HfQuantCheckpoint.Open(_dir))
            Assert.False(AdvisedRandom(plain.Set));
        using (HfQuantCheckpoint sparse = HfQuantCheckpoint.Open(_dir, new ShardSetOptions { AdviseRandom = true }))
            Assert.True(AdvisedRandom(sparse.Set));
    }

    [Fact]
    public unsafe void AnOwnedCopyOfAMappedViewReadsItOnceInAscendingChunks()
    {
        (ShardedSafeTensorSet set, Dictionary<string, Tensor> _) = OpenInt8();
        using (set)
        {
            TensorLocation location = set.Inventory["blocks.0.ffn.w1.weight_int8"];
            using Tensor view = set.GetTensor("blocks.0.ffn.w1.weight_int8");
            List<(long Offset, int Bytes)> reads = [];
            ShardedSafeTensorSet.OwnedCopyObserver = (offset, bytes) => reads.Add((offset, bytes));
            Tensor? copy;
            try
            {
                copy = ShardedSafeTensorSet.ReadOwnedCopy(view);
            }
            finally
            {
                ShardedSafeTensorSet.OwnedCopyObserver = null;
            }
            using (copy)
            {
                Assert.NotNull(copy);
                Assert.True(copy.OwnsMemory);
                Assert.Equal(view.Shape, copy.Shape);
                Assert.True(new ReadOnlySpan<byte>(view.DataPointer, (int)location.ByteLength)
                    .SequenceEqual(new ReadOnlySpan<byte>(copy.DataPointer, (int)location.ByteLength)));
            }
            AssertCoversOnceAscending(reads, location.FileOffset, location.ByteLength);
            Assert.Equal(3, reads.Count);

            using Tensor owned = new(new TensorShape(2, 2), DType.F32);
            Assert.Null(ShardedSafeTensorSet.ReadOwnedCopy(owned));
        }
    }

    [Fact]
    public unsafe void LongCatInt8WideningFromTheMappingReadsEachWeightOnceAndWidensToTheSameBytes()
    {
        (ShardedSafeTensorSet set, Dictionary<string, Tensor> mapped) = OpenInt8();
        using (set)
        {
            // The oracle: the same weights as owned tensors, which the policy widens straight from memory as it did before.
            Dictionary<string, Tensor> owned = new(StringComparer.Ordinal);
            foreach ((string name, Tensor view) in mapped) owned[name] = set.ReadCopy(name, 0, view.Shape);
            try
            {
                Dictionary<string, Tensor> fromMapping = LongCatInt8Converter.Convert(mapped);
                Dictionary<string, Tensor> fromMemory = LongCatInt8Converter.Convert(owned);
                List<(long Offset, int Bytes)> reads = [];
                ShardedSafeTensorSet.OwnedCopyObserver = (offset, bytes) => reads.Add((offset, bytes));
                QuantizedWeightPolicy.PreparedWeights newWay, oldWay;
                try
                {
                    newWay = QuantizedWeightPolicy.PrepareFor(fromMapping, _ => false, "test", DType.BF16);
                }
                finally
                {
                    ShardedSafeTensorSet.OwnedCopyObserver = null;
                }
                oldWay = QuantizedWeightPolicy.PrepareFor(fromMemory, _ => false, "test", DType.BF16);
                using (newWay)
                using (oldWay)
                {
                    Assert.Equal(2, newWay.WidenedCount);
                    foreach (string key in new[] { "blocks.0.ffn.w1.weight", "t_embedder.mlp.0.weight" })
                    {
                        Tensor a = fromMapping[key], b = fromMemory[key];
                        Assert.Equal(b.DType, a.DType);
                        Assert.Equal(b.Shape, a.Shape);
                        long bytes = a.DType.ComputeByteCount(a.ElementCount);
                        Assert.True(new ReadOnlySpan<byte>(a.DataPointer, checked((int)bytes)).SequenceEqual(new ReadOnlySpan<byte>(b.DataPointer, (int)bytes)),
                            $"'{key}' widened to different bytes");
                    }
                    // Only the I8 weights are read, each once front to back; scales and dense tensors are left to the mapping.
                    TensorLocation big = set.Inventory["blocks.0.ffn.w1.weight_int8"], small = set.Inventory["t_embedder.mlp.0.weight_int8"];
                    Assert.Equal(big.ByteLength + small.ByteLength, reads.Sum(r => (long)r.Bytes));
                    AssertCoversOnceAscending([.. reads.Where(r => r.Offset >= big.FileOffset && r.Offset < big.FileOffset + big.ByteLength)],
                        big.FileOffset, big.ByteLength);
                }
            }
            finally
            {
                foreach (Tensor t in owned.Values) t.Dispose();
            }
        }
    }

    [Fact]
    public unsafe void SingleFileWideningThroughSafeTensorsLoaderReadsEachWeightOnceAndWidensToTheSameBytes()
    {
        const int nvRows = 256, nvCols = 512;
        int scaleRows = (nvRows + 127) / 128 * 128, scaleCols = (nvCols / 16 + 3) / 4 * 4;
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal)
        {
            ["a.weight"] = Int8(Rows, Cols, 4),
            ["a.weight_scale"] = Scales(Rows, 4),
            ["b.weight"] = Bytes(DType.U8, new TensorShape(nvRows, nvCols / 2), static i => (byte)(i * 37 + i / 7)),
            ["b.weight_scale"] = Bytes(DType.F8E4M3, new TensorShape(scaleRows, scaleCols), static i => (byte)(0x30 + i % 16)),
            ["b.weight_scale_2"] = Scales(1, 5),
        };
        string path = Path.Combine(_dir, "single.safetensors");
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor t in tensors.Values) t.Dispose();

        using SafeTensorsLoader loader = new();
        loader.Load(path);
        Dictionary<string, Tensor> mapped = loader.GetAllTensors();
        Dictionary<string, Tensor> owned = new(StringComparer.Ordinal);
        foreach ((string name, Tensor view) in mapped)
        {
            Tensor copy = new(view.Shape, view.DType);
            long bytes = view.DType.ComputeByteCount(view.ElementCount);
            new ReadOnlySpan<byte>(view.DataPointer, (int)bytes).CopyTo(new Span<byte>(copy.DataPointer, (int)bytes));
            owned[name] = copy;
        }
        try
        {
            Dictionary<string, Tensor> fromMapping = Packed(mapped), fromMemory = Packed(owned);
            List<(long Offset, int Bytes)> reads = [];
            ShardedSafeTensorSet.OwnedCopyObserver = (offset, bytes) => reads.Add((offset, bytes));
            QuantizedWeightPolicy.PreparedWeights newWay;
            try
            {
                newWay = QuantizedWeightPolicy.PrepareFor(fromMapping, _ => false, "test", DType.BF16);
            }
            finally
            {
                ShardedSafeTensorSet.OwnedCopyObserver = null;
            }
            using (newWay)
            using (QuantizedWeightPolicy.PreparedWeights oldWay = QuantizedWeightPolicy.PrepareFor(fromMemory, _ => false, "test", DType.BF16))
            {
                Assert.Equal(2, newWay.WidenedCount);
                foreach (string key in new[] { "a", "b" })
                {
                    Tensor x = fromMapping[key], y = fromMemory[key];
                    Assert.Equal(y.DType, x.DType);
                    Assert.Equal(y.Shape, x.Shape);
                    long bytes = x.DType.ComputeByteCount(x.ElementCount);
                    Assert.True(new ReadOnlySpan<byte>(x.DataPointer, checked((int)bytes)).SequenceEqual(new ReadOnlySpan<byte>(y.DataPointer, (int)bytes)),
                        $"'{key}' widened to different bytes");
                }
            }
            SafeTensorDescriptor a = loader.Descriptors["a.weight"], b = loader.Descriptors["b.weight"];
            Assert.Equal(a.ByteLength + b.ByteLength, reads.Sum(r => (long)r.Bytes));
            AssertCoversOnceAscending([.. reads.Where(r => r.Offset >= a.DataOffset && r.Offset < a.DataOffset + a.ByteLength)], a.DataOffset, a.ByteLength);
            AssertCoversOnceAscending([.. reads.Where(r => r.Offset >= b.DataOffset && r.Offset < b.DataOffset + b.ByteLength)], b.DataOffset, b.ByteLength);
        }
        finally
        {
            foreach (Tensor t in owned.Values) t.Dispose();
        }

        // The weights as a ComfyUI-format load leaves them: an int8_tensorwise weight with its row scale, and an nvfp4 weight relabelled from
        // its U8 storage with its block and global scales.
        static Dictionary<string, Tensor> Packed(Dictionary<string, Tensor> stored)
        {
            Tensor a = stored["a.weight"];
            a.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = stored["a.weight_scale"], ConvRotGroupSize = 0 };
            Tensor u8 = stored["b.weight"];
            Tensor b = u8.ReinterpretAs(DType.F4E2M1, new TensorShape(u8.Shape[0], u8.Shape[1] * 2));
            b.QuantInfo = new QuantWeightInfo { Format = "nvfp4", BlockScale = stored["b.weight_scale"], GlobalScale = stored["b.weight_scale_2"] };
            return new Dictionary<string, Tensor>(StringComparer.Ordinal) { ["a"] = a, ["b"] = b };
        }
    }

    private static Tensor Bytes(DType dtype, TensorShape shape, Func<int, byte> value)
    {
        Tensor t = new(shape, dtype);
        Span<byte> span = t.AsSpan<byte>();
        for (int i = 0; i < span.Length; i++) span[i] = value(i);
        return t;
    }

    private static void AssertCoversOnceAscending(List<(long Offset, int Bytes)> reads, long start, long length)
    {
        long at = start;
        for (int i = 0; i < reads.Count; i++)
        {
            Assert.Equal(at, reads[i].Offset);
            if (i < reads.Count - 1) Assert.Equal(ShardedSafeTensorSet.ReadChunkBytes, reads[i].Bytes);
            at += reads[i].Bytes;
        }
        Assert.Equal(start + length, at);
    }

    /// <summary>A LongCat-style INT8 shard: a weight spanning several read chunks, a float32-input layer, their row scales and a dense bias,
    /// every tensor a view of the mapping.</summary>
    private (ShardedSafeTensorSet Set, Dictionary<string, Tensor> Views) OpenInt8()
    {
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal)
        {
            ["blocks.0.ffn.w1.weight_int8"] = Int8(Rows, Cols, 1),
            ["blocks.0.ffn.w1.weight_scale"] = Scales(Rows, 1),
            ["t_embedder.mlp.0.weight_int8"] = Int8(64, 256, 2),
            ["t_embedder.mlp.0.weight_scale"] = Scales(64, 2),
            ["blocks.0.attn.qkv.bias"] = Scales(48, 3),
        };
        string path = Path.Combine(_dir, "quantized_model-00001-of-00001.safetensors");
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor t in tensors.Values) t.Dispose();
        ShardedSafeTensorSet set = ShardedSafeTensorSet.OpenFiles([path]);
        Dictionary<string, Tensor> views = new(StringComparer.Ordinal);
        foreach (string name in set.Inventory.Keys) views[name] = set.GetTensor(name);
        return (set, views);
    }

    private static Tensor Int8(int rows, int cols, int seed)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.I8);
        Span<sbyte> span = t.AsSpan<sbyte>();
        for (int i = 0; i < span.Length; i++) span[i] = (sbyte)((uint)(i * 2654435761u + (uint)seed * 40503u) % 255u - 127);
        return t;
    }

    private static Tensor Scales(int count, int seed)
    {
        Tensor t = new(new TensorShape(count), DType.F32);
        Span<float> span = t.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] = (1 + (i * 7 + seed) % 13) / 4096f;
        return t;
    }
}
