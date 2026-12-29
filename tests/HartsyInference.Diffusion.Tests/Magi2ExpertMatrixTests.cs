using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Magi2;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Storage contracts for head-major MAGI-2 expert banks without allocating a full layer.</summary>
public sealed class Magi2ExpertMatrixTests
{
    [Theory]
    [InlineData(0, 0, 0)]
    [InlineData(0, 255, 255)]
    [InlineData(1, 0, 256)]
    [InlineData(15, 255, 4095)]
    public void OffsetsCoverEntireBank(int head, int expert, long slot)
    {
        Assert.Equal(slot * 4194304, Magi2ExpertMatrix.ByteOffset(head, expert, 4096L * 512 * 2));
        Assert.Equal(slot * 524288, Magi2ExpertMatrix.ByteOffset(head, expert, 512L * 2048 / 2));
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(16, 0)]
    [InlineData(0, -1)]
    [InlineData(0, 256)]
    public void InvalidExpertCannotAliasAnotherHead(int head, int expert)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Magi2ExpertMatrix.ByteOffset(head, expert, 1));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ReadsOnlyRequestedMatrixAndOwnsCopy(bool packed)
    {
        string path = Path.Combine(Path.GetTempPath(), $"magi2-{Guid.NewGuid():N}.safetensors");
        DType dtype = packed ? DType.I8 : DType.BF16;
        string key = packed ? "block.layers.2.mlp.moe_mlp.W_down.weight" : "block.layers.2.mlp.moe_mlp.W_down";
        try
        {
            using Tensor bank = new(new TensorShape(4096, 2, 3), dtype);
            int stride = (int)dtype.ComputeByteCount(6);
            Span<byte> data = bank.AsSpan<byte>();
            data.Slice(255 * stride, stride).Fill(17);
            data.Slice(256 * stride, stride).Fill(42);
            data.Slice(4095 * stride, stride).Fill(99);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { [key] = bank });
            ShardSetOptions options = new() { PreadOnlyShards = [Path.GetFileName(path)] };
            using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path], options);
            Magi2ExpertMatrix matrix = new(source, key, 2, 3, dtype);
            using Tensor first = matrix.Read(0, 255);
            using Tensor second = matrix.Read(1, 0);
            using Tensor last = packed ? matrix.Read(15, 255) : matrix.ReadBf16(15, 255);
            Assert.Equal(0, source.MappedShardCount);
            Assert.Throws<InvalidDataException>(() => Magi2ExpertMatrix.Down(source, 2, packed));
            Assert.Throws<InvalidDataException>(() => Magi2ExpertMatrix.GateUp(source, 2, packed));
            Assert.Throws<InvalidDataException>(() => new Magi2ExpertMatrix(source, key, 2, 3, DType.F32));
            Assert.Throws<ArgumentOutOfRangeException>(() => Magi2ExpertMatrix.Down(source, 38, packed));
            source.Dispose();
            Assert.Throws<ObjectDisposedException>(() => matrix.Read(0, 0));
            Assert.Equal(new TensorShape(2, 3), first.Shape);
            Assert.Equal(dtype, first.DType);
            Assert.Equal(stride, first.AsSpan<byte>().Length);
            Assert.False(first.AsSpan<byte>().ContainsAnyExcept((byte)17));
            Assert.False(second.AsSpan<byte>().ContainsAnyExcept((byte)42));
            Assert.False(last.AsSpan<byte>().ContainsAnyExcept((byte)99));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(256, 4096, true)]
    [InlineData(128, 4096, false)]
    [InlineData(256, 256, false)]
    public void PackedExpertUsesItsOwnScalesAndRotation(int rotation, int count, bool valid)
    {
        const string key = "block.layers.37.mlp.moe_mlp.W_gate_up";
        string path = Path.Combine(Path.GetTempPath(), $"magi2-{Guid.NewGuid():N}.safetensors");
        byte[] json = System.Text.Encoding.UTF8.GetBytes(
            $$"""{"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":{{rotation}},"num_experts":{{count}}}""");
        try
        {
            using Tensor codes = new(new TensorShape(4096, 2, 128), DType.I8);
            using Tensor relative = new(new TensorShape(4096, 2, 16), DType.F8E4M3);
            using Tensor channel = new(new TensorShape(4096, 2), DType.F32);
            using Tensor book = new(new TensorShape(16), DType.F32);
            using Tensor descriptor = new(new TensorShape(json.Length), DType.U8);
            json.CopyTo(descriptor.AsSpan<byte>());
            book.AsSpan<float>()[1] = 8;
            codes.AsSpan<byte>()[^256] = 0x01;
            codes.AsSpan<byte>()[^1] = 0x10;
            relative.AsSpan<byte>()[^32] = 0x38;
            relative.AsSpan<byte>()[^1] = 0x40;
            channel.AsSpan<float>()[^2] = 2.012f;
            channel.AsSpan<float>()[^1] = 3;
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                [key + ".weight"] = codes,
                [key + ".weight_s_rel"] = relative,
                [key + ".weight_s_channel"] = channel,
                [key + ".weight_codebook"] = book,
                [key + ".comfy_quant"] = descriptor,
            });
            using ShardedSafeTensorSet source = ShardedSafeTensorSet.OpenFiles([path],
                new ShardSetOptions { PreadOnlyShards = [Path.GetFileName(path)] });
            if (!valid)
            {
                Assert.Throws<InvalidDataException>(() => new Magi2ExpertMatrix(source, key, 2, 128, DType.I8, packed: true));
                return;
            }

            Magi2ExpertMatrix matrix = new(source, key, 2, 128, DType.I8, packed: true);
            using Tensor result = matrix.ReadBf16(15, 255);
            Assert.Equal(DType.BF16, result.DType);
            Assert.Equal(new TensorShape(2, 256), result.Shape);
            using Tensor floats = result.CastTo(DType.F32);
            ReadOnlySpan<float> values = floats.AsReadOnlySpan<float>();
            Assert.Equal(1.0078125f, values[0]);
            Assert.Equal(-1.0078125f, values[3]);
            Assert.Equal(3f, values[256]);
            Assert.Equal(-3f, values[257]);
            Assert.Equal(0, source.MappedShardCount);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
