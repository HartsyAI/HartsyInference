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
        DType dtype = packed ? DType.U8 : DType.BF16;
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
            using Tensor last = matrix.Read(15, 255);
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
}
