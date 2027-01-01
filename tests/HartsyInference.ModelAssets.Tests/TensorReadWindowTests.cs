using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

public sealed class TensorReadWindowTests
{
    [Theory]
    [InlineData(0, 6)]
    [InlineData(1, 4)]
    [InlineData(2, 3)]
    public void InterleavedPackedRowsStayWithinTensorAndBudget(int slots, int reads)
    {
        string path = Path.GetTempFileName();
        try
        {
            using Tensor a = new(new TensorShape(64), DType.I8);
            using Tensor b = new(a.Shape, DType.I8);
            for (int i = 0; i < 64; i++)
            {
                a.AsSpan<byte>()[i] = (byte)i;
                b.AsSpan<byte>()[i] = (byte)(i + 100);
            }
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["a"] = a, ["b"] = b });
            using ShardedSafeTensorSet set = ShardedSafeTensorSet.OpenFiles([path], new ShardSetOptions
            {
                PreadOnlyShards = [Path.GetFileName(path)],
                ReadWindowBytes = slots * ShardedSafeTensorSet.ReadChunkBytes
            });
            int calls = 0;
            set.ReadObserver = (_, at, length) =>
            {
                calls++;
                Assert.Contains(set.Inventory.Values, loc => at >= loc.FileOffset && at + length <= loc.FileOffset + loc.ByteLength);
            };
            Check("a", 8, 8);
            Check("a", 16, 16);
            Check("b", 0, 100);
            Check("b", 56, 156);
            Check("a", 24, 24);
            Check("a", 0, 0);
            Assert.Equal(reads, calls);
            Assert.Equal(0, set.MappedShardCount);
            Assert.Throws<ArgumentOutOfRangeException>(() => set.ReadCopy("b", 60, new TensorShape(8)));

            void Check(string key, int offset, int expected)
            {
                using Tensor result = set.ReadCopy(key, offset, new TensorShape(8));
                Assert.Equal((byte)expected, result.AsSpan<byte>()[0]);
                result.AsSpan<byte>().Fill(255);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
