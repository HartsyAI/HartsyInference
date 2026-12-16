using System.Buffers.Binary;
using System.Text;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A safetensors row table read from several threads at once (the two stage threads of a pipelined prefill each reading an
/// n-gram table): every row comes back as written, whatever the interleaving, and the first reads after an open may start together (a
/// FileStream's handle getter flushed its read buffer with a seek on every access, which failed when two threads hit it at once).</summary>
public sealed class SafeTensorFileConcurrentReadTests : IDisposable
{
    internal const int Rows = 512, Width = 64;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"hartsy-safetensors-{Guid.NewGuid():N}.safetensors");

    [Fact]
    public void ConcurrentReadsOfTwoTables_ReturnTheWrittenRows()
    {
        WriteFile(_path);
        using SafeTensorFile file = SafeTensorFile.Open(_path);
        Assert.True(((IRowTable)file).ConcurrentReads);
        string[] keys = ["table_a", "table_b"];
        int failures = 0;
        Parallel.For(0, 8, new ParallelOptions { MaxDegreeOfParallelism = 8 }, worker =>
        {
            Random random = new(worker);
            for (int i = 0; i < 4000; i++)
            {
                string key = keys[(worker + i) & 1];
                int row = random.Next(Rows - 3), count = 1 + random.Next(3);
                float[] got = file.ReadRowsF32(key, row, count, out int width);
                for (int r = 0; r < count; r++)
                    for (int c = 0; c < width; c++)
                        if (got[r * width + c] != Value(key, row + r, c)) Interlocked.Increment(ref failures);
            }
        });
        Assert.Equal(0, failures);
    }

    /// <summary>Eight threads make their first reads of a freshly opened file at the same moment, on 50 fresh opens. The shared-stream
    /// version failed this within a few opens.</summary>
    [Fact]
    public void TheFirstReadsAfterAnOpen_MayStartTogether()
    {
        WriteFile(_path);
        for (int round = 0; round < 50; round++)
        {
            using SafeTensorFile file = SafeTensorFile.Open(_path);
            using Barrier start = new(8);
            int failures = 0;
            Parallel.For(0, 8, new ParallelOptions { MaxDegreeOfParallelism = 8 }, worker =>
            {
                start.SignalAndWait();
                string key = (worker & 1) == 0 ? "table_a" : "table_b";
                int row = worker * 31;
                float[] got = file.ReadRowsF32(key, row, 2, out int width);
                for (int k = 0; k < got.Length; k++)
                    if (got[k] != Value(key, row + k / width, k % width)) Interlocked.Increment(ref failures);
            });
            Assert.Equal(0, failures);
        }
    }

    public void Dispose()
    {
        if (File.Exists(_path)) File.Delete(_path);
    }

    /// <summary>Distinct per table, row and column, so a row read from the other table or another offset cannot pass.</summary>
    internal static float Value(string key, int row, int column) => (key == "table_a" ? 1f : -1f) * (row * Width + column + 1);

    /// <summary>Two F32 <c>[Rows, Width]</c> tables, one after the other.</summary>
    internal static void WriteFile(string path)
    {
        long bytes = (long)Rows * Width * sizeof(float);
        string header = $"{{\"table_a\":{{\"dtype\":\"F32\",\"shape\":[{Rows},{Width}],\"data_offsets\":[0,{bytes}]}},"
            + $"\"table_b\":{{\"dtype\":\"F32\",\"shape\":[{Rows},{Width}],\"data_offsets\":[{bytes},{2 * bytes}]}}}}";
        byte[] head = Encoding.UTF8.GetBytes(header);
        using FileStream fs = File.Create(path);
        Span<byte> length = stackalloc byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(length, head.Length);
        fs.Write(length);
        fs.Write(head);
        byte[] value = new byte[4];
        foreach (string key in new[] { "table_a", "table_b" })
        {
            for (int r = 0; r < Rows; r++)
            {
                for (int c = 0; c < Width; c++)
                {
                    BinaryPrimitives.WriteSingleLittleEndian(value, Value(key, r, c));
                    fs.Write(value);
                }
            }
        }
    }
}
