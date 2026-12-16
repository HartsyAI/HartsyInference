using HartsyInference.LLM.Qwen4;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The concurrent-read pattern of <see cref="SafeTensorFileConcurrentReadTests"/> repeated on fresh files many times over (open,
/// eight threads reading both tables, dispose), reporting the first failure with its thread, table, row and values. Slow: run it by hand.</summary>
[Trait("Category", "Slow")]
public sealed class SafeTensorFileConcurrentReadStressTests(ITestOutputHelper output)
{
    [Fact]
    public void ManyRounds_OfConcurrentReads_ReturnTheWrittenRows()
    {
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_STRESS_ROUNDS"), out int r) ? r : 300;
        string? first = null;
        for (int round = 0; round < rounds && first is null; round++)
        {
            string path = Path.Combine(Path.GetTempPath(), $"hartsy-safetensors-stress-{Guid.NewGuid():N}.safetensors");
            try
            {
                SafeTensorFileConcurrentReadTests.WriteFile(path);
                using SafeTensorFile file = SafeTensorFile.Open(path);
                // Every thread's first read starts together, right after the open: the reads that race the file's first use.
                using Barrier start = new(8);
                Parallel.For(0, 8, new ParallelOptions { MaxDegreeOfParallelism = 8 }, worker =>
                {
                    start.SignalAndWait();
                    Random random = new(round * 8 + worker);
                    for (int i = 0; i < (round == 0 ? 2000 : 4) && Volatile.Read(ref first) is null; i++)
                    {
                        string key = (worker + i & 1) == 0 ? "table_a" : "table_b";
                        int row = random.Next(SafeTensorFileConcurrentReadTests.Rows - 3), count = 1 + random.Next(3);
                        try
                        {
                            float[] got = file.ReadRowsF32(key, row, count, out int width);
                            for (int k = 0; k < count * width; k++)
                            {
                                float want = SafeTensorFileConcurrentReadTests.Value(key, row + k / width, k % width);
                                if (got[k] != want)
                                {
                                    Interlocked.CompareExchange(ref first, $"round {round}, thread {worker}, {key} rows {row}+{count}, "
                                        + $"value {k}: got {got[k]}, want {want}", null);
                                    return;
                                }
                            }
                        }
                        catch (Exception e)
                        {
                            Interlocked.CompareExchange(ref first, $"round {round}, thread {worker}, {key} rows {row}+{count}: {e}", null);
                            return;
                        }
                    }
                });
            }
            finally
            {
                if (File.Exists(path)) File.Delete(path);
            }
        }
        output.WriteLine(first ?? $"{rounds} rounds clean");
        Assert.Null(first);
    }
}
