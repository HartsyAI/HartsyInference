using System.Diagnostics;
using HartsyInference.LLM.Ssm;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>Loading the real SenseNova-Loop-9B Q4_K_M (<c>SENSENOVA_LOOP_GGUF</c>) keeps its quantized embedding table quantized: the process commits well under the
/// 4.07 GB an F32 copy of the 248 320 x 4096 table would take. No GPU; the file is memory-mapped, so only what the load itself allocates counts.</summary>
[Trait("Category", "Integration")]
public sealed class SenseNovaLoopRealLoadMemoryTests(ITestOutputHelper output)
{
    [RealWeightsFact("SENSENOVA_LOOP_GGUF")]
    public void Load_DoesNotCommitAnF32CopyOfTheEmbeddingTable()
    {
        GC.Collect();
        using Process self = Process.GetCurrentProcess();
        self.Refresh();
        long before = self.PrivateMemorySize64;
        using Qwen35Model model = Qwen35Model.Load(Environment.GetEnvironmentVariable("SENSENOVA_LOOP_GGUF")!);
        self.Refresh();
        double grownGiB = (self.PrivateMemorySize64 - before) / (1024.0 * 1024 * 1024);
        output.WriteLine($"private bytes grew by {grownGiB:F2} GiB during Qwen35Model.Load (an F32 embedding copy alone is 3.79 GiB)");
        Assert.True(grownGiB < 2.5, $"private bytes grew by {grownGiB:F2} GiB");
    }
}
