using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Runs blocks that add into a shared output in two rounds, every second block first, so that blocks which reach into their direct
/// neighbours never write to the same place at once and the sums do not depend on timing.</summary>
internal static class BlockPasses
{
    public static void Run(int blocks, long totalWork, Action<int> body)
    {
        for (int pass = 0; pass < 2; pass++)
        {
            int first = pass;
            CpuParallel.For((blocks + 1 - first) / 2, totalWork / 2, i => body(2 * i + first));
        }
    }
}
