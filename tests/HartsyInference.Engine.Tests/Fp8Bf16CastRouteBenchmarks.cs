using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests;

/// <summary>Times the fp8 to BF16 weight cast on both routes at the size of MiniMax-H3's largest DiT Linear (an FFN projection, FFN hidden 14336
/// by hidden 5376, about 77 M elements): the in-place route against the old F16 and F32 ladder, alternating, after a warm-up of each. Prints
/// both; it asserts only that each route ran. The ladder also stages 6 bytes per element (about 441 MB at this size), the in-place route none.</summary>
[Trait("Category", "GpuBenchmark")]
public sealed class Fp8Bf16CastRouteBenchmarks(ITestOutputHelper output)
{
    private const int Rows = 14336, Columns = 5376, RepsPerArm = 5, Rounds = 4;

    [CudaDeviceFact]
    public void InPlaceAgainstLadderAtTheH3FfnSize()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        long count = (long)Rows * Columns;
        long inPlaceBefore = cuda.Fp8Bf16InPlaceCastCount, ladderBefore = cuda.Fp8Bf16LadderCastCount;
        cuda.TimeFp8ToBf16CastForTest(count, forceLadder: false, reps: 1);
        cuda.TimeFp8ToBf16CastForTest(count, forceLadder: true, reps: 1);
        List<double> fast = [], ladder = [];
        for (int round = 0; round < Rounds; round++)
        {
            // Alternate which arm goes first, so neither always runs on a warmer device.
            if (round % 2 == 0)
            {
                fast.Add(cuda.TimeFp8ToBf16CastForTest(count, forceLadder: false, RepsPerArm));
                ladder.Add(cuda.TimeFp8ToBf16CastForTest(count, forceLadder: true, RepsPerArm));
            }
            else
            {
                ladder.Add(cuda.TimeFp8ToBf16CastForTest(count, forceLadder: true, RepsPerArm));
                fast.Add(cuda.TimeFp8ToBf16CastForTest(count, forceLadder: false, RepsPerArm));
            }
        }
        double fastMedian = Median(fast), ladderMedian = Median(ladder);
        output.WriteLine($"SM {cuda.Context.Sm}, {count} elements per cast, {Rounds} rounds of {RepsPerArm}: in-place route {fastMedian:F3} ms, "
            + $"ladder {ladderMedian:F3} ms per cast (median); ladder staging {count * 6 / (1024.0 * 1024.0):F0} MB, in-place 0 MB");
        output.WriteLine($"in-place rounds: {string.Join(", ", fast.Select(v => v.ToString("F3")))}; "
            + $"ladder rounds: {string.Join(", ", ladder.Select(v => v.ToString("F3")))}");
        Assert.True(cuda.Fp8Bf16LadderCastCount > ladderBefore, "the ladder arm did not run");
        bool inPlaceExpected = cuda.Context.Sm >= CudaArch.Ampere && !CudaArch.HasFp8TensorCores(cuda.Context.Sm);
        if (inPlaceExpected)
            Assert.True(cuda.Fp8Bf16InPlaceCastCount > inPlaceBefore, "the in-place arm did not take the in-place route");
        else
            output.WriteLine("this card keeps the ladder on both arms (native fp8 or below SM 8.0), so the two timings are the same route");
    }

    private static double Median(List<double> values)
    {
        double[] sorted = [.. values.Order()];
        return sorted.Length % 2 == 1 ? sorted[sorted.Length / 2] : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
    }
}
