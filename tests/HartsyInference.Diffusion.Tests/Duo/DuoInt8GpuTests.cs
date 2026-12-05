using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>The int8 repack's block linears on CUDA, on <see cref="DuoInt8DriftTests"/>' synthetic DiT: kept packed, they must take the resident
/// int8 GEMM, which rotates and quantizes the activations, so the chunk differs from the same int8 weights dequantized to BF16 beforehand (equal
/// output would mean the backend dequantized them on the host on every call). Prints both errors against the BF16 weights and the drift over a
/// six-chunk rollout. Reported as skipped when no CUDA device opens. Bounds as in the CPU tests, written before the first run.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class DuoInt8GpuTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void PackedInt8RowsTakeTheInt8GemmAndStayNearTheBf16Weights()
    {
        Dictionary<string, float[]> master = DuoInt8DriftTests.MasterWeights();
        using CudaBackend cuda = new(0, PtxDirectory());
        float[] bf16 = DuoInt8DriftTests.FirstBlock(master, _ => false, cuda);
        float[] packed = DuoInt8DriftTests.FirstBlock(master, _ => true, cuda);
        float[] widened = DuoInt8DriftTests.FirstBlock(master, _ => true, cuda, holder: TestBackends.Cpu);

        double packedError = DuoInt8DriftTests.RelativeL2(packed, bf16), widenedError = DuoInt8DriftTests.RelativeL2(widened, bf16);
        double gap = DuoInt8DriftTests.RelativeL2(packed, widened);
        output.WriteLine($"first chunk on CUDA, relative L2 against BF16 weights: packed int8 {packedError:E3}, int8 dequantized beforehand "
            + $"{widenedError:E3}; packed against dequantized {gap:E3}");
        Assert.True(gap > 1e-6, "The packed rows gave the dequantized result: the int8 GEMM did not run.");
        Assert.InRange(packedError, 1e-6, DuoInt8DriftTests.BlockBound);
    }

    [CudaDeviceFact]
    public void ASixChunkRolloutOnTheInt8GemmStaysWithinTheDriftBound()
    {
        Dictionary<string, float[]> master = DuoInt8DriftTests.MasterWeights();
        using CudaBackend cuda = new(0, PtxDirectory());
        (IReadOnlyList<float[]> bf16, _) = DuoInt8DriftTests.Rollout(master, quantize: false, cuda);
        (IReadOnlyList<float[]> int8, _) = DuoInt8DriftTests.Rollout(master, quantize: true, cuda);
        double[] drift = [.. Enumerable.Range(0, DuoInt8DriftTests.RolloutBlocks).Select(b => DuoInt8DriftTests.RelativeL2(int8[b], bf16[b]))];
        output.WriteLine($"CUDA rollout, int8 against BF16 per chunk: {string.Join(", ", drift.Select(d => d.ToString("E3")))}; "
            + $"growth {drift.Max() / drift[0]:F2}");
        Assert.All(drift, d => Assert.InRange(d, 1e-7, DuoInt8DriftTests.BlockBound));
        Assert.True(drift.Max() / drift[0] <= DuoInt8DriftTests.GrowthBound, $"Drift grew {drift.Max() / drift[0]:F2}x over the rollout.");
    }

    private static string PtxDirectory()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate))
            {
                return candidate;
            }
        }
        throw new DirectoryNotFoundException("src/HartsyInference.Cuda/Ptx was not found above the test output.");
    }
}
