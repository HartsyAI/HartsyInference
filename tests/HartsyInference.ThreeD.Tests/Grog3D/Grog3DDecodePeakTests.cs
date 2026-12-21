using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Stages;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The shape decoder's memory bound against the pool's real peak, per level, with the released decoder (<c>GROG3D_SHAPE_DEC</c>, the Grog3D or TRELLIS.2 file; they are the same bytes) on a
/// latent shaped like a scene: a thin shell of cells, which grows about 4.5x per level, as the room scene does. Every level's peak (pool high-water since the level's report, minus what was in use when the
/// decode began) must stay under <see cref="ShapeVaeMemory.LevelUpperBound"/> of that level, and the bound must not be so loose that it says nothing.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Grog3DDecodePeakTests(ITestOutputHelper output)
{
    /// <summary>A shell of cells around a ball inside the 32³ lattice, <paramref name="count"/> cells at most.</summary>
    private static int[] ShellCells(int count)
    {
        List<int> cells = [];
        const double center = 15.5, radius = 11, thickness = 1.5;
        for (int x = 0; x < 32 && cells.Count / 4 < count; x++)
        {
            for (int y = 0; y < 32 && cells.Count / 4 < count; y++)
            {
                for (int z = 0; z < 32 && cells.Count / 4 < count; z++)
                {
                    double d = Math.Sqrt(((x - center) * (x - center)) + ((y - center) * (y - center)) + ((z - center) * (z - center)));
                    if (Math.Abs(d - radius) <= thickness)
                    {
                        cells.AddRange([0, x, y, z]);
                    }
                }
            }
        }

        return [.. cells];
    }

    [RealWeightsFact("GROG3D_SHAPE_DEC")]
    public void EveryLevelsBound_HoldsAgainstTheMeasuredPeak_AndIsNotLoose()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("no CUDA device; the pool peaks cannot be read");
            return;
        }

        List<IDisposable> owned = [];
        try
        {
            using ShapeVaeDecoderStage decoder = ShapeVaeDecoderStage.LoadNextDcF16C32(Environment.GetEnvironmentVariable("GROG3D_SHAPE_DEC")!, owned);
            using CudaBackend backend = new(0, Grog3DFlowGpuTests.PtxDir());
            int[] coords = ShellCells(4300);
            int cells = coords.Length / 4;
            Tensor feats = new(new TensorShape(cells, 32), DType.F32);
            Random random = new(5);
            Span<float> values = feats.AsSpan<float>();
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = (float)((random.NextDouble() * 2) - 1);
            }

            SparseTensor latent = new(feats, coords, 32);
            List<ShapeVaeLevel> levels = [];
            List<long> peaks = [];
            long baseline = 0;
            void Report(ShapeVaeLevel level)
            {
                (long _, long usedHigh) = backend.GetMemPoolHighWater(reset: true);
                if (levels.Count == 0)
                {
                    baseline = backend.GetMemPoolHighWater(reset: true).UsedHighBytes;
                }
                else
                {
                    peaks.Add(usedHigh - baseline);
                }

                levels.Add(level);
            }

            decoder.Decode(backend, latent, Report);
            peaks.Add(backend.GetMemPoolHighWater(reset: true).UsedHighBytes - baseline);
            latent.Feats.Dispose();

            Assert.Equal(levels.Count, peaks.Count);
            for (int i = 0; i < levels.Count; i++)
            {
                long bound = ShapeVaeMemory.LevelUpperBound(levels[i]);
                output.WriteLine($"level {i}: {levels[i].Voxels} voxels x {levels[i].Channels}, peak {peaks[i] / 1048576.0:F0} MiB, bound {bound / 1048576.0:F0} MiB, weights {levels[i].WeightBytes / 1048576.0:F0} MiB");
                Assert.True(peaks[i] <= bound, $"level {i} peaked at {peaks[i]} bytes, over its bound {bound}");
            }

            // A bound that is never near the peak would refuse scenes that fit; it may be at most a few times the peak on the levels that hold the activations.
            long biggestPeak = peaks.Max();
            long biggestBound = levels.Select(ShapeVaeMemory.LevelUpperBound).Max();
            Assert.True(biggestBound <= 4 * biggestPeak, $"the bound {biggestBound} is more than 4x the peak {biggestPeak}");
        }
        finally
        {
            foreach (IDisposable loader in owned)
            {
                loader.Dispose();
            }
        }
    }
}
