using System.Numerics;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Sparse;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Pipelines.Stages;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>
/// The shape encoder on a box of a real O-Voxel grid against the release's own encoder (<c>tools/parity/grog3d_texture_reference.py encode</c>, float32 on the CPU, the same cells in).
/// Env: <c>GROG3D_UP_OVOXEL</c> (the grid both sides read), <c>GROG3D_UP_ENCODE</c> (upstream's latent for the box in that file) and <c>GROG3D_SHAPE_ENC</c> (the encoder file).
/// </summary>
[Trait("Category", "Integration")]
public sealed class Grog3DShapeEncoderUpstreamParityTests(ITestOutputHelper output)
{
    [RealWeightsFact("GROG3D_UP_OVOXEL", "GROG3D_UP_ENCODE", "GROG3D_SHAPE_ENC")]
    public void TheEncoderLatentOfARealBox_MatchesUpstream()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable("GROG3D_UP_ENCODE")!);
        int[] box = reference.GetTensor("box").AsReadOnlySpan<int>().ToArray();
        int upCells = reference.GetTensor("input.cells").AsReadOnlySpan<int>()[0];
        int[] upCoords = reference.GetTensor("coords").AsReadOnlySpan<int>().ToArray();
        ReadOnlySpan<float> upLatent = reference.GetTensor("latent").AsReadOnlySpan<float>();

        using BinaryReader file = new(File.OpenRead(Environment.GetEnvironmentVariable("GROG3D_UP_OVOXEL")!));
        int count = file.ReadInt32();
        int[] coords = new int[count * 3];
        for (int i = 0; i < coords.Length; i++)
        {
            coords[i] = file.ReadInt32();
        }

        byte[] local = file.ReadBytes(count * 3);
        byte[] bits = file.ReadBytes(count);
        List<int> kept = [];
        for (int i = 0; i < count; i++)
        {
            if (coords[i * 3] >= box[0] && coords[i * 3] < box[1] && coords[i * 3 + 1] >= box[2] && coords[i * 3 + 1] < box[3]
                && coords[i * 3 + 2] >= box[4] && coords[i * 3 + 2] < box[5])
            {
                kept.Add(i);
            }
        }

        Assert.Equal(upCells, kept.Count);
        int[] xyz = new int[kept.Count * 3];
        byte[] cropLocal = new byte[kept.Count * 3];
        bool[] flags = new bool[kept.Count * 3];
        for (int k = 0; k < kept.Count; k++)
        {
            int i = kept[k];
            for (int a = 0; a < 3; a++)
            {
                xyz[k * 3 + a] = coords[i * 3 + a];
                cropLocal[k * 3 + a] = local[i * 3 + a];
                flags[k * 3 + a] = (bits[i] >> a & 1) == 1;
            }
        }

        OVoxelGrid grid = new(xyz, cropLocal, flags, 512, Vector3.Zero, 1f);
        List<IDisposable> owned = [];
        try
        {
            using ShapeVaeEncoderStage encoder = ShapeVaeEncoderStage.LoadNextDcF16C32(Environment.GetEnvironmentVariable("GROG3D_SHAPE_ENC")!, owned);
            using CpuBackend backend = new();
            System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
            SparseTensor latent = encoder.Encode(backend, grid);
            output.WriteLine($"engine encode of {kept.Count} cells on the CPU: {clock.Elapsed.TotalSeconds:F1} s -> {latent.Count} latent cells (upstream {upCoords.Length / 3})");

            Dictionary<long, int> upRow = new();
            for (int i = 0; i < upCoords.Length / 3; i++)
            {
                upRow[Key(upCoords[i * 3], upCoords[i * 3 + 1], upCoords[i * 3 + 2])] = i;
            }

            Assert.Equal(upCoords.Length / 3, latent.Count);
            ReadOnlySpan<float> feats = latent.Feats.AsReadOnlySpan<float>();
            int channels = latent.Channels;
            double diff = 0, norm = 0, max = 0;
            for (int i = 0; i < latent.Count; i++)
            {
                Assert.True(upRow.TryGetValue(Key(latent.Coords[i * 4 + 1], latent.Coords[i * 4 + 2], latent.Coords[i * 4 + 3]), out int j), "a latent cell upstream does not have");
                for (int c = 0; c < channels; c++)
                {
                    double d = feats[i * channels + c] - (double)upLatent[j * channels + c];
                    diff += d * d;
                    norm += (double)upLatent[j * channels + c] * upLatent[j * channels + c];
                    max = Math.Max(max, Math.Abs(d));
                }
            }

            double relRms = Math.Sqrt(diff / Math.Max(norm, 1e-30));
            output.WriteLine($"latent vs upstream: max abs {max:E2}, relative RMS {relRms:E2}");
            Assert.True(relRms < 5e-3, $"relative RMS {relRms}");
            latent.Feats.Dispose();
        }
        finally
        {
            foreach (IDisposable loader in owned)
            {
                loader.Dispose();
            }
        }
    }

    private static long Key(int x, int y, int z) => ((long)x * 64 + y) * 64 + z;
}
