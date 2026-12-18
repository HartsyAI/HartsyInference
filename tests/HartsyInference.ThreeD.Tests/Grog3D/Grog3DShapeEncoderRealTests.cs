using System.Diagnostics;
using HartsyInference.Core.Sparse;
using HartsyInference.Cuda;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Pipelines.Stages;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>
/// A real mesh through the released shape encoder on the GPU: the O-Voxel build on the CPU, the encoder on CUDA, the standardisation. Reports the time and the pool's peak and keeps the
/// grid and the standardised latent for the parity run. Env: <c>GROG3D_SHAPE_ENC</c> (the encoder file), <c>GROG3D_UP_MESH</c> (<c>tools/parity/grog3d_texture_reference.py prepare</c>'s
/// mesh), and optionally <c>GROG3D_ENC_OUT</c> (a folder for <c>ovoxel.bin</c> and <c>latent.bin</c>).
/// </summary>
[Trait("Category", "GpuIntegration")]
public sealed class Grog3DShapeEncoderRealTests(ITestOutputHelper output)
{
    [RealWeightsFact("GROG3D_SHAPE_ENC", "GROG3D_UP_MESH")]
    public void ARealMesh_EncodesToAFiniteStandardisedLatent_WithinTheCard()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("no CUDA device");
            return;
        }

        float[] vertices;
        int[] faces;
        using (BinaryReader mesh = new(File.OpenRead(Environment.GetEnvironmentVariable("GROG3D_UP_MESH")!)))
        {
            int vertexCount = mesh.ReadInt32();
            int faceCount = mesh.ReadInt32();
            vertices = new float[vertexCount * 3];
            for (int i = 0; i < vertices.Length; i++)
            {
                vertices[i] = mesh.ReadSingle();
            }

            faces = new int[faceCount * 3];
            for (int i = 0; i < faces.Length; i++)
            {
                faces[i] = mesh.ReadInt32();
            }
        }

        List<IDisposable> owned = [];
        try
        {
            using ShapeVaeEncoderStage encoder = ShapeVaeEncoderStage.LoadNextDcF16C32(Environment.GetEnvironmentVariable("GROG3D_SHAPE_ENC")!, owned);
            using CudaBackend backend = new(0, Grog3DFlowGpuTests.PtxDir());
            Grog3DShapeConditionStage stage = new(encoder);

            Stopwatch clock = Stopwatch.StartNew();
            OVoxelGrid grid = OVoxelBuilder.Build(vertices, faces);
            output.WriteLine($"O-Voxel build {clock.Elapsed.TotalSeconds:F1} s: {grid.Count} cells, side {grid.Side}");

            backend.GetMemPoolHighWater(reset: true);
            clock.Restart();
            SparseTensor latent = encoder.Encode(backend, grid);
            Grog3DShapeConditionStage.Standardize(latent);
            double seconds = clock.Elapsed.TotalSeconds;
            (long reserved, long used) = backend.GetMemPoolHighWater(reset: true);
            output.WriteLine($"encoder {seconds:F1} s, pool high water {used / 1048576.0:F0} MiB used / {reserved / 1048576.0:F0} MiB reserved; {latent.Count} latent cells");

            ReadOnlySpan<float> values = latent.Feats.AsReadOnlySpan<float>();
            double sum = 0, square = 0;
            for (int i = 0; i < values.Length; i++)
            {
                Assert.True(float.IsFinite(values[i]), $"latent value {i} is {values[i]}");
                sum += values[i];
                square += (double)values[i] * values[i];
            }

            output.WriteLine($"standardised latent mean {sum / values.Length:F3}, rms {Math.Sqrt(square / values.Length):F3}");
            Assert.True(latent.Count > 0 && latent.Count <= grid.Count);
            Assert.Equal(32, latent.Resolution);

            string? folder = Environment.GetEnvironmentVariable("GROG3D_ENC_OUT");
            if (folder is not null)
            {
                Directory.CreateDirectory(folder);
                using BinaryWriter writer = new(File.Create(Path.Combine(folder, "latent.bin")));
                writer.Write(latent.Count);
                writer.Write(latent.Channels);
                for (int i = 0; i < latent.Count; i++)
                {
                    writer.Write(latent.Coords[i * 4 + 1]);
                    writer.Write(latent.Coords[i * 4 + 2]);
                    writer.Write(latent.Coords[i * 4 + 3]);
                }

                foreach (float v in values)
                {
                    writer.Write(v);
                }
            }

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
}
