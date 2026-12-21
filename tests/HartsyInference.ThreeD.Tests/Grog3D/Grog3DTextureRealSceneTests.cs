using System.Diagnostics;
using HartsyInference.Cuda;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Pipelines.Requests;
using HartsyInference.Vision.Codec;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The texture route end to end on the 3060 with the release weights: a reconstructed room mesh (<c>GROG3D_TEX_MESH</c>, the raw int32 counts, float32 vertices and int32 faces the parity harness writes),
/// the photos beside <c>GROG3D_PHOTO0</c>, the Grog3D folder around <c>GROG3D_VGGT</c> (with the shape encoder and <c>tex_flow.pt</c>) and optionally <c>GROG3D_TEX_DEC</c> for a PBR decoder that sits elsewhere.
/// Prints each stage's time, the device's peak, and writes the textured GLB to <c>GROG3D_OUT</c>.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Grog3DTextureRealSceneTests(ITestOutputHelper output)
{
    private static long DeviceMiB()
    {
        try
        {
            using Process process = Process.Start(new ProcessStartInfo("nvidia-smi", "--query-gpu=memory.used --format=csv,noheader,nounits -i 0")
            { RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true })!;
            string text = process.StandardOutput.ReadToEnd().Trim();
            process.WaitForExit(2000);
            return long.TryParse(text, out long value) ? value : -1;
        }
        catch (Exception)
        {
            return -1;
        }
    }

    [RealWeightsFact("GROG3D_VGGT", "GROG3D_PHOTO0", "GROG3D_TEX_MESH")]
    public void ARoomMesh_IsTexturedWithTheReleaseWeights_WithinTheCard()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("no CUDA device");
            return;
        }

        string vggt = Environment.GetEnvironmentVariable("GROG3D_VGGT")!;
        string photoFolder = Path.GetDirectoryName(Environment.GetEnvironmentVariable("GROG3D_PHOTO0")!)!;
        string outFolder = Environment.GetEnvironmentVariable("GROG3D_OUT") ?? Path.Combine(Path.GetTempPath(), "grog3d-texture");
        Directory.CreateDirectory(outFolder);
        long seed = long.TryParse(Environment.GetEnvironmentVariable("GROG3D_REAL_SEED"), out long s) ? s : 0;

        Mesh mesh;
        using (BinaryReader reader = new(File.OpenRead(Environment.GetEnvironmentVariable("GROG3D_TEX_MESH")!)))
        {
            int vertexCount = reader.ReadInt32(), faceCount = reader.ReadInt32();
            float[] vertices = new float[vertexCount * 3];
            for (int i = 0; i < vertices.Length; i++)
            {
                vertices[i] = reader.ReadSingle();
            }

            int[] faces = new int[faceCount * 3];
            for (int i = 0; i < faces.Length; i++)
            {
                faces[i] = reader.ReadInt32();
            }

            mesh = new Mesh { Vertices = vertices, Indices = faces };
        }

        List<Grog3DPhoto> photos = [];
        foreach (string file in Directory.EnumerateFiles(photoFolder).Where(f => f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".png", StringComparison.OrdinalIgnoreCase)).Order(StringComparer.Ordinal))
        {
            byte[] bytes = File.ReadAllBytes(file);
            (byte[] rgb, int width, int height) = JpegDecoder.IsJpeg(bytes) ? JpegDecoder.Decode(bytes) : PngDecoder.Decode(bytes);
            photos.Add(new Grog3DPhoto { Rgb = rgb, Width = width, Height = height });
        }

        Assert.True(photos.Count >= 1, "no photo found beside GROG3D_PHOTO0");

        Grog3DModelFiles files = Grog3DModelFiles.Resolve(vggt);
        string? decoder = Environment.GetEnvironmentVariable("GROG3D_TEX_DEC");
        if (decoder is not null)
        {
            files = files with { TextureDecoder = decoder };
        }

        long deviceBase = DeviceMiB(), devicePeak = 0;
        using CancellationTokenSource stop = new();
        Task sampler = Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                devicePeak = Math.Max(devicePeak, DeviceMiB());
                Thread.Sleep(500);
            }
        });

        using CudaBackend backend = new(0, Grog3DFlowGpuTests.PtxDir());
        Grog3DTexturePipeline pipeline = new(backend, files);
        Stopwatch clock = Stopwatch.StartNew();
        string stage = "";
        double stageStart = 0;
        int lastStep = 0, lastTotal = -1;
        Grog3DTextureResult result = pipeline.Texture(
            photos,
            new Grog3DResult(mesh, mesh, new PaddedCube(0, 0, 0, 1), photos.Count, 0, 0),
            new Grog3DTextureOptions { Seed = seed, Log = line => output.WriteLine($"{clock.Elapsed.TotalSeconds,7:F1} s  {line}") },
            progress =>
            {
                lastStep = progress.Step;
                lastTotal = progress.TotalSteps;
                if (progress.Stage != stage)
                {
                    output.WriteLine($"{clock.Elapsed.TotalSeconds,7:F1} s  stage '{stage}' took {clock.Elapsed.TotalSeconds - stageStart:F1} s");
                    stage = progress.Stage ?? "";
                    stageStart = clock.Elapsed.TotalSeconds;
                }
            });
        stop.Cancel();
        sampler.Wait();

        byte[] glb = result.ToGlb();
        string path = Path.Combine(outFolder, "room_textured.glb");
        File.WriteAllBytes(path, glb);
        output.WriteLine($"total {clock.Elapsed.TotalSeconds:F0} s; device peak {devicePeak - deviceBase} MiB over a base of {deviceBase} MiB; {result.Mesh.TriangleCount} faces, "
            + $"{result.CoveredTexels} texels covered; GLB {glb.Length / 1048576.0:F1} MiB at {path}; warnings: {string.Join("; ", result.Warnings)}");
        Assert.Equal(lastTotal, lastStep); // progress reaches its total
        Assert.True(result.Mesh.TriangleCount > 0);
        Assert.NotNull(result.Mesh.Uvs);
    }
}
