using System.Diagnostics;
using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Cuda;
using HartsyInference.ThreeD.Io;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Pipelines.Requests;
using HartsyInference.Vision.Codec;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>One real scene through the whole Grog3D pipeline with the release weights: the four photos beside <c>GROG3D_PHOTO0</c> (every <c>*.jpg</c> or <c>*.png</c> in its folder, in name
/// order), the model folder of <c>GROG3D_VGGT</c>. Prints the time, the peak device memory and the peak host memory of every stage, and writes the mesh (PLY and GLB) and the log to
/// <c>GROG3D_OUT</c> (a folder outside the repository). <c>GROG3D_REAL_BACKEND=cuda</c> runs on the card (the CPU backend takes hours); <c>GROG3D_REAL_STEPS</c> shortens both flows for a fit check.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Grog3DRealSceneTests
{
    private readonly ITestOutputHelper _output;

    public Grog3DRealSceneTests(ITestOutputHelper output) => _output = output;

    private static IBackend OpenBackend() =>
        Environment.GetEnvironmentVariable("GROG3D_REAL_BACKEND") == "cuda" ? new CudaBackend(0, Grog3DFlowGpuTests.PtxDir()) : new CpuBackend();

    /// <summary>Device memory in use on card 0, in MiB, from the driver; -1 when it cannot be read.</summary>
    private static long DeviceMiB()
    {
        try
        {
            using Process process = Process.Start(new ProcessStartInfo("nvidia-smi", "--query-gpu=memory.used --format=csv,noheader,nounits -i 0")
            { RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true })!;
            string text = process.StandardOutput.ReadToEnd().Trim();
            process.WaitForExit(2000);
            return long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out long value) ? value : -1;
        }
        catch (Exception)
        {
            return -1;
        }
    }

    /// <summary>The occupied cells of the sampled structure seen from the front (x, y) and from the side (z, y), one square per cell of the 32³ lattice: a wrong release config shows here before any mesh.</summary>
    private static void WriteStructurePicture(Grog3DStageStore store, Grog3DStageKey stageKey, string path, Action<string> note)
    {
        if (!store.Has(Grog3DStageStore.Structure))
        {
            return;
        }

        int[] cells = store.LoadCells(stageKey);
        int n = cells.Length / 4, side = Grog3DRelease.GeometryResolution, scale = 12, gap = 24;
        HashSet<int> front = [], flank = [];
        int[] low = [side, side, side], high = [-1, -1, -1];
        for (int i = 0; i < n; i++)
        {
            int x = cells[i * 4 + 1], y = cells[i * 4 + 2], z = cells[i * 4 + 3];
            front.Add(x * side + y);
            flank.Add(z * side + y);
            int[] c = [x, y, z];
            for (int a = 0; a < 3; a++)
            {
                low[a] = Math.Min(low[a], c[a]);
                high[a] = Math.Max(high[a], c[a]);
            }
        }

        System.Text.StringBuilder svg = new();
        int width = side * scale * 2 + gap * 3, height = side * scale + gap * 2;
        svg.AppendLine($"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\"><rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>");
        svg.AppendLine($"<text x=\"{gap}\" y=\"16\" font-size=\"13\" font-family=\"sans-serif\">front (x right, y down): {n} cells</text><text x=\"{gap * 2 + side * scale}\" y=\"16\" font-size=\"13\" font-family=\"sans-serif\">side (z right, y down)</text>");
        for (int panel = 0; panel < 2; panel++)
        {
            int left = gap + panel * (side * scale + gap);
            svg.AppendLine($"<rect x=\"{left}\" y=\"{gap}\" width=\"{side * scale}\" height=\"{side * scale}\" fill=\"none\" stroke=\"#999\"/>");
            foreach (int key in panel == 0 ? front : flank)
            {
                svg.AppendLine($"<rect x=\"{left + (key / side) * scale}\" y=\"{gap + (key % side) * scale}\" width=\"{scale}\" height=\"{scale}\" fill=\"#2b6cb0\" fill-opacity=\"0.8\"/>");
            }
        }

        svg.AppendLine("</svg>");
        File.WriteAllText(path, svg.ToString());
        note($"structure picture {path}: {n} cells, x {low[0]}..{high[0]}, y {low[1]}..{high[1]}, z {low[2]}..{high[2]} of {side}; front footprint {front.Count} cells, side {flank.Count}");
    }

    [RealWeightsFact("GROG3D_VGGT", "GROG3D_PHOTO0")]
    public void RoomPhotos_ReconstructToAMesh_WithTheReleaseWeights()
    {
        string models = Path.GetDirectoryName(Environment.GetEnvironmentVariable("GROG3D_VGGT")!)!;
        string photoFolder = Path.GetDirectoryName(Environment.GetEnvironmentVariable("GROG3D_PHOTO0")!)!;
        string outFolder = Environment.GetEnvironmentVariable("GROG3D_OUT") ?? Path.Combine(Path.GetTempPath(), "grog3d-real");
        Directory.CreateDirectory(outFolder);
        string logPath = Path.Combine(outFolder, "stages.log");
        long seed = long.TryParse(Environment.GetEnvironmentVariable("GROG3D_REAL_SEED"), NumberStyles.Integer, CultureInfo.InvariantCulture, out long seedValue) ? seedValue : 0;
        Grog3DStageStore store = new(Path.Combine(outFolder, $"stage-files-{Environment.GetEnvironmentVariable("GROG3D_REAL_STEPS") ?? "release"}-seed{seed}"));
        int? steps = int.TryParse(Environment.GetEnvironmentVariable("GROG3D_REAL_STEPS"), out int s) ? s : null;

        List<Grog3DPhoto> photos = [];
        foreach (string file in Directory.EnumerateFiles(photoFolder).Where(f => f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) || f.EndsWith(".png", StringComparison.OrdinalIgnoreCase)).Order(StringComparer.Ordinal))
        {
            byte[] bytes = File.ReadAllBytes(file);
            (byte[] rgb, int width, int height) = JpegDecoder.IsJpeg(bytes) ? JpegDecoder.Decode(bytes) : PngDecoder.Decode(bytes);
            photos.Add(new Grog3DPhoto { Rgb = rgb, Width = width, Height = height });
        }

        Assert.True(photos.Count >= 1, "no photo found beside GROG3D_PHOTO0");

        Dictionary<string, (double Seconds, long DeviceMiB, long HostMiB)> stages = [];
        string currentStage = "start";
        long deviceBase = DeviceMiB(), devicePeak = 0, hostPeak = 0;
        using CancellationTokenSource stop = new();
        object gate = new();
        Task sampler = Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                long device = DeviceMiB();
                long host = Process.GetCurrentProcess().WorkingSet64 >> 20;
                lock (gate)
                {
                    devicePeak = Math.Max(devicePeak, device);
                    hostPeak = Math.Max(hostPeak, host);
                }

                Thread.Sleep(500);
            }
        });

        Stopwatch clock = Stopwatch.StartNew();
        double stageStarted = 0;
        void Note(string text)
        {
            string line = $"{clock.Elapsed.TotalSeconds,7:F1} s  {text}";
            File.AppendAllText(logPath, line + "\n");
            _output.WriteLine(line);
        }

        void Close(string stage)
        {
            double now = clock.Elapsed.TotalSeconds;
            long device, host;
            lock (gate)
            {
                device = devicePeak;
                host = hostPeak;
                devicePeak = 0;
                hostPeak = 0;
            }

            stages[stage] = (now - stageStarted, device, host);
            Note($"{stage}: {now - stageStarted:F1} s, device peak {device} MiB (base {deviceBase}), host peak {host} MiB");
            stageStarted = now;
        }

        Note($"{photos.Count} photos {photos[0].Width}x{photos[0].Height}; models {models}; backend {Environment.GetEnvironmentVariable("GROG3D_REAL_BACKEND") ?? "cpu"}; steps {steps?.ToString(CultureInfo.InvariantCulture) ?? "release"}");
        using IBackend backend = OpenBackend();
        Grog3DPipeline pipeline = Grog3DPipeline.LoadFromPath(backend, models);
        Grog3DOptions options = new() { Seed = seed, StructureSteps = steps, GeometrySteps = steps, Store = store, Log = Note };
        Grog3DRunKey runKey = Grog3DRunKey.Create(photos, Grog3DModelFiles.Resolve(models), options, options.StructureSampler(), options.GeometrySampler());
        Grog3DResult result;
        try
        {
            result = pipeline.Reconstruct(photos, options, progress =>
            {
                currentStage = progress.Stage ?? "?";
                if (progress.StageStep >= progress.StageSteps)
                {
                    Close(currentStage);
                }
            });
        }
        catch (Exception exception)
        {
            Note($"failed in stage {currentStage}: {exception.GetType().Name}: {exception.Message}");
            throw;
        }
        finally
        {
            stop.Cancel();
            sampler.Wait();
            WriteStructurePicture(store, runKey.Structure, Path.Combine(outFolder, "structure.svg"), Note);
        }

        Note($"total {clock.Elapsed.TotalSeconds:F1} s; cells {result.GeometryCells}; confident points {result.ConfidentPoints}; raw mesh {result.Raw.VertexCount} v / {result.Raw.TriangleCount} t; mesh {result.Mesh.VertexCount} v / {result.Mesh.TriangleCount} t");
        PlyWriter.SaveMesh(Path.Combine(outFolder, "scene.ply"), result.Mesh);
        File.WriteAllBytes(Path.Combine(outFolder, "scene.glb"), Grog3DGlb.Write(result.Mesh));
        Assert.True(result.Mesh.TriangleCount > 0);
    }
}
