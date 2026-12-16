using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Stages;
using HartsyInference.ThreeD.Sampling;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The structure stage's public <see cref="Grog3DStructureStage.Sample"/> once, whole: the flow read from a <c>.pt</c> file, the scene's conditioning, the sampling loop, the real
/// 64³ structure decoder and the pooling to the geometry lattice of 32. The flow is the tiny fixture flow widened to the release's latent (8 channels on a 16³ lattice, random input and
/// output layers), so only the decoder is a real checkpoint (<c>GROG3D_SS_DECODER</c>, TRELLIS.2's <c>ss_dec_conv3d_16l8</c>); what is checked is that the stages are wired right, not
/// that a random flow makes a room.</summary>
[Trait("Category", "Integration")]
public sealed class Grog3DStructureStageTests : IDisposable
{
    private const int Resolution = 16, Channels = 8;
    private readonly string _folder = Directory.CreateTempSubdirectory("grog3d-structure-").FullName;
    private readonly ITestOutputHelper _output;

    public Grog3DStructureStageTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static TorchTensorData RandomTensor(long[] shape, int seed, float scale)
    {
        Random rng = new(seed);
        float[] values = new float[shape.Aggregate(1L, (a, b) => a * b)];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        }

        return new TorchTensorData(shape, values);
    }

    /// <summary>The tiny dense flow's file at the release's latent: the fixture's blocks and conditioning, new input and output layers, and the RoPE buffer the loader checks.</summary>
    private string WriteFlow(Trellis2FlowConfig config)
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_flow_tiny.safetensors");
        List<KeyValuePair<string, object>> entries = [];
        foreach (string key in f.Keys.Where(k => k.StartsWith("ss.w.", StringComparison.Ordinal) && !k.Contains("rope_phases", StringComparison.Ordinal)))
        {
            string name = key["ss.w.".Length..];
            using Tensor t = f.Tensor(key);
            long[] shape = [.. Enumerable.Range(0, t.Shape.Rank).Select(i => t.Shape[i])];
            entries.Add(name switch
            {
                "input_layer.weight" => new(name, RandomTensor([64, Channels], 1, 0.3f)),
                "out_layer.weight" => new(name, RandomTensor([Channels, 64], 2, 0.3f)),
                "out_layer.bias" => new(name, RandomTensor([Channels], 3, 0.1f)),
                _ => new(name, new TorchTensorData(shape, t.AsReadOnlySpan<float>().ToArray())),
            });
        }

        int tokens = Resolution * Resolution * Resolution, pairs = config.HeadDim / 2;
        using Trellis2RopeTable table = Trellis2RopeTable.Build(config.HeadDim, Trellis2RopeTable.DenseGridPositions(Resolution), tokens);
        ReadOnlySpan<float> cos = table.Cos.AsReadOnlySpan<float>(), sin = table.Sin.AsReadOnlySpan<float>();
        int rotated = (int)table.Cos.Shape[2];
        float[] rope = new float[tokens * pairs * 2];
        for (int t = 0; t < tokens; t++)
        {
            for (int p = 0; p < pairs; p++)
            {
                rope[(t * pairs + p) * 2] = p < rotated ? cos[t * rotated + p] : 1f;
                rope[(t * pairs + p) * 2 + 1] = p < rotated ? sin[t * rotated + p] : 0f;
            }
        }

        entries.Add(new("rope_phases", new TorchTensorData([tokens, pairs], rope, Complex: true)));
        string path = Path.Combine(_folder, "ss_flow.pt");
        TorchZipCheckpointWriter.Write(path, entries);
        return path;
    }

    /// <summary>The CPU unless <c>GROG3D_TEST_BACKEND=cuda</c>: the real decoder's 3D convolutions take over 20 minutes on the CPU backend.</summary>
    private static IBackend OpenBackend() => Environment.GetEnvironmentVariable("GROG3D_TEST_BACKEND") == "cuda" ? new CudaBackend(0, Grog3DFlowGpuTests.PtxDir()) : new CpuBackend();

    [RealWeightsFact("GROG3D_SS_DECODER")]
    public void Sample_RunsTheFileTheLoopTheDecoderAndThePooling()
    {
        string decoder = Environment.GetEnvironmentVariable("GROG3D_SS_DECODER")!;
        Trellis2FlowConfig config = Grog3DFlowParityTests.Config(true, Channels, Channels, Resolution);
        string flow = WriteFlow(config);
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_stage_tiny.safetensors");
        using Tensor tokens = f.Tensor("scene.cond"), camera = f.Tensor("scene.camera_tokens");
        // the fixture's 69 points sit in the first 64 cells of the 16³ lattice; the other cells are empty
        int[] lengths = new int[Resolution * Resolution * Resolution];
        f.Ints("scene.ss.lengths").CopyTo(lengths, 0);
        Grog3DSceneInput scene = new(tokens, camera, new Grog3DPackedPoints(f.Floats("scene.ss.points"), lengths), new Grog3DPackedPoints(f.Floats("scene.geo.points"), f.Ints("scene.geo.lengths")));
        FlowSamplerParams parameters = new() { Steps = 4, GuidanceStrength = 7.5f, GuidanceRescale = 0.7f, IntervalLow = 0.6, IntervalHigh = 1.0, RescaleT = 5.0 };
        Grog3DSceneNoise noise = new(11);
        using IBackend backend = OpenBackend();
        using Grog3DStructureStage stage = Grog3DStructureStage.Load(flow, config, decoder);

        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        List<string> trace = [];
        string? live = Environment.GetEnvironmentVariable("GROG3D_STRUCTURE_TRACE");   // optional file the steps' times go to as they happen, for a run that is watched
        int[] cells = stage.Sample(backend, scene, noise, parameters, step =>
        {
            trace.Add($"step {step} at {clock.Elapsed.TotalSeconds:F1} s");
            if (live is not null) { File.AppendAllText(live, trace[^1] + "\n"); }
        });
        trace.Add($"flow, decoder and pooling done at {clock.Elapsed.TotalSeconds:F1} s");

        _output.WriteLine($"{cells.Length / 4} occupied cells of the {Grog3DRelease.GeometryResolution}³ lattice; {string.Join("; ", trace)}");
        Assert.NotEmpty(cells);
        Assert.Equal(0, cells.Length % 4);
        HashSet<int> seen = [];
        for (int i = 0; i < cells.Length; i += 4)
        {
            Assert.Equal(0, cells[i]);
            Assert.All(cells.Skip(i + 1).Take(3), v => Assert.InRange(v, 0, Grog3DRelease.GeometryResolution - 1));
            Assert.True(seen.Add((((cells[i + 1] * Grog3DRelease.GeometryResolution) + cells[i + 2]) * Grog3DRelease.GeometryResolution) + cells[i + 3]));
        }
    }
}
