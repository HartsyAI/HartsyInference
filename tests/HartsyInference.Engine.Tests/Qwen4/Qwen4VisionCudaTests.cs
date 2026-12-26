using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;
using Xunit;
using static HartsyInference.Engine.Tests.Qwen4.Qwen4VisionParityTests;

namespace HartsyInference.Engine.Tests.Qwen4;

/// <summary>Qwen4 image input on CUDA against the CPU path, on the tiny vision checkpoint (BF16 on disk: the trunk loads widened to F32, the
/// tower keeps BF16; tolerance 1e-3, stated before the run). On the default route each stage is held to the CPU on the same input: the tower's
/// rows, and the prefill logits from the CPU's rows; the cached greedy continuation from the device's rows must equal the reference ids. On the
/// exact route (<see cref="CudaBackend.HighPrecisionGemm"/>, which runs the tower's BF16 GEMMs in F32 instead of rounding the activations to
/// BF16) the prefill logits from the device's own rows are held to the CPU end to end. One card, the same card with an expert cache too small
/// for every expert, and a two-card split. Control: blank image rows must move the logits.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4VisionCudaTests
{
    private const float Tolerance = 1e-3f;

    [CudaDeviceFact]
    public void Cuda_ImageTower_WithDynamicW8A8_PreservesFloatingRows()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        cuda.HighPrecisionGemm = false;
        cuda.EnableW8A8 = false;
        Qwen4ImageFeatures reference = EncodeOn(cuda);
        cuda.EnableW8A8 = true;
        Qwen4ImageFeatures candidate = EncodeOn(cuda);
        Assert.True(cuda.EnableW8A8);
        Assert.False(cuda.HighPrecisionGemm);
        Assert.Equal(reference.Grid, candidate.Grid);
        Assert.True(MemoryMarshal.AsBytes(reference.Rows.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(candidate.Rows.AsSpan())),
            "Dynamic INT8 changed the image rows that seed the text cache.");
    }

    [CudaDeviceFact]
    public void Cuda_ImagePrompt_MatchesTheCpuPath()
    {
        Expected cpu = CpuRun();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), cuda);
        Check(cpu, cuda, model, [cuda]);
    }

    /// <summary>The routed experts behind a device cache that holds a quarter of them, so most routed rows miss and run from a per-call upload
    /// (<see cref="ExpertOffloadSetup.AttachDeviceOnly"/>): the tiny checkpoint's experts are F32 after the load, which the packed CPU kernels
    /// of the host-runner offload do not read.</summary>
    [CudaDeviceFact]
    public void Cuda_ImagePrompt_WithExpertOffload_MatchesTheCpuPath()
    {
        Expected cpu = CpuRun();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        string dir = Path.Combine(Dir, "model");
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json"))).NumLayers;
        using Qwen4Model model = Qwen4Model.Load(dir, LlmPlacement.Single(cuda, layers), new Qwen4LoadOptions { ResidentWeights = true, OffloadedStages = [true] });
        long experts = model.EnumerateExpertWeights().Sum(t => Tensor.ComputeByteSize(t.Shape, t.DType));
        using MoeExpertOffload offload = ExpertOffloadSetup.AttachDeviceOnly(cuda, model, Math.Max(1, experts / 4), "[qwen4 vision offload test]");
        Check(cpu, cuda, model, [cuda]);
        MoeOffloadStats stats = offload.Stats;
        Assert.True(stats.StreamedRows + stats.HostRows > 0, $"no routed row missed the quarter-size cache ({stats}); the offload arm has no power");
    }

    [TwoCudaDevicesFact]
    public void Cuda_TwoDevices_ImagePrompt_MatchesTheCpuPath()
    {
        Expected cpu = CpuRun();
        string ptx = CudaPtxDirectory.Resolve();
        using CudaBackend cuda0 = new(0, ptx);
        using CudaBackend cuda1 = new(1, ptx);
        string dir = Path.Combine(Dir, "model");
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json"))).NumLayers;
        using Qwen4Model model = Qwen4Model.Load(dir, new LlmPlacement([new LlmStage(cuda0, 0, layers / 2), new LlmStage(cuda1, layers / 2, layers)]),
            new Qwen4LoadOptions { ResidentWeights = true });
        Check(cpu, cuda1, model, [cuda0, cuda1]);
    }

    /// <summary>With the step graph on, the decode after an image takes the graph: each row rotates at its M-RoPE
    /// position, and the ids are the reference ids. Control: a text-only sequence takes the graph path too.</summary>
    [CudaDeviceFact]
    public void Cuda_StepGraphOn_DecodeAfterTheImage_TakesTheGraph_AndGivesTheReferenceIds()
    {
        Expected cpu = CpuRun();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), cuda);
        model.UseStepGraph = true;
        int[] want = ReadIds("generated_ids");

        using (Qwen4DecodeState text = model.NewState())
        {
            model.Advance(text, [.. want], null);
            foreach (int id in want) model.Advance(text, [id], null);
        }
        long graphPath = model.StepGraphStats.GraphSteps + model.StepGraphStats.PartialSteps;
        Assert.True(graphPath > 0, $"a text-only decode never took the graph path ({model.StepGraphStats}); the control has no power");

        Assert.Equal(want, Qwen4VisionDecode.Greedy(model, cpu.Prompt, ImageToken, cpu.Features.Rows, [cpu.Features.Grid], want.Length));
        Assert.Equal(graphPath + want.Length - 1, model.StepGraphStats.GraphSteps + model.StepGraphStats.PartialSteps);
        Assert.Equal(0, model.StepGraphStats.PositionOffsetSteps);
    }

    /// <summary>The CPU side: the tower's rows, the image prompt's positions and prefill logits.</summary>
    private static Expected CpuRun()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(cpu, tower, pixels, Patch, Merge);
        int[] prompt = ReadIds("prompt_ids");
        int[] positions = MRopePositions.Build(prompt, ImageToken, [features.Grid], out _);
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), cpu);
        float[] logits = model.Project(model.HiddenWithImages(prompt, ImageToken, features.Rows, positions), prompt.Length);
        return new Expected(features, prompt, positions, logits);
    }

    /// <summary>The device side against the CPU side: the tower on <paramref name="towerBackend"/>, the trunk as loaded on <paramref name="backends"/>.
    /// The default route compares each stage on the CPU's input, since the tower's BF16 GEMMs round its rows and the trunk carries that rounding
    /// into the logits; the exact route compares the whole chain.</summary>
    private static void Check(Expected cpu, CudaBackend towerBackend, Qwen4Model model, IReadOnlyList<CudaBackend> backends)
    {
        Qwen4ImageFeatures features = EncodeOn(towerBackend);
        AssertClose("tower rows, device vs CPU", cpu.Features.Rows, features.Rows, Tolerance);
        Assert.Equal(cpu.Features.Grid, features.Grid);

        float[] logits = model.Project(model.HiddenWithImages(cpu.Prompt, ImageToken, cpu.Features.Rows, cpu.Positions), cpu.Prompt.Length);
        AssertClose("prefill logits from the CPU's rows, device vs CPU", cpu.Logits, logits, Tolerance);

        float[] blank = model.Project(model.HiddenWithImages(cpu.Prompt, ImageToken, new float[features.Rows.Length], cpu.Positions), cpu.Prompt.Length);
        float moved = 0;
        for (int i = 0; i < blank.Length; i++) moved = Math.Max(moved, MathF.Abs(blank[i] - logits[i]));
        Assert.True(moved > Tolerance, $"blank image rows moved the logits by only {moved:E3}; the image control has no power");

        int[] want = ReadIds("generated_ids");
        Assert.Equal(want, Qwen4VisionDecode.Greedy(model, cpu.Prompt, ImageToken, features.Rows, [features.Grid], want.Length));

        bool[] before = [.. backends.Select(static b => b.HighPrecisionGemm)];
        foreach (CudaBackend backend in backends) backend.HighPrecisionGemm = true;
        try
        {
            Qwen4ImageFeatures exact = EncodeOn(towerBackend);
            float[] chain = model.Project(model.HiddenWithImages(cpu.Prompt, ImageToken, exact.Rows, cpu.Positions), cpu.Prompt.Length);
            AssertClose("prefill logits from the device's rows, exact route, device vs CPU", cpu.Logits, chain, Tolerance);
        }
        finally
        {
            for (int i = 0; i < backends.Count; i++) backends[i].HighPrecisionGemm = before[i];
        }
    }

    private static Qwen4ImageFeatures EncodeOn(IBackend backend)
    {
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        return Qwen4VisionInput.Encode(backend, tower, pixels, Patch, Merge);
    }

    private sealed record Expected(Qwen4ImageFeatures Features, int[] Prompt, int[] Positions, float[] Logits);

    /// <summary>A fact reported as skipped, never passed, unless two CUDA devices open.</summary>
    private sealed class TwoCudaDevicesFactAttribute : FactAttribute
    {
        public TwoCudaDevicesFactAttribute()
        {
            if (GpuDevices.CudaFailure is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}).";
            else if (CudaTopology.Probe().Count < 2) Skip = "SKIPPED: fewer than two CUDA devices; the two-card image check did not run.";
        }
    }
}
