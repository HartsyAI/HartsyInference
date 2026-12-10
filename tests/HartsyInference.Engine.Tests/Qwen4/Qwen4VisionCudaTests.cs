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

/// <summary>Qwen4 image input on CUDA against the CPU path, on the tiny vision checkpoint (F32 both sides; tolerance 1e-3, stated before the run):
/// the tower's rows, the image prompt's prefill logits, and the cached greedy continuation, which must equal the reference ids. One card, the
/// same card with an expert cache too small for every expert, and a two-card split. Control: blank image rows must move the logits.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4VisionCudaTests
{
    private const float Tolerance = 1e-3f;

    [CudaDeviceFact]
    public void Cuda_ImagePrompt_MatchesTheCpuPath()
    {
        Expected cpu = CpuRun();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), cuda);
        Check(cpu, cuda, model);
    }

    [CudaDeviceFact]
    public void Cuda_ImagePrompt_WithExpertOffload_MatchesTheCpuPath()
    {
        Expected cpu = CpuRun();
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(Dir, "model"), cuda);
        long experts = model.EnumerateExpertWeights().Sum(t => Tensor.ComputeByteSize(t.Shape, t.DType));
        int layers = model.Config.NumLayers;
        // A quarter of the experts fit, so most routed rows run as cache misses.
        using MoeExpertOffload offload = ExpertOffloadSetup.Attach(cuda, model, model.EnumerateStageDenseGroups(0, layers, last: true),
            Math.Max(1, experts / 4), "[qwen4 vision offload test]");
        Check(cpu, cuda, model);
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
        Check(cpu, cuda1, model);
    }

    /// <summary>With the step graph on, the decode after an image never takes the graph (it would place each row at the row index) and still
    /// gives the reference ids. Control: a text-only sequence on the same model does take the graph path.</summary>
    [CudaDeviceFact]
    public void Cuda_StepGraphOn_DecodeAfterTheImage_RunsEagerly_AndGivesTheReferenceIds()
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
        Assert.Equal(graphPath, model.StepGraphStats.GraphSteps + model.StepGraphStats.PartialSteps);
        Assert.Equal(want.Length - 1, model.StepGraphStats.PositionOffsetSteps);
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

    /// <summary>The device side against the CPU side: the tower on <paramref name="towerBackend"/>, the trunk as loaded.</summary>
    private static void Check(Expected cpu, IBackend towerBackend, Qwen4Model model)
    {
        using Qwen4VisionTower tower = LoadTower();
        using Tensor pixels = ReadPixelValues();
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(towerBackend, tower, pixels, Patch, Merge);
        AssertClose("tower rows, device vs CPU", cpu.Features.Rows, features.Rows, Tolerance);
        Assert.Equal(cpu.Features.Grid, features.Grid);

        float[] logits = model.Project(model.HiddenWithImages(cpu.Prompt, ImageToken, features.Rows, cpu.Positions), cpu.Prompt.Length);
        AssertClose("prefill logits, device vs CPU", cpu.Logits, logits, Tolerance);

        float[] blank = model.Project(model.HiddenWithImages(cpu.Prompt, ImageToken, new float[features.Rows.Length], cpu.Positions), cpu.Prompt.Length);
        float moved = 0;
        for (int i = 0; i < blank.Length; i++) moved = Math.Max(moved, MathF.Abs(blank[i] - logits[i]));
        Assert.True(moved > Tolerance, $"blank image rows moved the logits by only {moved:E3}; the image control has no power");

        int[] want = ReadIds("generated_ids");
        Assert.Equal(want, Qwen4VisionDecode.Greedy(model, cpu.Prompt, ImageToken, features.Rows, [features.Grid], want.Length));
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
