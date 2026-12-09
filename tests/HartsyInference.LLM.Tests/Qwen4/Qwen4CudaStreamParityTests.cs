using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>CUDA logits over a prefill and cached single-token decode steps must
/// match the CPU backend on the same weights within <see cref="Tolerance"/>, on one stage and on two stages (two CUDA backends on the one
/// device), with and without a host expert offload attached. A machine with no CUDA device reports each as skipped.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4CudaStreamParityTests
{
    private const float Tolerance = 1e-3f;
    private const int Prefill = 20, DecodeSteps = 12;
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");
    private static readonly Qwen4LoadOptions Resident = new() { ResidentWeights = true };

    /// <summary>How the routed experts are held: all resident, a host cache whose misses run on the host, or a device cache whose misses
    /// run on the device from a per-call upload.</summary>
    public enum Experts { Resident, HostCache, DeviceCache }

    [CudaTheory]
    [InlineData("tiny", 1, Experts.Resident)]
    [InlineData("tiny_ple", 1, Experts.Resident)]
    [InlineData("tiny_sparse", 1, Experts.Resident)]
    [InlineData("tiny", 2, Experts.Resident)]
    [InlineData("tiny_ple", 2, Experts.Resident)]
    [InlineData("tiny_sparse", 2, Experts.Resident)]
    [InlineData("tiny", 1, Experts.HostCache)]
    [InlineData("tiny_ple", 1, Experts.HostCache)]
    [InlineData("tiny", 2, Experts.HostCache)]
    [InlineData("tiny_ple", 2, Experts.HostCache)]
    [InlineData("tiny", 1, Experts.DeviceCache)]
    [InlineData("tiny_ple", 1, Experts.DeviceCache)]
    [InlineData("tiny", 2, Experts.DeviceCache)]
    [InlineData("tiny", 1, Experts.Resident, true)]
    [InlineData("tiny_ple", 1, Experts.Resident, true)]
    [InlineData("tiny_sparse", 1, Experts.Resident, true)]
    [InlineData("tiny", 2, Experts.Resident, true)]
    [InlineData("tiny_ple", 2, Experts.Resident, true)]
    [InlineData("tiny", 1, Experts.HostCache, true)]
    public void Cuda_PrefillAndDecode_MatchCpu(string fixture, int stages, Experts experts, bool stepGraph = false)
    {
        string dir = Path.Combine(Root, fixture);
        string modelDir = Path.Combine(dir, "model");
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(dir))[..(Prefill + DecodeSteps)];
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        int layers = cfg.NumLayers, split = layers / 2;
        string what = $"{fixture} stages={stages} experts={experts}";

        using IBackend cpu = new CpuBackend();
        using Qwen4Model reference = Qwen4Model.Load(modelDir, cpu);
        float[][] want = Steps(reference, ids);

        string ptx = CudaPtxDirectory.Resolve();
        using CudaBackend cuda0 = new(0, ptx);
        using CudaBackend cuda1 = new(0, ptx);
        LlmPlacement placement = stages == 1
            ? new LlmPlacement([new LlmStage(cuda0, 0, layers)])
            : new LlmPlacement([new LlmStage(cuda0, 0, split), new LlmStage(cuda1, split, layers)]);
        Qwen4LoadOptions options = experts == Experts.Resident
            ? Resident
            : new Qwen4LoadOptions { ResidentWeights = true, OffloadedStages = [.. Enumerable.Repeat(true, stages)] };
        using Qwen4Model model = Qwen4Model.Load(modelDir, placement, options);
        long expertBytes = 3L * cfg.MoeIntermediateSize * cfg.HiddenSize * sizeof(float);
        List<MoeExpertOffload> offloads = [];
        for (int s = 0; experts != Experts.Resident && s < stages; s++)
        {
            int start = stages == 1 ? 0 : s == 0 ? 0 : split, end = stages == 1 ? layers : s == 0 ? split : layers;
            MoeExpertOffload? current = null;
            if (experts == Experts.HostCache)
            {
                F32HostRunner runner = new(() => current!, cfg.HiddenSize, cfg.MoeIntermediateSize);
                current = new MoeExpertOffload(new HostExpertCache(2 * expertBytes), runner, new DecayedLfuHysteresisPolicy(0.999, 0.25))
                    { StreamRowThreshold = 1 << 20 };
            }
            else
            {
                current = CudaMoeOffload.CreateDeviceOnly(s == 0 ? cuda0 : cuda1, 6 * expertBytes, model.EnumerateStageExpertWeights(start, end));
            }
            offloads.Add(current);
            model.AttachStageExpertOffload(current, start, end);
        }
        model.UseStepGraph = stepGraph;
        float[][] got = Steps(model, ids);
        // Resident text decode below the budget replays its steps from graphs; an offloaded stage or the sparse fixture stays eager.
        if (stepGraph && experts == Experts.Resident && fixture != "tiny_sparse")
            Assert.True(model.StepGraphReplays > 0, $"{what}: no decode step replayed from a graph");
        foreach (MoeExpertOffload o in offloads) o.Dispose();

        for (int s = 0; s < want.Length; s++)
        {
            Assert.Equal(want[s].Length, got[s].Length);
            float worst = 0;
            for (int i = 0; i < want[s].Length; i++)
            {
                Assert.True(float.IsFinite(got[s][i]), $"{what} step {s}: logit {i} is {got[s][i]}");
                worst = MathF.Max(worst, MathF.Abs(want[s][i] - got[s][i]));
            }
            Assert.True(worst <= Tolerance, $"{what} step {s}: max |cuda - cpu| = {worst} exceeds {Tolerance}");
        }
    }

    /// <summary>The last row's logits after the prefill and after each single-token decode step.</summary>
    private static float[][] Steps(Qwen4Model model, int[] ids)
    {
        using Qwen4DecodeState st = model.NewState();
        List<float[]> steps = [];
        float[] rows = model.Advance(st, ids[..Prefill], null);
        steps.Add(model.Project(rows[^model.Config.HiddenSize..], 1));
        for (int t = Prefill; t < ids.Length; t++)
        {
            rows = model.Advance(st, ids[t..(t + 1)], null);
            steps.Add(model.Project(rows, 1));
        }
        return [.. steps];
    }

    private sealed class F32HostRunner(Func<MoeExpertOffload> offload, int hidden, int intermediate) : IExpertHostRunner
    {
        public void Run(ExpertProgram program, ExpertKey key, ReadOnlySpan<float> x, int rows, Span<float> y)
        {
            ExpertWeights w = offload().Resolve(key);
            F32ExpertWeights f32 = new(hidden, intermediate, w.W1.Weight.AsReadOnlySpan<float>().ToArray(),
                w.W3.Weight.AsReadOnlySpan<float>().ToArray(), w.W2.Weight.AsReadOnlySpan<float>().ToArray());
            ExpertProgramReference.Apply(program, f32, x, rows, y);
        }
    }
}
