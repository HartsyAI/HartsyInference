using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>An audit of one cached decode step (T=1) of a real-shape Qwen4 trunk on one CUDA stage (<see cref="Qwen4RealShapeModel"/> at the GGUF
/// file's weight types, layers in the real 3:1 Gated DeltaNet to attention pattern, experts resident, as the generation loop runs it: the trunk,
/// then lm_head over the last row). Prints, per profiler stage, the time and the kernel launches, uploads, readbacks and stream waits of one call;
/// then the whole step's counts and time unprofiled, and with a wait after every launch (the kernels' own time). Opt-in
/// (<c>HARTSY_QWEN4_STEP_AUDIT=1</c>; <c>HARTSY_QWEN4_STEP_LAYERS</c> sets the layer count, default 8); prints only.</summary>
[Trait("Category", "GpuBenchmark")]
public sealed class Qwen4StepAuditCudaBenchmark(ITestOutputHelper output)
{
    private const int Warmup = 5, Steps = 20, LongRun = 200;

    // HARTSY_QWEN4_STEP_CONTEXT sets the prefill length (default 200); a short one makes the long run grow the caches and re-capture.
    private static readonly int Context = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_QWEN4_STEP_CONTEXT"), out int c) ? c : 200;

    [Fact]
    public void DecodeStep_Audit()
    {
        if (Environment.GetEnvironmentVariable("HARTSY_QWEN4_STEP_AUDIT") != "1") return;
        int layerCount = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_QWEN4_STEP_LAYERS"), out int l) ? l : 8;
        bool[] layers = new bool[layerCount];
        for (int i = 0; i < layers.Length; i++) layers[i] = i % 4 != 3;
        int stages = Environment.GetEnvironmentVariable("HARTSY_QWEN4_STEP_STAGES") == "2" ? 2 : 1;
        int vocab = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_QWEN4_STEP_VOCAB"), out int v) ? v : 0;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using CudaBackend second = new(0, CudaPtxDirectory.Resolve());
        // Two stages are two backends on the one device: the stream crosses to the host between them, as at a real stage boundary.
        using Qwen4Model model = Qwen4RealShapeModel.Build(n => stages == 1 ? LlmPlacement.Single(backend, n)
            : new LlmPlacement([new LlmStage(backend, 0, n / 2), new LlmStage(second, n / 2, n)]), layers, fileTypes: true, vocab: vocab);
        model.UseStepGraph = false;
        int d = model.Config.HiddenSize;
        Random rng = new(3);
        using Qwen4DecodeState st = model.NewState();
        int[] prompt = new int[Context];
        for (int i = 0; i < prompt.Length; i++) prompt[i] = rng.Next(model.Config.VocabSize);
        model.Advance(st, prompt, null);
        void Step()
        {
            float[] hidden = model.Advance(st, [rng.Next(model.Config.VocabSize)], null);
            model.Project(hidden.AsSpan(hidden.Length - d, d).ToArray(), 1);
        }
        for (int i = 0; i < Warmup; i++) Step();
        output.WriteLine($"{layerCount} layers ({layers.Count(x => x)} Gated DeltaNet, {layers.Count(x => !x)} attention), {stages} stage(s), "
            + $"vocabulary {model.Config.VocabSize}, context {Context}");

        StageProfiler.Counters = DriverCounters.Snapshot;
        KnobStore.Set(EngineKnobs.StageProfile, true);
        StageProfiler.Reset();
        try
        {
            for (int i = 0; i < Steps; i++) Step();
        }
        finally
        {
            KnobStore.Set(EngineKnobs.StageProfile, false);
            StageProfiler.Counters = null;
        }
        Dictionary<string, (long, long, long, long)> counts = StageProfiler.CountSnapshot().ToDictionary(c => c.Label, c => (c.A, c.B, c.C, c.D));
        output.WriteLine("stage                 calls/step  us/call  launches/call  uploads/call  readbacks/call  syncs/call");
        foreach ((string label, long calls, double totalMs) in StageProfiler.Snapshot())
        {
            (long a, long b, long c, long dd) = counts.GetValueOrDefault(label);
            output.WriteLine($"{label,-22}{calls / (double)Steps,10:F1}{totalMs * 1000 / calls,9:F1}{a / (double)calls,15:F1}{b / (double)calls,14:F1}"
                + $"{c / (double)calls,16:F1}{dd / (double)calls,12:F1}");
        }

        void TimeSteps(string what)
        {
            Step();
            backend.Sync();
            (long l0, long u0, long r0, long s0) = DriverCounters.Snapshot();
            Stopwatch clock = Stopwatch.StartNew();
            for (int i = 0; i < Steps; i++) Step();
            backend.Sync();
            double us = clock.Elapsed.TotalMilliseconds * 1000 / Steps;
            (long l1, long u1, long r1, long s1) = DriverCounters.Snapshot();
            output.WriteLine($"step {what,-32}: {us,9:F1} us; per step {(l1 - l0) / (double)Steps:F0} launches, "
                + $"{(u1 - u0) / (double)Steps:F1} uploads, {(r1 - r0) / (double)Steps:F1} readbacks, {(s1 - s0) / (double)Steps:F1} stream waits");
        }
        model.UseStepGraph = true;
        Step();   // the segments' eager warm-up
        Step();   // the capture
        TimeSteps("from captured graphs");
        model.UseStepGraph = false;

        // A long run on a fresh state from the prefill, as a reply decodes: warm-up, capture and the re-captures as the caches grow.
        foreach (bool graph in (bool[])[false, true])
        {
            model.UseStepGraph = graph;
            using Qwen4DecodeState fresh = model.NewState();
            model.Advance(fresh, prompt, null);
            backend.Sync();
            long recapturesBefore = model.StepGraphStats.Recaptures;
            Stopwatch run = Stopwatch.StartNew();
            for (int i = 0; i < LongRun; i++)
            {
                float[] hidden = model.Advance(fresh, [rng.Next(model.Config.VocabSize)], null);
                model.Project(hidden.AsSpan(hidden.Length - d, d).ToArray(), 1);
            }
            backend.Sync();
            output.WriteLine($"{LongRun}-step run from the prefill, {(graph ? "graphs" : "eager")}: {run.Elapsed.TotalMilliseconds * 1000 / LongRun,9:F1} us/step"
                + (graph ? $"; re-captures {model.StepGraphStats.Recaptures - recapturesBefore}; {model.StepGraphStats}" : ""));
        }
        model.UseStepGraph = false;
        foreach (bool syncEach in (bool[])[false, true])
        {
            DriverCounters.SyncAfterLaunch = syncEach;
            try
            {
                Step();
                backend.Sync();
                (long l0, long u0, long r0, long s0) = DriverCounters.Snapshot();
                Stopwatch clock = Stopwatch.StartNew();
                for (int i = 0; i < Steps; i++) Step();
                backend.Sync();
                double us = clock.Elapsed.TotalMilliseconds * 1000 / Steps;
                (long l1, long u1, long r1, long s1) = DriverCounters.Snapshot();
                output.WriteLine($"step {(syncEach ? "with a wait after every launch" : "unprofiled"),-32}: {us,9:F1} us; per step {(l1 - l0) / (double)Steps:F0} launches, "
                    + $"{(u1 - u0) / (double)Steps:F1} uploads, {(r1 - r0) / (double)Steps:F1} readbacks, {(s1 - s0) / (double)Steps:F1} stream waits");
            }
            finally
            {
                DriverCounters.SyncAfterLaunch = false;
            }
        }
    }
}
