using System.Diagnostics;
using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Prefill and decode speed of a real-shape Qwen4 trunk (<see cref="Qwen4RealShapeModel"/> at the GGUF file's weight types, real
/// attention, indexer and Gated DeltaNet shapes, four experts) at several context lengths on one CUDA device, as the generation loop runs
/// it: a prefill of the context, then single-token steps each followed by lm_head over the last row. Prints prompt tokens per second and
/// decode tokens per second per context; with <c>diagnostics.stageProfile</c> on, the stage table of the prefill and of the decode steps.
/// Opt-in (<c>HARTSY_QWEN4_LONG_BENCH=1</c>); <c>HARTSY_QWEN4_LONG_CONTEXTS</c> lists the contexts (default 2048,8192,32768),
/// <c>HARTSY_QWEN4_LONG_LAYERS</c> the layer count in the real 3:1 pattern (default 8), <c>HARTSY_QWEN4_LONG_STEPS</c> the decode
/// steps timed (default 32). Prints only.</summary>
[Trait("Category", "GpuBenchmark")]
public sealed class Qwen4LongContextCudaBenchmark(ITestOutputHelper output)
{
    [Fact]
    public void PrefillAndDecode_AtContextLengths()
    {
        if (Environment.GetEnvironmentVariable("HARTSY_QWEN4_LONG_BENCH") != "1") return;
        int[] contexts = (Environment.GetEnvironmentVariable("HARTSY_QWEN4_LONG_CONTEXTS") ?? "2048,8192,32768")
            .Split(',', StringSplitOptions.RemoveEmptyEntries).Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        int layerCount = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_QWEN4_LONG_LAYERS"), NumberStyles.Integer, CultureInfo.InvariantCulture, out int l) ? l : 8;
        int steps = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_QWEN4_LONG_STEPS"), NumberStyles.Integer, CultureInfo.InvariantCulture, out int s) ? s : 32;
        bool[] layers = new bool[layerCount];
        for (int i = 0; i < layers.Length; i++) layers[i] = i % 4 != 3;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true, reservedContext: contexts.Max() + steps + 8);
        int d = model.Config.HiddenSize;
        output.WriteLine($"{layerCount} layers ({layers.Count(x => x)} Gated DeltaNet, {layers.Count(x => !x)} attention), budget "
            + $"{model.Config.IndexerBudget}, {backend.Device}");
        Random rng = new(5);
        bool profile = StageProfiler.Enabled;
        if (profile) StageProfiler.Counters = DriverCounters.Snapshot;
        try
        {
            foreach (int context in contexts)
            {
                int[] prompt = new int[context];
                for (int i = 0; i < prompt.Length; i++) prompt[i] = rng.Next(model.Config.VocabSize);
                using Qwen4DecodeState st = model.NewState();
                StageProfiler.Reset();
                backend.Sync();
                Stopwatch prefill = Stopwatch.StartNew();
                float[] hidden = model.Advance(st, prompt, null);
                model.Project(hidden.AsSpan(hidden.Length - d, d).ToArray(), 1);
                backend.Sync();
                double prefillMs = prefill.Elapsed.TotalMilliseconds;
                if (profile) output.WriteLine($"prefill {context} stages:\n{StageProfiler.Report()}");
                // Two steps settle the step graph (its warm-up and capture) before the timed ones.
                for (int i = 0; i < 2; i++) Step(model, st, rng, d);
                StageProfiler.Reset();
                backend.Sync();
                Stopwatch decode = Stopwatch.StartNew();
                for (int i = 0; i < steps; i++) Step(model, st, rng, d);
                backend.Sync();
                double decodeMs = decode.Elapsed.TotalMilliseconds / steps;
                if (profile) output.WriteLine($"decode at {context} stages ({steps} steps):\n{StageProfiler.Report()}");
                output.WriteLine($"context {context,6}: prefill (with the lm_head) {prefillMs,9:F0} ms = {context * 1000.0 / prefillMs,8:F0} tok/s; decode "
                    + $"{decodeMs,7:F2} ms/token = {1000.0 / decodeMs,6:F1} tok/s; {model.StepGraphStats}");
            }
        }
        finally
        {
            StageProfiler.Counters = null;
        }
    }

    private static void Step(Qwen4Model model, Qwen4DecodeState st, Random rng, int d)
    {
        float[] hidden = model.Advance(st, [rng.Next(model.Config.VocabSize)], null);
        model.Project(hidden.AsSpan(hidden.Length - d, d).ToArray(), 1);
    }
}
