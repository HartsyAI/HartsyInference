using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Cached decode (one token per step) of a real-shape Qwen4 trunk on CUDA (<see cref="Qwen4RealShapeModel"/>: one Gated DeltaNet and one
/// sparse-attention layer) after a prefill of 200, 2,000 and 2,100 tokens (the last past the selection budget): the per-call time of <c>qwen4.attention</c> and <c>qwen4.delta_net</c> from
/// the stage profiler (synced around each stage), and the unprofiled step time. Opt-in (<c>HARTSY_QWEN4_LAYER_BENCH=1</c>); prints only.</summary>
[Trait("Category", "GpuBenchmark")]
public sealed class Qwen4LayerCudaBenchmark(ITestOutputHelper output)
{
    // 2,000 + 45 rows (warm-up, profiled and unprofiled steps) stay below the selection budget (2,048 tokens); 2,100 is past it.
    private const int Warmup = 5, Steps = 20;

    [Fact]
    public void CachedDecode_PerLayerTime()
    {
        if (Environment.GetEnvironmentVariable("HARTSY_QWEN4_LAYER_BENCH") != "1") return;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        bool[] layers = [true, false];
        Qwen4Config cfg = Qwen4RealShapeModel.Config(layers);
        bool fileTypes = Environment.GetEnvironmentVariable("HARTSY_QWEN4_LAYER_F32") != "1";
        using Qwen4Model model = Qwen4RealShapeModel.Build(backend, layers, fileTypes: fileTypes);
        output.WriteLine(fileTypes ? "weights: the GGUF file types (Q8_0 projections, F16 DeltaNet output)" : "weights: F32");
        Random rng = new(3);
        foreach (int context in (int[])[200, 2000, 2100])
        {
            using Qwen4DecodeState st = model.NewState();
            int[] prompt = new int[context];
            for (int i = 0; i < prompt.Length; i++) prompt[i] = rng.Next(cfg.VocabSize);
            model.Advance(st, prompt, null);
            for (int i = 0; i < Warmup; i++) model.Advance(st, [rng.Next(cfg.VocabSize)], null);
            KnobStore.Set(EngineKnobs.StageProfile, true);
            StageProfiler.Reset();
            try
            {
                for (int i = 0; i < Steps; i++) model.Advance(st, [rng.Next(cfg.VocabSize)], null);
            }
            finally
            {
                KnobStore.Set(EngineKnobs.StageProfile, false);
            }
            foreach ((string label, long calls, double totalMs) in StageProfiler.Snapshot())
                if (label is "qwen4.attention" or "qwen4.delta_net")
                    output.WriteLine($"context {context,5}: {label,-16} {totalMs * 1000 / calls,8:F1} us/call ({calls} calls, profiled)");
            backend.Sync();
            Stopwatch clock = Stopwatch.StartNew();
            for (int i = 0; i < Steps; i++) model.Advance(st, [rng.Next(cfg.VocabSize)], null);
            backend.Sync();
            output.WriteLine($"context {context,5}: step (2 layers, unprofiled) {clock.Elapsed.TotalMilliseconds * 1000 / Steps,8:F1} us");
        }
    }
}
