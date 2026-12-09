using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>Microseconds per single-token MoE call under an attached expert offload at the Qwen4-35B-A3B layer shape (256 experts, top 8,
/// Q4_K gate/up, Q5_K down, Q8_0 shared): the cache holds experts 0 to 247, the router is forced to experts 0 to 7 (all cached) or 0 to 6
/// and 250 (one miss, run on the CPU), and admission is off so the case stays put. The fused offload stage against the offload loop. One
/// input, so the eight experts' weights may sit in L2. A measurement, not a gate.</summary>
[Trait("Category", "GpuBenchmark")]
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4MoeOffloadBenchTests(ITestOutputHelper output)
{
    private const int Hidden = 2048, Experts = 256, TopK = 8, Inter = 512, SharedInter = 512, Cached = 248;
    private const int Warmup = 100, Calls = 1000;

    [Theory]
    [InlineData("all cached", new[] { 0, 1, 2, 3, 4, 5, 6, 7 }, 16, true)]
    [InlineData("one miss, uploaded for the call", new[] { 0, 1, 2, 3, 4, 5, 6, 250 }, 16, true)]
    [InlineData("one miss, on the CPU", new[] { 0, 1, 2, 3, 4, 5, 6, 250 }, 16, false)]
    [InlineData("one miss, loop streaming it", new[] { 0, 1, 2, 3, 4, 5, 6, 250 }, 1, true)]
    public void SingleTokenMoe_UnderOffload_MicrosecondsPerCall(string name, int[] picks, int streamRows, bool streamMisses)
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure}); benchmark did not run."); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, TopK, Inter, SharedInter, DType.Q4_K, DType.Q5_K, DType.Q8_0, patterns: 16, seed: 7);
        using Tensor x = Qwen4MoeLayerFixture.Input(1, Hidden, 11);
        MoeFusedOffloadTests.ForceRoute(layer.Weights[Qwen4MoeLayerFixture.Prefix + ".mlp.gate.weight"], x, picks);
        MoeFeedForward block = new(layer.Config, Hidden, lowVram: false);
        block.LoadWeights(layer.Weights, Qwen4MoeLayerFixture.Prefix);
        cuda.PreloadWeights(block.EnumerateDenseWeights());
        List<Tensor> experts = [.. block.EnumerateExpertWeights()];
        long expertBytes = experts.Take(3).Sum(static t => Tensor.ComputeByteSize(t.Shape, t.DType));
        CudaExpertCache cache = new(cuda, Cached * expertBytes);
        if (cuda.StreamingCache is CudaStreamingWeightCache streaming) streaming.ExcludeFromAutoPromotion(experts);
        MoeExpertOffload? offload = null;
        PackedExpertHostRunner runner = new(Hidden, Inter, key => offload!.Resolve(key));
        offload = new MoeExpertOffload(cache, runner, new DecayedLfuHysteresisPolicy(CudaMoeOffload.ScoreDecayPerAccess, CudaMoeOffload.VictimHysteresis))
        {
            AdmitMinScore = double.MaxValue,
            StreamRowThreshold = streamRows,
        };
        try
        {
            block.AttachOffload(offload, 0);
            offload.Seed([(0, Experts)], Cached);
            foreach (bool fused in streamRows > 1 ? new[] { false, true } : [false])
            {
                KnobStore.Set(EngineKnobs.MoeFused, fused);
                KnobStore.Set(EngineKnobs.MoeFusedStreamMisses, streamMisses);
                long before = block.FusedOffloadCalls;
                Time($"{name}, block.Forward, {(fused ? "fused offload stage" : "offload loop")}", cuda, () => block.Forward(cuda, x, 1).Dispose());
                Assert.Equal(fused, block.FusedOffloadCalls > before);
            }
            MoeOffloadStats stats = offload.Stats;
            output.WriteLine($"{name}: {stats}");
            Assert.Equal(picks[^1] >= Cached, stats.HostRows + stats.StreamedRows > 0);
            if (picks[^1] >= Cached) TimeUpload(cuda, [.. experts.Skip(3 * picks[^1]).Take(3)]);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.MoeFused);
            KnobStore.Clear(EngineKnobs.MoeFusedStreamMisses);
            offload.Dispose();
        }
    }

    /// <summary>One expert's three projections uploaded from host memory and freed again, synchronously: the cost of bringing a miss on.</summary>
    private void TimeUpload(CudaBackend cuda, List<Tensor> expert)
    {
        Time("one expert upload + free (" + (expert.Sum(static t => Tensor.ComputeByteSize(t.Shape, t.DType)) >> 10) + " KiB)", cuda, () =>
        {
            cuda.PreloadWeights(expert);
            cuda.FreeWeights(expert);
        });
    }

    private void Time(string label, IBackend backend, Action call)
    {
        for (int i = 0; i < Warmup; i++) call();
        backend.Sync();
        Stopwatch clock = Stopwatch.StartNew();
        for (int i = 0; i < Calls; i++) call();
        backend.Sync();
        output.WriteLine($"{label}: {clock.Elapsed.TotalMicroseconds / Calls:F1} us per call");
    }
}
