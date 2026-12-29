using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Backends.Experts;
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

/// <summary>The fused decode stage under an attached expert offload (<c>MoeFeedForward.ForwardFusedOffload</c>) against the existing offload
/// loop, at the Qwen4-35B-A3B layer widths with 32 distinct experts and the GGUF's Q4_K gate/up with Q5_K down: an all-cached call, a call
/// with one expert on the host, and a sequence whose misses are admitted and evict, where outputs, offload stats and cache stats must match
/// step by step, and a second fused run must repeat the first bit for bit.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed class MoeFusedOffloadTests(ITestOutputHelper output)
{
    private const int Hidden = 2048, Experts = 32, TopK = 8, Inter = 512, SharedInter = 512, Cached = 16;

    // The fused stage sums the shared expert first and the cached experts in slot order; the loop scatter-adds the shared expert and each
    // expert in expert order, and applies SiLU and the gate product as separate ops. Most calls agree to F32 rounding (about 2e-7 of the
    // output scale). One token of 24 layer calls differed by 3.5e-4 of the scale, consistent with a gate product on a Q8_1 rounding boundary
    // (one input value of the down projection one quantization step apart).
    private const double Tolerance = 1e-3;

    [Theory]
    [InlineData("all cached", new[] { 0, 1, 2, 3, 4, 5, 6, 7 }, 0, true)]
    [InlineData("one miss, streamed", new[] { 0, 1, 2, 3, 4, 5, 6, 20 }, 1, true)]
    [InlineData("one miss, on the CPU", new[] { 0, 1, 2, 3, 4, 5, 6, 20 }, 1, false)]
    [InlineData("three misses, streamed", new[] { 0, 1, 2, 3, 4, 20, 21, 22 }, 3, true)]
    [InlineData("three misses, on the CPU", new[] { 0, 1, 2, 3, 4, 20, 21, 22 }, 3, false)]
    public void OneToken_MatchesTheOffloadLoop(string name, int[] picks, int missRows, bool streamMisses)
    {
        if (DeviceProbe.CudaSkipReason(1) is { } skip) { output.WriteLine(skip); return; }
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, TopK, Inter, SharedInter, DType.Q4_K, DType.Q5_K, DType.Q8_0, patterns: Experts, seed: 9);
        using Tensor x = Qwen4MoeLayerFixture.Input(1, Hidden, 4);
        ForceRoute(layer.Weights[Qwen4MoeLayerFixture.Prefix + ".mlp.gate.weight"], x, picks);

        (float[] loop, MoeOffloadStats loopStats, ExpertCacheStats loopCache, long loopFused) = Run([layer], [x], fused: false, admit: true, streamMisses)[0];
        (float[] fused, MoeOffloadStats fusedStats, ExpertCacheStats fusedCache, long fusedCalls) = Run([layer], [x], fused: true, admit: true, streamMisses)[0];

        Assert.Equal(0, loopFused);
        Assert.Equal(1, fusedCalls);
        Assert.Equal(missRows, streamMisses ? fusedStats.StreamedRows : fusedStats.HostRows);
        Assert.Equal(TopK - missRows, fusedStats.ResidentRows);
        AssertSameStats(loopStats, fusedStats, streamMisses);
        Assert.Equal(loopCache, fusedCache);
        AssertClose(name, loop, fused);
    }

    [Fact]
    public void HostOnlyMissesStayOnTheCpuWithFusedStreamingEnabled()
    {
        if (DeviceProbe.CudaSkipReason(1) is { } skip) { output.WriteLine(skip); return; }
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, TopK, Inter, SharedInter,
            DType.Q4_K, DType.Q5_K, DType.Q8_0, patterns: Experts, seed: 9);
        using Tensor x = Qwen4MoeLayerFixture.Input(1, Hidden, 4);
        ForceRoute(layer.Weights[Qwen4MoeLayerFixture.Prefix + ".mlp.gate.weight"], x, [0, 1, 2, 3, 4, 20, 21, 22]);

        (float[] expected, MoeOffloadStats loop, ExpertCacheStats cache, _) =
            Run([layer], [x], fused: false, admit: true, streamMisses: true)[0];
        (float[] actual, MoeOffloadStats fused, ExpertCacheStats fusedCache, long calls) =
            Run([layer], [x], fused: true, admit: true, streamMisses: true, hostMissesOnly: true)[0];

        Assert.Equal(1, calls);
        Assert.Equal(3, fused.HostRows);
        Assert.Equal(0, fused.StreamedRows);
        Assert.Equal(TopK - 3, fused.ResidentRows);
        AssertSameStats(loop, fused, streamMisses: false);
        Assert.Equal(cache, fusedCache);
        AssertClose("host-only misses", expected, actual);
    }

    /// <summary>Twelve steps of random routing over 1, 3 and 8 tokens through two layers sharing one cache, with eager admission (every miss
    /// may displace a resident expert of the other layer), so the cache admits and evicts between layers: the fused path must leave the same
    /// cache behind as the loop, layer by layer.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Sequence_AdmissionAndEviction_MatchTheLoop_AndRepeat(bool streamMisses)
    {
        if (DeviceProbe.CudaSkipReason(1) is { } skip) { output.WriteLine(skip); return; }
        using Qwen4MoeLayerFixture first = new(Hidden, Experts, TopK, Inter, SharedInter, DType.Q4_K, DType.Q5_K, DType.Q8_0, patterns: Experts, seed: 9);
        using Qwen4MoeLayerFixture second = new(Hidden, Experts, TopK, Inter, SharedInter, DType.Q5_K, DType.Q6_K, DType.Q8_0, patterns: Experts, seed: 10);
        Qwen4MoeLayerFixture[] layers = [first, second];
        Tensor[] inputs = [.. Enumerable.Range(0, 12).Select(i => Qwen4MoeLayerFixture.Input(i % 3 == 2 ? 8 : 1 + i % 3 * 2, Hidden, 50 + i))];
        try
        {
            List<(float[] Output, MoeOffloadStats Stats, ExpertCacheStats Cache, long FusedCalls)> loop = Run(layers, inputs, fused: false, admit: false, streamMisses);
            List<(float[] Output, MoeOffloadStats Stats, ExpertCacheStats Cache, long FusedCalls)> fused = Run(layers, inputs, fused: true, admit: false, streamMisses);
            List<(float[] Output, MoeOffloadStats Stats, ExpertCacheStats Cache, long FusedCalls)> again = Run(layers, inputs, fused: true, admit: false, streamMisses);
            Assert.True(fused[^1].Cache.Evictions > 0, "The sequence must evict.");
            Assert.True(fused[^1].Stats.HostRows + fused[^1].Stats.StreamedRows > 0 && fused[^1].Stats.ResidentRows > 0,
                "The sequence must run cached experts and misses.");
            Assert.Equal(2 * inputs.Length, fused[^1].FusedCalls);
            for (int s = 0; s < fused.Count; s++)
            {
                AssertSameStats(loop[s].Stats, fused[s].Stats, streamMisses);
                Assert.Equal(loop[s].Cache, fused[s].Cache);
                AssertClose($"step {s}", loop[s].Output, fused[s].Output);
                Assert.Equal(fused[s].Output, again[s].Output);
                Assert.Equal(fused[s].Cache, again[s].Cache);
            }
            output.WriteLine($"after {inputs.Length} steps: {fused[^1].Stats}, {fused[^1].Cache}");
        }
        finally
        {
            foreach (Tensor t in inputs) t.Dispose();
        }
    }

    /// <summary>Runs each of <paramref name="inputs"/> in order through one fresh block per layer, layer 0 first, all sharing a fresh offload (a
    /// cache of <see cref="Cached"/> experts seeded evenly across the layers) on their own backend, on the fused path or the loop; after each
    /// block call, the output, offload and cache stats, and the fused calls so far.</summary>
    /// <param name="admit">The default admission (hot misses need a decayed score of 8 to displace); false admits every miss's swap.</param>
    private static List<(float[] Output, MoeOffloadStats Stats, ExpertCacheStats Cache, long FusedCalls)> Run(Qwen4MoeLayerFixture[] layers,
        Tensor[] inputs, bool fused, bool admit, bool streamMisses, bool hostMissesOnly = false)
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        MoeFeedForward[] blocks = new MoeFeedForward[layers.Length];
        for (int l = 0; l < layers.Length; l++)
        {
            blocks[l] = new(layers[l].Config, Hidden, lowVram: false) { HostExpertMissesOnly = hostMissesOnly };
            blocks[l].LoadWeights(layers[l].Weights, Qwen4MoeLayerFixture.Prefix);
            cuda.PreloadWeights(blocks[l].EnumerateDenseWeights());
        }
        List<Tensor> experts = [.. blocks.SelectMany(static b => b.EnumerateExpertWeights())];
        long expertBytes = Tensor.ComputeByteSize(experts[0].Shape, experts[0].DType) + Tensor.ComputeByteSize(experts[1].Shape, experts[1].DType)
            + Tensor.ComputeByteSize(experts[2].Shape, experts[2].DType);
        CudaExpertCache cache = new(cuda, Cached * expertBytes);
        if (cuda.StreamingCache is CudaStreamingWeightCache streaming) streaming.ExcludeFromAutoPromotion(experts);
        MoeExpertOffload? offload = null;
        PackedExpertHostRunner runner = new(Hidden, Inter, key => offload!.Resolve(key));
        offload = new MoeExpertOffload(cache, runner, new DecayedLfuHysteresisPolicy(CudaMoeOffload.ScoreDecayPerAccess, CudaMoeOffload.VictimHysteresis))
        {
            AdmitMinScore = admit ? 8.0 : 0.0,
        };
        List<(float[], MoeOffloadStats, ExpertCacheStats, long)> steps = [];
        try
        {
            for (int l = 0; l < blocks.Length; l++) blocks[l].AttachOffload(offload, l);
            offload.Seed([.. Enumerable.Range(0, blocks.Length).Select(static l => (l, Experts))], Cached / blocks.Length);
            KnobStore.Set(EngineKnobs.MoeFused, fused);
            KnobStore.Set(EngineKnobs.MoeFusedStreamMisses, streamMisses);
            foreach (Tensor x in inputs)
            {
                int tokens = (int)x.Shape[1];
                foreach (MoeFeedForward block in blocks)
                {
                    using Tensor y = block.Forward(cuda, x, tokens);
                    float[] values = y.AsReadOnlySpan<float>().ToArray();
                    steps.Add((values, offload.Stats, offload.CacheBase.Stats, blocks.Sum(static b => b.FusedOffloadCalls)));
                }
            }
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.MoeFused);
            KnobStore.Clear(EngineKnobs.MoeFusedStreamMisses);
            offload.Dispose();
        }
        return steps;
    }

    /// <summary>The loop's offload stats; a streamed miss counts as streamed where the loop computed it on the CPU.</summary>
    private static void AssertSameStats(MoeOffloadStats loop, MoeOffloadStats fused, bool streamMisses)
    {
        Assert.Equal(loop.ResidentRows, fused.ResidentRows);
        Assert.Equal(loop.Admitted, fused.Admitted);
        Assert.Equal(loop.HostRows + loop.StreamedRows, fused.HostRows + fused.StreamedRows);
        Assert.Equal(streamMisses ? 0 : loop.HostRows, fused.HostRows);
    }

    private void AssertClose(string name, float[] want, float[] got)
    {
        double scale = 0, worst = 0;
        foreach (float v in want) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(want[i] - got[i]));
        output.WriteLine($"{name}: max |fused - loop| = {worst:E3}, max |loop| = {scale:E3}, relative {worst / scale:E3}");
        Assert.True(scale > 0, "The loop output is all zeros.");
        Assert.True(worst <= Tolerance * scale, $"{name}: fused differs from the loop by {worst / scale:E3} of the output scale (bound {Tolerance:E1}).");
    }

    /// <summary>Rewrites the router so x[0] picks exactly <paramref name="picks"/> (logit 3, well above the rest at a fifth of their random value).</summary>
    internal static void ForceRoute(Tensor router, Tensor x, int[] picks)
    {
        int experts = (int)router.Shape[0], hidden = (int)router.Shape[1];
        Span<float> w = router.AsSpan<float>();
        ReadOnlySpan<float> x0 = x.AsReadOnlySpan<float>()[..hidden];
        double norm2 = 0;
        foreach (float v in x0) norm2 += (double)v * v;
        for (int e = 0; e < experts; e++)
        {
            Span<float> row = w.Slice(e * hidden, hidden);
            if (Array.IndexOf(picks, e) >= 0)
            {
                for (int i = 0; i < hidden; i++) row[i] = (float)(3.0 * x0[i] / norm2);
            }
            else
            {
                for (int i = 0; i < hidden; i++) row[i] *= 0.2f;
            }
        }
    }
}
