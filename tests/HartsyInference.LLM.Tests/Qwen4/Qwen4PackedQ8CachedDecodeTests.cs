using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Moe;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The packed Q8_0 cached-vs-full checks that isolate the kernel route: <c>CudaBackend.Linear</c> takes the dp4a decode GEMV
/// (activations rounded to Q8_1) for <c>m &lt;= 8</c>, which the one-token cached step always does, while the full recompute over more
/// rows takes the general GEMM (dequantize to F16, then cuBLAS). The eight-row runs put the full recompute on the same GEMV route as the
/// decode step, where cached-vs-full must hold at 2e-3 (1e-3 plus headroom: the m = 1 decode GEMV and the m = 8 recompute GEMV are the
/// same kernel family but tile differently, and SM 8.9 measured 1.01e-3); the forty-row runs bound the route noise at 2e-2 instead.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4PackedQ8CachedDecodeTests
{
    /// <summary>The trunk's own call site with every weight resident and the experts preloaded per projection (the engine's load): every MoE
    /// layer must take the fused decode stage, and the eight one-token cached steps must match the eight-row recompute (also fused) at the
    /// same-route bound.</summary>
    [CudaFact]
    public void Cuda_PackedQ8_0_ResidentExperts_TakeTheFusedStage_CachedMatchesEightRowRecompute()
    {
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(Qwen4PackedQ8Tests.Dir, null);
        Assert.True(Qwen4PackedQ8Tests.PackMatrices(loaded) > 0, "no matrix was packed");
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        AssertFusedAndCachedMatches(LlmPlacement.Single(cuda, loaded.Config.NumLayers), loaded);
    }

    /// <summary>The engine's offloaded load on one card (dense weights resident, the routed experts governed by an attached offload): with a cache
    /// that holds every expert and with one that holds a third of each layer's, every MoE layer must take the fused offload stage, and the eight
    /// one-token cached steps must match the eight-row recompute at the same-route bound.</summary>
    [CudaTheory]
    [InlineData(1.0)]
    [InlineData(0.34)]
    public void Cuda_PackedQ8_0_ExpertOffload_TakesTheFusedOffloadStage_CachedMatchesEightRowRecompute(double cachedShare)
    {
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny")))[..8];
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(Qwen4PackedQ8Tests.Dir, null);
        Assert.True(Qwen4PackedQ8Tests.PackMatrices(loaded) > 0, "no matrix was packed");
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model q8 = Qwen4Model.FromWeights(LlmPlacement.Single(cuda, loaded.Config.NumLayers), loaded,
            new Qwen4LoadOptions { ResidentWeights = true, PreloadExperts = true, OffloadedStages = [true] });
        List<Tensor> experts = [.. q8.EnumerateExpertWeights()];
        long expertBytes = experts.Sum(static t => Tensor.ComputeByteSize(t.Shape, t.DType));
        using MoeExpertOffload offload = CudaMoeOffload.Create(cuda, (long)(expertBytes * cachedShare) + 1, q8.ExpertHiddenSize,
            q8.ExpertIntermediateSize, experts);
        IReadOnlyList<(int Layer, int ExpertCount)> layers = q8.AttachExpertOffload(offload);
        offload.Seed(layers, (int)Math.Ceiling(layers[0].ExpertCount * cachedShare));
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(q8, ids, Qwen4CachedDecodeTests.ChunksFor("one-token-at-a-time", ids.Length), tolerance: 2e-3f);
        for (int i = 0; i < q8.LayerCount; i++)
        {
            if (q8.MoeBlock(i) is not { } block) continue;
            Assert.True(block.FusedOffloadCalls > 0, $"Layer {i} never took the fused offload stage.");
        }
        MoeOffloadStats stats = offload.Stats;
        Assert.True(stats.ResidentRows > 0, "No routed pair ran from the cache.");
        if (cachedShare < 1) Assert.True(stats.HostRows + stats.StreamedRows > 0, "No routed pair missed the cache with a partial cache.");
    }

    /// <summary>The engine's split load (TextService.LoadQwen4Split): two stages, each on its own backend (two on one card here), each stage's
    /// weights resident and its experts preloaded per projection on that stage's backend. Every MoE layer must still take the fused stage.</summary>
    [CudaFact]
    public void Cuda_PackedQ8_0_TwoStageSplit_EveryLayerTakesTheFusedStage_CachedMatchesEightRowRecompute()
    {
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(Qwen4PackedQ8Tests.Dir, null);
        Assert.True(Qwen4PackedQ8Tests.PackMatrices(loaded) > 0, "no matrix was packed");
        int layers = loaded.Config.NumLayers, half = layers / 2;
        using CudaBackend first = new(0, CudaPtxDirectory.Resolve());
        using CudaBackend second = new(0, CudaPtxDirectory.Resolve());
        AssertFusedAndCachedMatches(new LlmPlacement([new LlmStage(first, 0, half), new LlmStage(second, half, layers)]), loaded);
    }

    private static void AssertFusedAndCachedMatches(LlmPlacement placement, Qwen4Weights loaded)
    {
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny")))[..8];
        using Qwen4Model q8 = Qwen4Model.FromWeights(placement, loaded, new Qwen4LoadOptions { ResidentWeights = true, PreloadExperts = true });
        int moeLayers = 0;
        for (int i = 0; i < q8.LayerCount; i++)
        {
            if (q8.MoeBlock(i) is not { } block) continue;
            moeLayers++;
            Assert.True(block.CanRunFused(q8.LayerBackend(i), 1), $"Layer {i} does not take the fused MoE decode stage.");
        }
        Assert.True(moeLayers > 0, "The tiny trunk has no MoE layer.");
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(q8, ids, Qwen4CachedDecodeTests.ChunksFor("one-token-at-a-time", ids.Length), tolerance: 2e-3f);
    }

    /// <summary>With dp4a off the decode step still takes the fused Q8_0 GEMV while the 40-row recompute dequantizes to F16 for
    /// cuBLAS, so the routes differ even without the Q8_1 activation rounding: the gap (~5e-3 measured) is route noise, bounded at
    /// 2e-2. The strict same-route check is the eight-row test below; the F32 lane proves the cache adds no error of its own.</summary>
    [CudaFact]
    public void Cuda_PackedQ8_0_CachedDecode_Dp4aOff_StaysCloseToFullRecompute()
    {
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny")));
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(Qwen4PackedQ8Tests.Dir, null);
        Assert.True(Qwen4PackedQ8Tests.PackMatrices(loaded) > 0, "no matrix was packed");
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        cuda.EnableDp4aGemv = false;
        using Qwen4Model q8 = Qwen4Model.FromWeights(cuda, loaded);
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(q8, ids, Qwen4CachedDecodeTests.ChunksFor("one-token-at-a-time", ids.Length), tolerance: 2e-2f);
    }

    /// <summary>Decisive for the route hypothesis: the full recompute over 8 rows takes the fused GEMV (m &lt;= 8), the same kernel family as the
    /// one-token decode step. Cached steps must match it at 2e-3 with dp4a on and off (SM 8.9 measured a worst of 1.01e-3: same kernel
    /// family, different tiling). If they do, the 40-row full recompute's gap is the m &gt; 8 route (dequant to F16, then cuBLAS), not the cache.</summary>
    [CudaFact]
    public void Cuda_PackedQ8_0_CachedDecode_MatchesEightRowFullRecompute_Dp4aOn()
    {
        Run8Row(true);
    }

    [CudaFact]
    public void Cuda_PackedQ8_0_CachedDecode_MatchesEightRowFullRecompute_Dp4aOff()
    {
        Run8Row(false);
    }

    private static void Run8Row(bool dp4a)
    {
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny")))[..8];
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(Qwen4PackedQ8Tests.Dir, null);
        Assert.True(Qwen4PackedQ8Tests.PackMatrices(loaded) > 0, "no matrix was packed");
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        cuda.EnableDp4aGemv = dp4a;
        using Qwen4Model q8 = Qwen4Model.FromWeights(cuda, loaded);
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(q8, ids, Qwen4CachedDecodeTests.ChunksFor("one-token-at-a-time", ids.Length), tolerance: 2e-3f);
    }
}
