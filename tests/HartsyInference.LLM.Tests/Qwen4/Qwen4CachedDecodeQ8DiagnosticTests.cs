using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Localizes the packed Q8_0 cached-vs-full gap. The cache math is dtype-independent (the F32 cached tests pass), so the
/// suspect is the quantized matmul path: <c>CudaBackend.Linear</c> takes the dp4a decode GEMV (activations rounded to Q8_1) for
/// <c>m &lt;= 8</c>, which the one-token cached step always does, while the full recompute over more rows takes the general GEMM.
/// Two checks separate the two: a per-layer report of the first layer whose residual differs, and the same comparison with dp4a off.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4CachedDecodeQ8DiagnosticTests
{


    /// <summary>Reports, for each decoder layer, the largest difference between the one-token cached step and the full recompute's
    /// residual stream at the same position, with dp4a on (as production) and off. Prints the first layer that differs.</summary>
    [CudaFact]
    public void Cuda_PackedQ8_0_PerLayerReport_DecodeStepVersusFullRecompute()
    {
        foreach (bool dp4a in new[] { true, false })
        {
            Report(dp4a);
        }
    }

    /// <summary>With dp4a off the decode step and the full recompute use the same float dequantized arithmetic, so the cache's own error
    /// must sit within the 1e-3 bound. If this passes while the dp4a-on test fails, the gap is the Q8_1 activation rounding of the decode GEMV.</summary>
    [CudaFact]
    public void Cuda_PackedQ8_0_CachedDecode_Dp4aOff_MatchesFullRecompute()
    {
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny")));
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(Qwen4PackedQ8Tests.Dir, null);
        Assert.True(Qwen4PackedQ8Tests.PackMatrices(loaded) > 0, "no matrix was packed");
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        cuda.EnableDp4aGemv = false;
        using Qwen4Model q8 = Qwen4Model.FromWeights(cuda, loaded);
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(q8, ids, Qwen4CachedDecodeTests.ChunksFor("one-token-at-a-time", ids.Length));
    }

    /// <summary>Decisive for the route hypothesis: the full recompute over 8 rows takes the fused GEMV (m <= 8), the same kernel family as the
    /// one-token decode step. Cached steps must match it at 1e-3 with dp4a on and off. If they do, the 40-row full recompute's gap is the
    /// m &gt; 8 route (dequant to F16, then cuBLAS), not the cache.</summary>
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
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(q8, ids, Qwen4CachedDecodeTests.ChunksFor("one-token-at-a-time", ids.Length));
    }

    private void Report(bool dp4a)
    {
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny")));
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(Qwen4PackedQ8Tests.Dir, null);
        Qwen4PackedQ8Tests.PackMatrices(loaded);
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        cuda.EnableDp4aGemv = dp4a;
        using Qwen4Model q8 = Qwen4Model.FromWeights(cuda, loaded);

        float[][] full = q8.Streams(ids);             // full recompute: per layer, [T, hc*hidden]
        int layers = full.Length, width = full[0].Length / ids.Length;
        double[] worst = new double[layers];
        using Qwen4DecodeState st = q8.NewState();
        List<float[]> streams = [];
        for (int t = 0; t < ids.Length; t++)
        {
            streams.Clear();
            q8.Advance(st, [ids[t]], streams);     // one decode step: streams[layer] is [1, hc*hidden]
            for (int l = 0; l < layers; l++)
            {
                for (int c = 0; c < width; c++)
                    worst[l] = Math.Max(worst[l], Math.Abs(streams[l][c] - full[l][t * width + c]));
            }
        }

        int first = Array.FindIndex(worst, w => w > 1e-3);
        Console.WriteLine($"dp4a={dp4a}: per-layer max |decode step - full recompute| over {ids.Length} positions:");
        for (int l = 0; l < layers; l++) Console.WriteLine($"  layer {l,2} ({(q8.Config.IsLinear(l) ? "GDN" : "attention")}): {worst[l]:G6}");
        Console.WriteLine(first < 0 ? "  first layer above 1e-3: none" : $"  first layer above 1e-3: {first}");
    }
}
