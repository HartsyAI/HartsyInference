using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The attention layer's device KV cache at the real head shapes (16 query and 2 key/value heads of 256, <see cref="Qwen4RealShapeModel"/>)
/// on CUDA: a prefill followed by one-token steps gives every row the full prefill gives, within 1e-3 of the largest hidden value, both while
/// every key is visible (the decode reads the cache directly) and across the selection budget (the indexer takes the waiting rows once and
/// selects from then on). A fresh state after a run reproduces the run.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4AttentionDeviceCacheCudaTests
{
    private const float Tolerance = 1e-3f;

    // The step-graph cases run the file's Q8_0 matrices (the fused MoE stage needs them), where a decode GEMV rounds its activation to
    // Q8_1 and the prefill GEMM does not: the bound of the packed-Q8 cached decode (Qwen4PackedQ8Tests).
    private const float PackedTolerance = 2e-2f;

    [CudaFact]
    public void Decode_BelowTheBudget_MatchesTheFullPrefill() => AssertDecodeMatchesPrefill(budget: 4096, prefill: 12, total: 24);

    // Budget 16 with groups of 4: a query from position 20 on selects, so the steps cross the budget part-way.
    [CudaFact]
    public void Decode_AcrossTheBudget_MatchesTheFullPrefill() => AssertDecodeMatchesPrefill(budget: 16, prefill: 10, total: 30);

    // The same steps from captured graphs: the layers of the attention stage replay until the budget, then run eagerly.
    [CudaFact]
    public void Decode_AcrossTheBudget_FromStepGraphs_MatchesTheFullPrefill() =>
        AssertDecodeMatchesPrefill(budget: 16, prefill: 10, total: 30, stepGraph: true);

    [CudaFact]
    public void Decode_BelowTheBudget_FromStepGraphs_MatchesTheFullPrefill() =>
        AssertDecodeMatchesPrefill(budget: 4096, prefill: 12, total: 24, stepGraph: true);

    /// <summary>A prefill that crosses the budget in one call: the indexer goes live on an empty cache and selects for every row.</summary>
    [CudaFact]
    public void Decode_AfterAPrefillThatCrossesTheBudget_MatchesTheFullPrefill() => AssertDecodeMatchesPrefill(budget: 8, prefill: 20, total: 28);

    /// <summary>A cache preallocated for the context (<see cref="Qwen4Model.ReservedContextTokens"/>) gives the same rows as one grown by doubling.</summary>
    [CudaFact]
    public void Decode_WithAReservedContext_MatchesTheFullPrefill() => AssertDecodeMatchesPrefill(budget: 16, prefill: 10, total: 30, reserved: 32);

    [CudaFact]
    public void FreshState_ReproducesTheRun()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4RealShapeModel.Build(backend, [false], budget: 16);
        int[] ids = Ids(model, 26);
        float[] first, again;
        using (Qwen4DecodeState st = model.NewState())
        {
            model.Advance(st, ids[..8], null);
            first = Steps(model, st, ids, 8);
        }
        using (Qwen4DecodeState st = model.NewState())
        {
            model.Advance(st, ids[..8], null);
            again = Steps(model, st, ids, 8);
        }
        Assert.Equal(first, again);
    }

    private static void AssertDecodeMatchesPrefill(int budget, int prefill, int total, bool stepGraph = false, int reserved = 0)
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4RealShapeModel.Build(backend, [false], budget: budget, fileTypes: stepGraph);
        model.UseStepGraph = stepGraph;
        model.ReservedContextTokens = reserved;
        int[] ids = Ids(model, total);
        int d = model.Config.HiddenSize;
        float[] full = model.Hidden(ids);
        using Qwen4DecodeState st = model.NewState();
        model.Advance(st, ids[..prefill], null);
        float[] steps = Steps(model, st, ids, prefill);
        float[] want = full[(prefill * d)..];
        float scale = 0, worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(steps[i]), $"value {i} is {steps[i]}");
            scale = MathF.Max(scale, MathF.Abs(want[i]));
            worst = MathF.Max(worst, MathF.Abs(want[i] - steps[i]));
        }
        float tolerance = stepGraph ? PackedTolerance : Tolerance;
        Assert.True(worst <= tolerance * scale, $"worst |diff| {worst:G4} over max |hidden| {scale:G4} exceeds {tolerance:G2} relative.");
        if (stepGraph) Assert.True(model.StepGraphReplays > 0, "no step replayed from a graph");
    }

    private static float[] Steps(Qwen4Model model, Qwen4DecodeState st, int[] ids, int from)
    {
        int d = model.Config.HiddenSize;
        float[] rows = new float[(ids.Length - from) * d];
        for (int t = from; t < ids.Length; t++) model.Advance(st, [ids[t]], null).CopyTo(rows, (t - from) * d);
        return rows;
    }

    private static int[] Ids(Qwen4Model model, int count)
    {
        Random rng = new(9);
        int[] ids = new int[count];
        for (int i = 0; i < count; i++) ids[i] = rng.Next(model.Config.VocabSize);
        return ids;
    }
}
