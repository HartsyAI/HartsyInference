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
public sealed class Qwen4AttentionDeviceCacheCudaTests
{
    private const float Tolerance = 1e-3f;

    [CudaFact]
    public void Decode_BelowTheBudget_MatchesTheFullPrefill() => AssertDecodeMatchesPrefill(budget: 4096, prefill: 12, total: 24);

    // Budget 16 with groups of 4: a query from position 20 on selects, so the steps cross the budget part-way.
    [CudaFact]
    public void Decode_AcrossTheBudget_MatchesTheFullPrefill() => AssertDecodeMatchesPrefill(budget: 16, prefill: 10, total: 30);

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

    private static void AssertDecodeMatchesPrefill(int budget, int prefill, int total)
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4RealShapeModel.Build(backend, [false], budget: budget);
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
        Assert.True(worst <= Tolerance * scale, $"worst |diff| {worst:G4} over max |hidden| {scale:G4} exceeds {Tolerance:G2} relative.");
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
