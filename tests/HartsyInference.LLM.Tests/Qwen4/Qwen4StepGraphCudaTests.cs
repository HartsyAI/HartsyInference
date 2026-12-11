using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The captured decode step against the eager one at the real shapes (<see cref="Qwen4RealShapeModel"/>, three Gated DeltaNet layers and
/// one attention layer, the file's weight types, experts resident): the same weights and prompt give the same hidden rows bit for bit, step by
/// step, because the graph replays the eager step's kernels; across the selection budget the steps fall back to eager and still agree.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4StepGraphCudaTests
{
    [CudaFact]
    public void GraphSteps_MatchEagerSteps_BitForBit() => AssertGraphMatchesEager(budget: 0, prompt: 12, steps: 10, expectReplays: true);

    // Budget 16 with groups of 4: from position 20 on the attention selects on the host, so the graph stops and the step runs eagerly.
    [CudaFact]
    public void GraphSteps_AcrossTheBudget_MatchEagerSteps() => AssertGraphMatchesEager(budget: 16, prompt: 10, steps: 16, expectReplays: true);

    // The n-gram layer at layer 1, as in the real model: on the device it joins the captured step, so one graph covers every layer.
    [CudaFact]
    public void GraphSteps_WithTheNgramLayerOnTheDevice_MatchEagerSteps_BitForBit() =>
        AssertGraphMatchesEager(budget: 0, prompt: 12, steps: 10, expectReplays: true, pleLayer: 1);

    // A prompt whose middle rows share positions, as an image's do: its text steps then rotate behind their row index (PositionDelta).
    // The captured steps must give the eager steps' bits, and the device route must agree with the host-position route those steps took
    // before (a step whose caller spells out its positions still takes it); only the decode attention kernel differs between the two.
    [CudaFact]
    public void GraphSteps_AfterAnImageOffset_MatchEagerSteps_AndTheHostPositionRoute()
    {
        bool[] layers = [true, true, true, false];
        const int prompt = 12, steps = 8;
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        using Qwen4Model host = Qwen4RealShapeModel.Build(backend, layers, fileTypes: true);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(6);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        // Rows 3..8 take one position (a 6-patch image collapsed to one step), so the text after it runs 5 positions behind its row.
        int[] Positions(int count)
        {
            int[] p = new int[3 * count];
            for (int t = 0; t < count; t++)
            {
                int pos = t < 3 ? t : t <= 8 ? 3 : t - 5;
                p[t] = p[count + t] = p[2 * count + t] = pos;
            }
            return p;
        }
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState(), sh = host.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null, positions: Positions(prompt)),
            graphed.Advance(sg, ids[..prompt], null, positions: Positions(prompt)));
        host.Advance(sh, ids[..prompt], null, positions: Positions(prompt));
        int d = eager.Config.HiddenSize;
        float worst = 0;
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
            float[] reference = host.Advance(sh, [ids[t]], null, positions: [t - 5, t - 5, t - 5]);
            for (int c = 0; c < d; c++) worst = MathF.Max(worst, MathF.Abs(want[c] - reference[c]));
        }
        Assert.True(graphed.StepGraphReplays > 0, "no step replayed from a graph");
        Assert.Equal(0, graphed.StepGraphStats.PositionOffsetSteps);
        Assert.True(host.StepGraphStats.PositionOffsetSteps == 0 && eager.StepGraphStats.EagerSteps >= steps, "the routes were not the ones compared");
        // The attention kernels agree within 2e-5 per output (Qwen4DeviceDecodeAttentionCudaTests); four layers deep, 1e-4.
        Assert.True(worst <= 1e-4f, $"the device route differs from the host-position route by {worst}");
    }

    private static void AssertGraphMatchesEager(int budget, int prompt, int steps, bool expectReplays, int pleLayer = -1)
    {
        bool[] layers = [true, true, true, false];
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, layers, budget: budget, fileTypes: true, pleLayer: pleLayer);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, layers, budget: budget, fileTypes: true, pleLayer: pleLayer);
        eager.UseStepGraph = false;
        graphed.UseStepGraph = true;
        Random rng = new(4);
        int[] ids = new int[prompt + steps];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(eager.Config.VocabSize);
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        Assert.Equal(eager.Advance(se, ids[..prompt], null), graphed.Advance(sg, ids[..prompt], null));
        for (int t = prompt; t < ids.Length; t++)
        {
            float[] want = eager.Advance(se, [ids[t]], null), got = graphed.Advance(sg, [ids[t]], null);
            Assert.True(want.AsSpan().SequenceEqual(got), $"step at position {t} differs between the graph and the eager step");
        }
        if (expectReplays) Assert.True(graphed.StepGraphReplays > 0, "no step replayed from a graph");
        if (pleLayer >= 0)
        {
            Assert.True(graphed.DeviceNgramSteps > 0 && eager.DeviceNgramSteps > 0, "the n-gram layer did not run on the device");
            Assert.True(graphed.StepGraphStats.GraphSteps > 0, "no step ran wholly from graphs");
        }
    }
}
