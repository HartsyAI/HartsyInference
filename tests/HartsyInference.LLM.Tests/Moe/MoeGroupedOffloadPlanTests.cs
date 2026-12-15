using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The grouped offload path plans from the dispatch offsets (<see cref="MoeFeedForward.ExpertMajorIds"/>); the host-routed offload
/// loop plans from its per-expert token lists. Both must hand <c>ExpertScheduler.Plan</c> the same ids, so the plan, pins, admissions and
/// stats follow: checked over routed batches with empty experts, one busy expert and every expert used.</summary>
public sealed class MoeGroupedOffloadPlanTests
{
    [Theory]
    [InlineData(17, 3)]
    [InlineData(300, 5)]
    [InlineData(2048, 11)]
    public void OffsetsIds_AreTheLoopsIds(int rows, int seed)
    {
        const int experts = 32, topK = 8;
        MoeFeedForward block = new(new MoeConfig
        {
            NumExperts = experts,
            NumExpertsPerTok = topK,
            MoeIntermediateSize = 64,
            Scoring = MoeScoring.Softmax,
            NormTopKProb = true,
            GatedRoutedExperts = true,
            Activation = ActivationKind.Silu,
        }, 64, lowVram: false);
        Random rng = new(seed);
        float[] logits = new float[rows * experts];
        for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rng.NextDouble() * 4 - 2);
        // Experts 3 and 9 never win; expert 0 wins every row.
        for (int t = 0; t < rows; t++)
        {
            logits[t * experts] = 10f;
            logits[t * experts + 3] = logits[t * experts + 9] = -10f;
        }
        List<int>[] tokens = new List<int>[experts];
        List<float>[] weights = new List<float>[experts];
        for (int e = 0; e < experts; e++)
        {
            tokens[e] = [];
            weights[e] = [];
        }
        block.Route(logits, rows, experts, topK, tokens, weights);

        // The loop's ids: each expert repeated once per routed token, in expert order.
        int[] loopIds = [.. Enumerable.Range(0, experts).SelectMany(e => Enumerable.Repeat(e, tokens[e].Count))];
        // The dispatch offsets of the same routing (MoeBuildDispatch's counts, prefix-summed).
        int[] offsets = new int[experts + 1];
        for (int e = 0; e < experts; e++) offsets[e + 1] = offsets[e] + tokens[e].Count;
        int[] ids = new int[offsets[experts] + 5];
        Array.Fill(ids, -1);
        MoeFeedForward.ExpertMajorIds(offsets, ids);

        Assert.Equal(rows * topK, offsets[experts]);
        Assert.Equal(loopIds, ids[..offsets[experts]]);
        Assert.All(ids[offsets[experts]..], id => Assert.Equal(-1, id));
        Assert.Empty(tokens[3]);
        Assert.Equal(rows, tokens[0].Count);
    }
}
