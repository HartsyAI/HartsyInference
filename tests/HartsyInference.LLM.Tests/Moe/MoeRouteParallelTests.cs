using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The host router scores a prefill's rows in parallel (<see cref="MoeFeedForward.Route"/> from 64 rows): its expert lists must be
/// the row-by-row loop's exactly, tokens in row order, ties included.</summary>
public sealed class MoeRouteParallelTests
{
    [Theory]
    [InlineData(MoeScoring.Softmax, true)]
    [InlineData(MoeScoring.Sigmoid, false)]
    public void ParallelRows_GiveTheRowLoopsLists(MoeScoring scoring, bool renormalize)
    {
        const int experts = 32, topK = 8, rows = 200, chunk = 50;
        MoeFeedForward block = new(new MoeConfig
        {
            NumExperts = experts,
            NumExpertsPerTok = topK,
            MoeIntermediateSize = 64,
            Scoring = scoring,
            NormTopKProb = renormalize,
            GatedRoutedExperts = true,
            Activation = ActivationKind.Silu,
        }, 64, lowVram: false);
        Random rng = new(3);
        float[] logits = new float[rows * experts];
        for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rng.NextDouble() * 4 - 2);
        // Exact ties across the top-8 boundary on some rows.
        for (int t = 0; t < rows; t += 7)
            for (int i = 0; i < 12; i++) logits[t * experts + i] = 1.5f;

        (List<int>[] tokens, List<float>[] weights) all = Lists(experts);
        block.Route(logits, rows, experts, topK, all.tokens, all.weights);

        // The same rows through the row loop, in chunks below the parallel threshold, renumbered to their place in the batch.
        (List<int>[] tokens, List<float>[] weights) loop = Lists(experts);
        for (int at = 0; at < rows; at += chunk)
        {
            (List<int>[] tokens, List<float>[] weights) part = Lists(experts);
            block.Route(logits[(at * experts)..((at + chunk) * experts)], chunk, experts, topK, part.tokens, part.weights);
            for (int e = 0; e < experts; e++)
            {
                loop.tokens[e].AddRange(part.tokens[e].Select(t => t + at));
                loop.weights[e].AddRange(part.weights[e]);
            }
        }
        for (int e = 0; e < experts; e++)
        {
            Assert.Equal(loop.tokens[e], all.tokens[e]);
            Assert.Equal(loop.weights[e], all.weights[e]);
        }
    }

    private static (List<int>[] Tokens, List<float>[] Weights) Lists(int experts)
    {
        List<int>[] tokens = new List<int>[experts];
        List<float>[] weights = new List<float>[experts];
        for (int e = 0; e < experts; e++)
        {
            tokens[e] = [];
            weights[e] = [];
        }
        return (tokens, weights);
    }
}
