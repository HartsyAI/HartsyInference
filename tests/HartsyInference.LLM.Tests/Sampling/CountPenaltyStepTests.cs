using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>Presence and frequency penalties against values worked by hand from llama.cpp's <c>llama_sampler_penalties_apply</c>
/// (<c>logit /= or *= repeat</c> per distinct token, then <c>logit -= count * frequency + presence</c>), window included.</summary>
public sealed class CountPenaltyStepTests
{
    [Fact]
    public void ATokenLosesCountTimesFrequencyPlusPresence_OnceAndWhateverItsSign()
    {
        float[] logits = [2.0f, 1.0f, 0.0f, -1.0f, 3.0f];
        new CountPenaltyStep(presence: 0.5f, frequency: 0.25f).Apply(logits, [0, 0, 1, 3, 4]);

        // token 0 seen twice: 2 - (2 * 0.25 + 0.5); token 1 once: 1 - 0.75; token 3 once and negative: -1 - 0.75; token 4 once: 3 - 0.75.
        Assert.Equal([1.0f, 0.25f, 0.0f, -1.75f, 2.25f], logits);
    }

    [Fact]
    public void OnlyTheWindowCounts()
    {
        float[] logits = [2.0f, 1.0f, 0.0f, -1.0f, 3.0f];
        new CountPenaltyStep(presence: 0.5f, frequency: 0.25f, lastN: 2).Apply(logits, [0, 0, 1, 4]);

        Assert.Equal([2.0f, 0.25f, 0.0f, -1.0f, 2.25f], logits);
    }

    [Fact]
    public void AWindowOfZeroAndAnEmptyHistoryChangeNothing()
    {
        float[] logits = [2.0f, 1.0f];
        new CountPenaltyStep(0.5f, 0.25f, lastN: 0).Apply(logits, [0, 1]);
        new CountPenaltyStep(0.5f, 0.25f).Apply(logits, []);
        Assert.Equal([2.0f, 1.0f], logits);
    }

    [Fact]
    public void CountsDoNotCarryOverToTheNextCall()
    {
        CountPenaltyStep step = new(presence: 1.0f, frequency: 0.0f);
        float[] first = [5.0f, 5.0f];
        step.Apply(first, [0, 0]);
        float[] second = [5.0f, 5.0f];
        step.Apply(second, [1]);

        Assert.Equal([4.0f, 5.0f], first);
        Assert.Equal([5.0f, 4.0f], second);
    }

    [Fact]
    public void ARepetitionPenaltyIsAppliedFirst_ThenTheSubtraction_OverOneWindow()
    {
        SamplingOptions options = new() { Greedy = true, RepetitionPenalty = 2.0f, PresencePenalty = 0.5f, FrequencyPenalty = 0.25f };
        float[] logits = [4.0f, -2.0f, 1.0f];
        SamplerChain.FromOptions(options).Next(logits, [0, 0, 1]);

        // token 0 (twice): 4 / 2 = 2, then 2 - (2 * 0.25 + 0.5) = 1; token 1 (once): -2 * 2 = -4, then -4 - 0.75 = -4.75; token 2 is untouched.
        Assert.Equal([1.0f, -4.75f, 1.0f], logits);
    }

    [Fact]
    public void TheWindowAlsoLimitsTheRepetitionPenalty()
    {
        float[] logits = [4.0f, 4.0f];
        SamplerChain.FromOptions(new SamplingOptions { Greedy = true, RepetitionPenalty = 2.0f, PenaltyLastN = 1 }).Next(logits, [0, 1]);
        Assert.Equal([4.0f, 2.0f], logits);

        float[] off = [4.0f, 4.0f];
        SamplerChain.FromOptions(new SamplingOptions { Greedy = true, RepetitionPenalty = 2.0f, PenaltyLastN = 0 }).Next(off, [0, 1]);
        Assert.Equal([4.0f, 4.0f], off);
    }

    [Fact]
    public void WithBothPenaltiesAtZeroTheChainIsTheRepetitionOnlyChain()
    {
        float[] withFields = [4.0f, -2.0f, 1.0f];
        float[] before = [4.0f, -2.0f, 1.0f];
        SamplerChain.FromOptions(new SamplingOptions { Greedy = true, RepetitionPenalty = 1.3f, PresencePenalty = 0f,
            FrequencyPenalty = 0f }).Next(withFields, [0, 1, 1]);
        SamplerChain.FromSteps([new RepetitionPenaltyStep(1.3f)], greedy: true, seed: 0).Next(before, [0, 1, 1]);
        Assert.Equal(before, withFields);
    }

    [Fact]
    public void APenaltyCanChangeTheGreedyPick()
    {
        float[] logits = [1.0f, 0.9f];
        int pick = SamplerChain.FromOptions(new SamplingOptions { Greedy = true, PresencePenalty = 0.5f }).Next(logits, [0]);
        Assert.Equal(1, pick);
    }

    [Theory]
    [InlineData(0f, 0f, -1, 1f, false)]
    [InlineData(0.1f, 0f, -1, 1f, true)]
    [InlineData(0f, -0.1f, -1, 1f, true)]
    [InlineData(0f, 0f, 64, 1f, false)]
    [InlineData(0f, 0f, 64, 1.1f, true)]
    [InlineData(0f, 0f, -1, 1.1f, false)]
    public void TheDeviceGraphsAreLeftOnlyWhenAPenaltyNeedsTheHostHistory(float presence, float frequency, int lastN, float repetition, bool expected)
    {
        SamplingOptions options = new() { PresencePenalty = presence, FrequencyPenalty = frequency, PenaltyLastN = lastN,
            RepetitionPenalty = repetition };
        Assert.Equal(expected, options.HasHostPenalty);
    }
}
