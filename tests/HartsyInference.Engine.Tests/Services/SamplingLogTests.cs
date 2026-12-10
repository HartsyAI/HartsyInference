using HartsyInference.Engine.Services;
using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The per-request sampling log line names the values the sampler uses, with disabled filters written as off.</summary>
public sealed class SamplingLogTests
{
    [Fact]
    public void Describe_NamesEveryValue_AndOffForDisabledFilters()
    {
        SamplingOptions s = new() { Temperature = 0.6f, TopP = 0.95f, TopK = 20, Seed = 7 };
        Assert.Equal("temperature=0.6 top_p=0.95 top_k=20 min_p=off repetition_penalty=off seed=7", TextService.DescribeSampling(s));
    }

    [Fact]
    public void Describe_Greedy_SaysSo() => Assert.Equal("greedy", TextService.DescribeSampling(SamplingOptions.GreedyPreset));
}
