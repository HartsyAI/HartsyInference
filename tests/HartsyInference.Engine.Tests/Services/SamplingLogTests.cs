using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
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

    private static TextRequest Unset(bool? thinking) => new()
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }],
        EnableThinking = thinking,
    };

    /// <summary>A request that leaves sampling unset logs the architecture's recommendation, not the nulls.</summary>
    [Theory]
    [InlineData(true, "temperature=1 top_p=0.95 top_k=20 min_p=off repetition_penalty=off seed=0")]
    [InlineData(false, "temperature=0.7 top_p=0.8 top_k=20 min_p=off repetition_penalty=off seed=0")]
    [InlineData(null, "temperature=0.7 top_p=0.8 top_k=20 min_p=off repetition_penalty=off seed=0")]
    public void Qwen4_UnsetSampling_LogsTheEffectiveValues(bool? thinking, string expected)
    {
        foreach (string architecture in new[] { SsmLanguageModel.Qwen4GgufArchitecture, Qwen4TextModel.ModelType })
            Assert.Equal(expected, TextService.DescribeSampling(TextService.BuildSampling(Unset(thinking), architecture)));
    }

    [Fact]
    public void Qwen4_SetValue_WinsInTheLog()
    {
        TextRequest request = Unset(true) with { Temperature = 0.3 };
        Assert.StartsWith("temperature=0.3 top_p=0.95", TextService.DescribeSampling(TextService.BuildSampling(request, Qwen4TextModel.ModelType)));
    }
}
