using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>A request's presence, frequency and window settings reach the sampler on the text and vision routes, and a value llama.cpp
/// refuses is refused by name.</summary>
public sealed class PenaltySamplingTests
{
    private static readonly TextRequest Base = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }] };

    [Fact]
    public void TheTextSamplerCarriesThePenalties_AndTheLogNamesThem()
    {
        SamplingOptions s = TextService.BuildSampling(Base with { PresencePenalty = 1.5, FrequencyPenalty = 0.25, PenaltyLastN = 64,
            Temperature = 0.7, Seed = 3 }, Qwen4TextModel.ModelType);

        Assert.Equal((1.5f, 0.25f, 64), (s.PresencePenalty, s.FrequencyPenalty, s.PenaltyLastN));
        Assert.Contains("presence_penalty=1.5 frequency_penalty=0.25 penalty_last_n=64 seed=3", TextService.DescribeSampling(s),
            StringComparison.Ordinal);
    }

    [Fact]
    public void AnUnsetRequestKeepsThePenaltiesOff()
    {
        SamplingOptions s = TextService.BuildSampling(Base, Qwen4TextModel.ModelType);

        Assert.Equal((0f, 0f, -1), (s.PresencePenalty, s.FrequencyPenalty, s.PenaltyLastN));
        Assert.False(s.HasHostPenalty);
    }

    [Fact]
    public void TheVisionRoutesCarryThePenaltiesToo()
    {
        SamplingOptions s = (SamplingOptions)typeof(TextService)
            .GetMethod("VisionSampling", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!
            .Invoke(null, [Base with { PresencePenalty = 0.5, FrequencyPenalty = 0.5 }])!;

        Assert.Equal((0.5f, 0.5f), (s.PresencePenalty, s.FrequencyPenalty));
    }

    [Fact]
    public void TheVisionSamplerKeepsATopKTheRequestSetsAndDefaultsToNone()
    {
        System.Reflection.MethodInfo vision = typeof(TextService).GetMethod("VisionSampling",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;

        Assert.Equal(40, ((SamplingOptions)vision.Invoke(null, [Base with { TopK = 40 }])!).TopK);
        Assert.Equal(0, ((SamplingOptions)vision.Invoke(null, [Base])!).TopK);
    }

    [Theory]
    [InlineData(double.NaN, 0.0)]
    [InlineData(double.PositiveInfinity, 0.0)]
    [InlineData(1e300, 0.0)]
    [InlineData(0.0, double.NegativeInfinity)]
    public void ANonFinitePenaltyIsRefusedByName(double presence, double frequency)
    {
        ArgumentException refused = Assert.Throws<ArgumentException>(() =>
            TextService.ValidatePenalties(Base with { PresencePenalty = presence, FrequencyPenalty = frequency }));
        Assert.Contains("must be a finite number", refused.Message, StringComparison.Ordinal);
        Assert.Contains(presence == 0.0 ? "frequency_penalty" : "presence_penalty", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void FinitePenaltiesPass() => TextService.ValidatePenalties(Base with { PresencePenalty = -2, FrequencyPenalty = 2 });
}
