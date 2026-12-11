using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Per-architecture sampling defaults on the text path: the Qwen4-35B-A3B model card's thinking and non-thinking settings fill what a request
/// leaves unset, and a value the request sets always wins.</summary>
public sealed class TextSamplingDefaultsTests
{
    private static TextRequest Request(bool? thinking = null, double? temperature = null, double? topP = null, int? topK = null, double? minP = null,
        double? repetition = null, bool greedy = false) => new()
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }],
        EnableThinking = thinking,
        Temperature = temperature,
        TopP = topP,
        TopK = topK,
        MinP = minP,
        RepetitionPenalty = repetition,
        Greedy = greedy,
    };

    /// <summary>The GGUF architecture key (a by-path file of any name reports it from its header) and the Hugging Face model_type.</summary>
    public static TheoryData<string> Qwen4Keys => new() { SsmLanguageModel.Qwen4GgufArchitecture, Qwen4TextModel.ModelType };

    [Theory]
    [MemberData(nameof(Qwen4Keys))]
    public void Qwen4_Thinking_TakesTheCardsThinkingSettings(string architecture)
    {
        SamplingOptions s = TextService.BuildSampling(Request(thinking: true), architecture);

        Assert.Equal(1.0f, s.Temperature);
        Assert.Equal(0.95f, s.TopP);
        Assert.Equal(20, s.TopK);
        Assert.Equal(0f, s.MinP);
        Assert.Equal(1.0f, s.RepetitionPenalty);
        Assert.False(s.Greedy);
    }

    [Theory]
    [MemberData(nameof(Qwen4Keys))]
    public void Qwen4_NonThinking_TakesTheCardsNonThinkingSettings(string architecture)
    {
        SamplingOptions s = TextService.BuildSampling(Request(thinking: false), architecture);

        Assert.Equal(0.7f, s.Temperature);
        Assert.Equal(0.8f, s.TopP);
        Assert.Equal(20, s.TopK);
        Assert.Equal(0f, s.MinP);
        Assert.Equal(1.0f, s.RepetitionPenalty);
    }

    [Theory]
    [MemberData(nameof(Qwen4Keys))]
    public void Qwen4_UnsetThinking_ThinksByDefault_AsTheReferenceEncoderDoes(string architecture)
    {
        // encoding_qwen4.py maps (enable_thinking None, reasoning_effort None) to "high".
        SamplingOptions s = TextService.BuildSampling(Request(thinking: null), architecture);
        Assert.Equal((1.0f, 0.95f, 20), (s.Temperature, s.TopP, s.TopK));
        Assert.True(TextSamplingDefaults.IsThinking(Request(), architecture));
        Assert.True(TextSamplingDefaults.WithDefaultThinking(Request(), architecture).EnableThinking);
    }

    [Theory]
    [MemberData(nameof(Qwen4Keys))]
    public void Qwen4_ExplicitOff_StillWins_AndAnEffortKeepsItsOwnSwitchUnset(string architecture)
    {
        Assert.False(TextSamplingDefaults.WithDefaultThinking(Request(thinking: false), architecture).EnableThinking);
        TextRequest effort = Request() with { ReasoningEffort = 50 };
        Assert.Null(TextSamplingDefaults.WithDefaultThinking(effort, architecture).EnableThinking);
        Assert.True(TextSamplingDefaults.IsThinking(effort, architecture));
    }

    [Fact]
    public void OtherFamilies_KeepAnUnsetSwitchOff()
    {
        Assert.False(TextSamplingDefaults.IsThinking(Request(), "llama"));
        Assert.False(TextSamplingDefaults.IsThinking(Request(), null));
        Assert.Null(TextSamplingDefaults.WithDefaultThinking(Request(), "llama").EnableThinking);
    }

    [Theory]
    [MemberData(nameof(Qwen4Keys))]
    public void Qwen4_ExplicitValuesWin_EvenWhenTheyEqualTheOtherModesDefault(string architecture)
    {
        // 0.7 / 0.95 are the generic defaults and the other mode's values; set explicitly they must not be replaced.
        SamplingOptions thinking = TextService.BuildSampling(Request(thinking: true, temperature: 0.7, topP: 0.8, topK: 5, minP: 0.1, repetition: 1.2), architecture);
        Assert.Equal(0.7f, thinking.Temperature);
        Assert.Equal(0.8f, thinking.TopP);
        Assert.Equal(5, thinking.TopK);
        Assert.Equal(0.1f, thinking.MinP);
        Assert.Equal(1.2f, thinking.RepetitionPenalty);

        SamplingOptions plain = TextService.BuildSampling(Request(thinking: false, temperature: 1.0, topP: 0.95), architecture);
        Assert.Equal(1.0f, plain.Temperature);
        Assert.Equal(0.95f, plain.TopP);
        Assert.Equal(20, plain.TopK);   // still unset, so the mode's default
    }

    [Theory]
    [MemberData(nameof(Qwen4Keys))]
    public void Qwen4_ZeroTemperatureAndGreedyStayGreedy(string architecture)
    {
        Assert.True(TextService.BuildSampling(Request(thinking: true, temperature: 0), architecture).Greedy);
        Assert.True(TextService.BuildSampling(Request(thinking: true, greedy: true), architecture).Greedy);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("llama")]
    [InlineData("qwen3")]
    public void OtherArchitectures_KeepTheGenericDefaults(string? architecture)
    {
        foreach (bool thinking in new[] { true, false })
        {
            SamplingOptions s = TextService.BuildSampling(Request(thinking: thinking), architecture);

            Assert.Equal(0.7f, s.Temperature);
            Assert.Equal(0.95f, s.TopP);
            Assert.Equal(0, s.TopK);
            Assert.Equal(0f, s.MinP);
            Assert.Equal(1.0f, s.RepetitionPenalty);
        }
    }

    [Fact]
    public void BuildRequest_CarriesTheResolvedSampling()
    {
        GenerationRequest gen = TextService.BuildRequest(Request(thinking: true), rawCompletion: false, tokenizer: null!, architecture: SsmLanguageModel.Qwen4GgufArchitecture);

        Assert.Equal(1.0f, gen.Sampling.Temperature);
        Assert.Equal(20, gen.Sampling.TopK);
    }
}
