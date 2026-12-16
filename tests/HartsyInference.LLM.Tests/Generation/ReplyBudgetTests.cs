using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Generation;
using Xunit;

namespace HartsyInference.LLM.Tests.Generation;

/// <summary>A reply limit below 1 is refused; any other is cut to what the sequence holds after the prompt, so nothing is reserved past it.</summary>
public sealed class ReplyBudgetTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(int.MinValue)]
    public void BelowOne_IsRefusedByName(int maxTokens)
    {
        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(() => ReplyBudget.Fit(maxTokens, 10, 4096, 4096));
        Assert.Contains($"max_tokens must be at least 1; got {maxTokens}", refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(100, 10, 4096, 100)]
    [InlineData(4096, 10, 4096, 4086)]
    [InlineData(4097, 10, 4096, 4086)]
    [InlineData(int.MaxValue, 10, 4096, 4086)]
    [InlineData(4000, 4095, 4096, 1)]
    [InlineData(int.MaxValue - 1, 5, int.MaxValue, int.MaxValue - 5)]
    public void AnyLimit_IsCutToWhatFitsAfterThePrompt(int maxTokens, int prompt, int window, int expected) =>
        Assert.Equal(expected, ReplyBudget.Fit(maxTokens, prompt, window, window));

    [Fact]
    public void APromptThatFillsTheContext_IsRefusedNamingTheDeclaredContext()
    {
        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(() => ReplyBudget.Fit(10, 4096, 4096, 4096));
        Assert.Contains("this model's 4,096-token context", refused.Message, StringComparison.Ordinal);
    }

    /// <summary>Where the engine holds fewer tokens per sequence than the checkpoint declares (Qwen4-35B: 262,143 of 262,144), both are
    /// named.</summary>
    [Fact]
    public void AnEngineLimitUnderTheDeclaredContext_IsNamedBesideIt()
    {
        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(() => ReplyBudget.Fit(10, 262_143, 262_143, 262_144));
        Assert.Contains("262,143 tokens the engine holds for one sequence", refused.Message, StringComparison.Ordinal);
        Assert.Contains("declared context is 262,144", refused.Message, StringComparison.Ordinal);
    }
}
