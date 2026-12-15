using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Generation;
using Xunit;

namespace HartsyInference.LLM.Tests.Generation;

/// <summary>A reply limit is checked against the context window and cut to what fits after the prompt, so nothing is reserved past it.</summary>
public sealed class ReplyBudgetTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(int.MinValue)]
    public void BelowOne_IsRefusedByName(int maxTokens) =>
        Assert.Contains($"max_tokens must be at least 1; got {maxTokens}", Assert.Throws<HartsyInferenceException>(() => ReplyBudget.Fit(maxTokens, 10, 4096)).Message);

    [Theory]
    [InlineData(4097)]
    [InlineData(int.MaxValue)]
    public void OverTheWindow_IsRefusedNamingIt(int maxTokens) =>
        Assert.Contains("context window of 4,096 tokens", Assert.Throws<HartsyInferenceException>(() => ReplyBudget.Fit(maxTokens, 10, 4096)).Message);

    [Theory]
    [InlineData(100, 10, 4096, 100)]
    [InlineData(4096, 10, 4096, 4086)]
    [InlineData(4000, 4095, 4096, 1)]
    [InlineData(int.MaxValue - 1, 5, int.MaxValue, int.MaxValue - 5)]
    public void InRange_IsCutToWhatFitsAfterThePrompt(int maxTokens, int prompt, int window, int expected) =>
        Assert.Equal(expected, ReplyBudget.Fit(maxTokens, prompt, window));

    [Fact]
    public void APromptThatFillsTheWindow_IsRefused() =>
        Assert.Contains("no room is left for a reply", Assert.Throws<HartsyInferenceException>(() => ReplyBudget.Fit(10, 4096, 4096)).Message);
}
