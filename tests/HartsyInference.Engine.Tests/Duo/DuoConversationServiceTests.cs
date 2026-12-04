using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The engine's conversation service end to end on the CPU: the planned and leased tiny Realization, the tiny Intent opened from the
/// release folder on a backend of its own, the user still encoded, a typed turn pushed and chunks pulled. The Intent's weights are random, so the
/// decisions are not checked; the chunk clock, the blocks and their outputs are.</summary>
public sealed class DuoConversationServiceTests : IDisposable
{
    private readonly DuoConversationRelease _release = new();

    public void Dispose() => _release.Dispose();

    [Fact]
    public async Task OpenPushAndPull_RunsTheWholeStack()
    {
        using InferenceEngine engine = new("cpu");
        using DuoConversationSession session = await engine.DuoConversations.OpenAsync(Request());
        session.Push(DuoUserTurn.FromText(0, "hi there"));
        List<DuoConversationChunk> chunks = [];
        for (int k = 0; k < 3 && session.Next() is { } chunk; k++)
        {
            chunks.Add(chunk);
        }

        Assert.Equal([0, 1, 2], chunks.Select(c => c.Index));
        Assert.Equal("forced_wait_forward", chunks[0].DecisionSource);
        Assert.Empty(chunks[0].Video);
        Assert.Equal(1, Assert.Single(chunks[2].Video).Block);
        Assert.NotEmpty(chunks[2].Audio);
        Assert.Equal(2, Assert.Single(session.End().Video).Block);
    }

    /// <summary>Duo v1 has no voice input: a request with a voice clip is refused by name before anything is planned or loaded.</summary>
    [Fact]
    public async Task AVoiceClip_IsRefused()
    {
        using InferenceEngine engine = new("cpu");
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.DuoConversations.OpenAsync(Request() with { Voice = new AudioClip { Data = [1, 2, 3] } }));
        Assert.Contains("Duo v1 has no voice input", error.Message, StringComparison.Ordinal);
    }

    private DuoConversationRequest Request() => new()
    {
        Model = ModelResolver.Resolve(DuoConversationRelease.Family, _release.Release, Modality.Video), Portrait = DuoConversationRelease.Portrait(),
        Description = "A tiny test assistant.", Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Steps = DuoReleaseFixture.Steps,
        MaxNewTokens = 3, MaxIntentTokens = 4096,
    };
}
