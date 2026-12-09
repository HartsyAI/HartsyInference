using HartsyInference.Core.Backends;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The conversation's bounds and its memory plan's refusals, checked without a model: the Intent context and new-token limits, turn length
/// and text size, and an Intent device left without room for its own forward.</summary>
public sealed class DuoConversationLimitsTests
{
    [Fact]
    public void RequestBounds_AreRefusedByName()
    {
        DuoConversationRequest ok = new()
        {
            Model = new ModelSpec { Requested = "duo-v1-causal", Modality = Modality.Video },
            Portrait = new ImageData { Rgb = new byte[12], Width = 2, Height = 2 }, Description = "x",
        };
        Assert.Null(ok.Refusal());
        Assert.Equal(4096, ok.MaxIntentTokens);
        Assert.Contains($"64 to {DuoConversationRequest.MaxIntentTokensLimit}", (ok with { MaxIntentTokens = 262_144 }).Refusal(),
            StringComparison.Ordinal);
        Assert.Contains($"1 to {DuoConversationRequest.MaxNewTokensLimit}", (ok with { MaxNewTokens = 5000 }).Refusal(), StringComparison.Ordinal);
    }

    [Fact]
    public void TurnBounds_AreRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => DuoUserTurn.FromText(0, "hi", 1e9));
        Assert.Contains("at most", Assert.Throws<ArgumentException>(() =>
            DuoUserTurn.FromText(0, new string('a', DuoUserTurn.MaxTextCharacters + 1))).Message, StringComparison.Ordinal);
        Assert.Contains("at most", Assert.Throws<ArgumentException>(() =>
            DuoUserTurn.FromSpeech(0, new float[(int)(DuoUserTurn.MaxSeconds * 16_000) + 1])).Message, StringComparison.Ordinal);
    }

    /// <summary>The second card holding the Intent's later layers and head is refused at open when the Intent leaves it under one forward's room;
    /// the Realization device is refused when the history and one Intent forward do not fit beside each other.</summary>
    [Fact]
    public void Plan_RefusesAnIntentDeviceWithoutRoom()
    {
        const long Gib = 1L << 30;
        DuoDeviceNeed realization = new("RTX 4090", 6 * Gib, 19 * Gib, 4 * Gib, 2 * Gib) { Kind = DeviceKind.Cuda(0) };
        DuoDeviceNeed second = new("RTX 3060", Gib / 4, 10 * Gib, 0, 0) { Kind = DeviceKind.Cuda(1) };
        string? why = new DuoConversationMemoryPlan(realization, [realization, second]).Refusal();
        Assert.Contains("does not fit RTX 3060", why, StringComparison.Ordinal);
        Assert.Contains("lower MaxIntentTokens", why, StringComparison.Ordinal);

        Assert.Null(new DuoConversationMemoryPlan(realization, [realization, second with { AvailableBytes = 2 * Gib }]).Refusal());
        string? tight = new DuoConversationMemoryPlan(realization with { AvailableBytes = 2 * Gib + (Gib / 2) }, [realization]).Refusal();
        Assert.Contains("beside the Realization between its phases", tight, StringComparison.Ordinal);
    }
}
