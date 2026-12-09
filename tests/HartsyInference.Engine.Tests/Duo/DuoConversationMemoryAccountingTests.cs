using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>What the conversation memory plan counts on the Realization's device, at the sizes of the box run that failed (G1, 2026-12-09, main
/// 29eed06c7: int8 causal Realization at 320x384, window 51, 2 steps, beside a Q4_K Intent split 40,24 on the 4090 and 3060). The plan accepted
/// that run ("needs 8.36 GB, 9.22 GB available"), and the Intent's forward then ran out of memory at chunk 3 ("requested=500.0 MB, free=508.4 MB"):
/// the history only reaches its full size once the window is full, and the Realization leaves more on its device between phases than the plan
/// counted. These tests check the accounting from the run's logged figures, with no GPU.</summary>
public sealed class DuoConversationMemoryAccountingTests
{
    /// <summary>The released model's history row: 50 layers of F32 keys and values over 56 heads of 128.</summary>
    private static long History(int rows) => DuoRunInput.HistoryBytes(rows, new MiniMaxH3Config());

    /// <summary>The Realization's device as the G1 log gave it after the Intent's weights, KV and still were placed: 9.22 GB available before the
    /// history is allocated, the recogniser's 0.29 GB outside it, the Intent holding 14.89 GB on the 4090. A block needs the history and 2.26 GB
    /// beside it (denoise peak 8.36 against history 6.10 GB).</summary>
    private static DuoDeviceNeed G1(int historyRows) => new("NVIDIA GeForce RTX 4090", 9_220_000_000, 14_890_000_000,
        History(historyRows) + 2_260_000_000, History(historyRows))
    {
        Kind = DeviceKind.Cuda(1),
        RecognizerBytes = 290_000_000,
    };

    /// <summary>The window-51 run's history (ref 120 + shared 33 + 3 blocks of 658 rows = 2127 rows) is the logged 6.10 GB, and the old plan accepted
    /// it: the history beside the forward's 1 GiB fit, and so did the Realization block's own peak. The plan now counts what the Realization leaves
    /// between phases and the Intent's dequantized weight too, and refuses with its figures; a two-block window (1469 rows, the history the old
    /// window 51 held before PR #1666) fits.</summary>
    [Fact]
    public void TheG1Run_IsRefusedAtOpenAtWindow51AndFitsAtWindow34()
    {
        DuoDeviceNeed window51 = G1(2127);
        Assert.Equal("6.10", Gb(window51.HistoryBytes)[..4]);
        Assert.Equal("8.36", Gb(window51.RealizationBytes)[..4]);
        // What the plan used to check: the history beside a GiB of forward, and the block's peak. Both passed at G1.
        Assert.True(window51.HistoryBytes + DuoConversationMemoryPlan.IntentActivationBytes <= window51.AvailableBytes);
        Assert.True(window51.Fits);

        string why = Assert.IsType<string>(new DuoConversationMemoryPlan(window51, [window51]).Refusal());
        Assert.Contains("once the window is full the history takes 6.10 GB", why, StringComparison.Ordinal);
        Assert.Contains("the Realization leaves about 3.00 GB", why, StringComparison.Ordinal);
        Assert.Contains("the forward needs about 1.60 GB (1.07 GB of activations and a 0.52 GB dequantized weight)", why, StringComparison.Ordinal);
        Assert.Contains("9.22 GB is available with the speech recogniser holding 0.29 GB", why, StringComparison.Ordinal);
        Assert.Equal(window51.HistoryBytes + DuoConversationMemoryPlan.RealizationResidualBytes + DuoConversationMemoryPlan.IntentForwardBytes,
            DuoConversationMemoryPlan.BetweenPhasesBytes(window51));

        DuoDeviceNeed window34 = G1(1469);
        Assert.Equal("4.21", Gb(window34.HistoryBytes)[..4]);
        Assert.True(DuoConversationMemoryPlan.MinimumAvailableBytes(window34) <= window34.AvailableBytes);
        Assert.Null(new DuoConversationMemoryPlan(window34, [window34]).Refusal());
    }

    /// <summary>An Intent listed on other devices only is not held to the between-phases need on the Realization's device: its forward does not run
    /// there, so only the Realization's own peak counts. A plan that lists no Intent yet (made before it loads) counts it as there.</summary>
    [Fact]
    public void TheForwardAndTheResidual_AreOnlyCountedWhereTheIntentSits()
    {
        DuoDeviceNeed alone = G1(2127) with { IntentBytes = 0 };
        DuoDeviceNeed elsewhere = new("NVIDIA GeForce RTX 3060", 9_000_000_000, 8_000_000_000, 0, 0) { Kind = DeviceKind.Cuda(0) };
        Assert.True(alone.Fits);
        DuoConversationMemoryPlan apart = new(alone, [elsewhere]);
        Assert.False(apart.IntentOnRealizationDevice);
        Assert.Null(apart.Refusal());

        DuoConversationMemoryPlan unlisted = new(alone, []);
        Assert.True(unlisted.IntentOnRealizationDevice);
        // An Intent backend on the Realization's device counts however little it measured there, so a zero share cannot skip the checks.
        DuoDeviceNeed zero = new("NVIDIA GeForce RTX 4090", 9_000_000_000, 0, 0, 0) { Kind = DeviceKind.Cuda(1) };
        DuoConversationMemoryPlan measuredZero = new(alone, [zero]);
        Assert.True(measuredZero.IntentOnRealizationDevice);
        Assert.Contains("between its phases", Assert.IsType<string>(measuredZero.Refusal()), StringComparison.Ordinal);
        Assert.Contains("between its phases", Assert.IsType<string>(unlisted.Refusal()), StringComparison.Ordinal);
    }

    /// <summary>The check before each Intent forward uses the device's own figures: after block 2 of the G1 run the 4090 had 508 MB available with the
    /// window full, under the 1.60 GB the forward needs, so the pull is refused with the figures instead of running out of memory; before that,
    /// with the history still to grow, the same shortfall is seen one block early.</summary>
    [Fact]
    public void BeforeTheIntentsForward_TheDevicesOwnFiguresDecide()
    {
        DuoDeviceNeed capacity = G1(2127);
        DuoConversationMemoryPlan plan = new(capacity, [capacity]);

        // After block 2: the window is full, 508.4 MB available (G1's "free=508.4 MB" after the pool trim).
        DuoDeviceNeed full = capacity with { AvailableBytes = 508_400_000, HeldHistoryBytes = History(2127) };
        string why = Assert.IsType<string>(plan.RefusalBeforeIntentForward(full));
        Assert.Equal("The Duo Intent's next forward would not fit NVIDIA GeForce RTX 4090 beside the Realization: 0.51 GB is available now, the "
            + "history holds 6.10 GB of its 6.10 GB and grows by 0.00 GB more before its window is full, and the forward needs about 1.60 GB. Lower "
            + "the history window or the resolution, or put fewer Intent layers on this device.", why);

        // After block 1: 1469 rows held, 658 more to come (1.89 GB) beside the forward's 1.60 GB: 2.4 GB available is not enough.
        DuoDeviceNeed growing = capacity with { AvailableBytes = 2_400_000_000, HeldHistoryBytes = History(1469) };
        Assert.Contains("grows by 1.89 GB more", Assert.IsType<string>(plan.RefusalBeforeIntentForward(growing)), StringComparison.Ordinal);
        Assert.Null(plan.RefusalBeforeIntentForward(growing with { AvailableBytes = 3_600_000_000 }));
        Assert.Null(plan.RefusalBeforeIntentForward(full with { AvailableBytes = 1_700_000_000 }));
        // A device that reports no figure is not checked.
        Assert.Null(plan.RefusalBeforeIntentForward(full with { AvailableBytes = -1 }));
    }

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");
}
