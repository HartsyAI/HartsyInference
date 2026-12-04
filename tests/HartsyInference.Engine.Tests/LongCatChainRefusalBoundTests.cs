using HartsyInference.Core.Backends;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines.LongCat;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The refusal of a 1.6 (mixed, uncached) chain's later run, at the 4090's figures: 22,099 MiB free and 6,387 MiB of shared weights still to
/// place before segment 0. With 14 rows per token the 832x480 later run (39,000 tokens) is refused 184 MiB short, as the 4090 printed; with the F16
/// self-attention's 12 rows it passes. The 12-row bound still covers what was measured, and a real shortfall is still refused.</summary>
public sealed class LongCatChainRefusalBoundTests
{
    private const long Mb = 1L << 20;
    private const long Free4090 = 22_099 * Mb, Shared16 = 6_387 * Mb;

    private static LongCatConfig Config() => new() { HiddenSize = 4096, Depth = 48, PatchSize = (1, 2, 2) };

    /// <summary>The later-run figures of a 1.6 chain at a size, from the production helper.</summary>
    private static LongCatRecipeSupport.LongCatLaterRunFigures Figures(int width, int height, int totalFrames, bool f16) =>
        LongCatRecipeSupport.LaterRunFigures(mixed: true, LongCatAvatarChainPlan.For(24, totalFrames), height / 8, width / 8, Config(), width, height,
            distilled: true, DeviceType.Cuda, f16);

    private static long Bound(LongCatRecipeSupport.LongCatLaterRunFigures figures) =>
        LongCatRecipeSupport.ActivationBudget(figures.Tokens, 4096, 11008, figures.MeasuredPeak, figures.WholeRows);

    [Theory]
    [InlineData(133)]
    [InlineData(241)]
    public void The832x480LaterRunIsTheSame39000TokensForTwoAndThreeSegments(int totalFrames)
    {
        Assert.Equal(39_000, Figures(832, 480, totalFrames, f16: true).Tokens);
    }

    [Fact]
    public void TheFourteenRowBoundReproducesThe4090Refusal()
    {
        LongCatRecipeSupport.LongCatLaterRunFigures figures = Figures(832, 480, 133, f16: false);
        Assert.Equal(LongCatRecipeSupport.WholeRowsPerToken, figures.WholeRows);
        long bound = Bound(figures);
        Assert.Equal(15_896.0, Math.Ceiling(bound / (double)Mb));
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            LongCatRecipeSupport.RequireRoom(Free4090, Shared16, bound, 0, "The chain's later run"));
        Assert.Contains("15896 MiB of activation headroom and 6387 MiB of shared weights to place, but only 22099 MiB is free: 184 MiB short",
            error.Message);
        Assert.Contains("Lower the resolution or the chain length.", error.Message);
    }

    [Fact]
    public void TheF16AttentionBoundLetsThe4090ChainRunWithAboutOneGiBSpare()
    {
        LongCatRecipeSupport.LongCatLaterRunFigures figures = Figures(832, 480, 241, f16: true);
        Assert.Equal(LongCatRecipeSupport.WholeRowsPerTokenF16Attention, figures.WholeRows);
        long bound = Bound(figures);
        LongCatRecipeSupport.RequireRoom(Free4090, Shared16, bound, 0, "The chain's later run");
        Assert.InRange((Free4090 - Shared16 - bound) / (double)Mb, 1_000.0, 1_100.0);
    }

    [Fact]
    public void TheF16AttentionBoundCoversWhatWasMeasured()
    {
        long bound = Bound(Figures(832, 480, 133, f16: true));
        // Derived, not measured: the 4090's single 93-frame clip took about 12,170 MiB above the shared weights at 37,440 tokens (its peak and the
        // free memory before it come from different runs); at 1,560 more tokens and about 0.18 MiB a token that is about 12,450 MiB.
        Assert.True(bound >= 12_450 * Mb + LongCatRecipeSupport.SafetyBytes, $"bound {bound / Mb} MiB");
        // The 3060 harness at 39,000 tokens with the F16 self-attention: a forward's pool reserved peak of 7,200 MiB plus 956 MiB held outside the
        // pool. The whole bound covers both with the streamed window (three INT8 blocks, about 940 MiB) and the safety margin.
        Assert.True(bound >= (7_200 + 956 + 940) * Mb + LongCatRecipeSupport.SafetyBytes, $"bound {bound / Mb} MiB");
    }

    [Theory]
    [InlineData(14_500)] // a 16 GB card after the CUDA context and the desktop
    [InlineData(18_000)]
    public void ARealShortfallIsStillRefusedWithF16Attention(long freeMib)
    {
        long bound = Bound(Figures(832, 480, 133, f16: true));
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            LongCatRecipeSupport.RequireRoom(freeMib * Mb, Shared16, bound, 0, "The chain's later run"));
        Assert.Contains("MiB short. Lower the resolution or the chain length.", error.Message);
    }

    [Fact]
    public void A720pChainIsStillRefusedOnA24GbCardWithF16Attention()
    {
        long bound = Bound(Figures(1280, 720, 133, f16: true));
        Assert.Throws<InvalidOperationException>(() => LongCatRecipeSupport.RequireRoom(23_200 * Mb, Shared16, bound, 0, "The chain's later run"));
    }

    [Fact]
    public void OnlyAnUncachedRunWithF16AttentionCountsTwelveRows()
    {
        LongCatAvatarChainPlan plan = LongCatAvatarChainPlan.For(24, 241);
        Assert.Equal(LongCatRecipeSupport.WholeRowsPerToken, Figures(832, 480, 241, f16: false).WholeRows);
        Assert.Equal(LongCatRecipeSupport.WholeRowsPerToken,
            LongCatRecipeSupport.LaterRunFigures(mixed: false, plan, 60, 104, Config(), 832, 480, distilled: true, DeviceType.Cuda, f16Attention: true)
                .WholeRows);
        // The prefix sizing of every scope keeps the default.
        Assert.Equal(LongCatRecipeSupport.ActivationHeadroomBytes(39_000, 4096, 11008, LongCatRecipeSupport.WholeRowsPerToken),
            LongCatRecipeSupport.ActivationHeadroomBytes(39_000, 4096, 11008));
    }

    [Fact]
    public void ALaterScopeThatRefusesItselfKeepsTheDefaultRows()
    {
        LongCatRecipeSupport.LongCatLaterRunFigures figures = Figures(832, 480, 133, f16: true);
        // Several speakers give the later scope staged bytes, and it refuses on 14 rows; the chain's bound must not pass what it would refuse.
        Assert.Equal(LongCatRecipeSupport.WholeRowsPerToken, LongCatRecipeSupport.ChainRefusalRows(figures, laterScopeRefuses: true));
        Assert.Equal(LongCatRecipeSupport.WholeRowsPerTokenF16Attention, LongCatRecipeSupport.ChainRefusalRows(figures, laterScopeRefuses: false));
    }

    [Fact]
    public void TheBeforeSegmentZeroCheckCountsTheRowsItIsGiven()
    {
        using LongCatTransformer dit = new(Config());
        LongCatParts parts = new(dit, 4, 48, false, null!, null!, null!, null!);
        LongCatRoomCheckTests.OrderRecorder backend = LongCatRoomCheckTests.OrderRecorder.Create();
        long twelve = LongCatRecipeSupport.LaterRunHeadroom(parts, 39_000, wholeRows: LongCatRecipeSupport.WholeRowsPerTokenF16Attention);
        // Free memory between the 12-row and the 14-row bounds: the first passes and the second is refused.
        backend.FreeBytes = twelve + 100 * Mb;
        LongCatRecipeSupport.RequireChainRoom(backend.Backend, parts, 39_000, 0, wholeRows: LongCatRecipeSupport.WholeRowsPerTokenF16Attention);
        Assert.Throws<InvalidOperationException>(() => LongCatRecipeSupport.RequireChainRoom(backend.Backend, parts, 39_000, 0));
    }
}
