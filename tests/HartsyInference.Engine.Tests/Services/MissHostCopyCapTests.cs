using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The automatic miss host-copy cap: the expert bytes the cache's budget does not hold, plus a sixteenth, bounded by the host's spare RAM.
/// The image tower recomputes it when its reservation lowers the budget and when it releases the reservation.</summary>
public sealed class MissHostCopyCapTests
{
    private const long Gib = 1L << 30;

    [Fact]
    public void AllExpertsFitTheBudget_NoCopiesAreAllowed()
    {
        Assert.Equal(0, CudaMoeOffload.AutoHostCopyCap(10 * Gib, 10 * Gib, 100 * Gib));
    }

    [Fact]
    public void BytesPastTheBudget_GetOneSixteenthMore()
    {
        Assert.Equal(4 * Gib + Gib / 4, CudaMoeOffload.AutoHostCopyCap(16 * Gib, 12 * Gib, 100 * Gib));
    }

    [Fact]
    public void TheCapIsBoundedByTheSpareHostRam()
    {
        // Twelve GiB past the budget would want 12.75 GiB of copies; the host has six GiB spare past its reserve.
        Assert.Equal(6 * Gib, CudaMoeOffload.AutoHostCopyCap(16 * Gib, 4 * Gib, 6 * Gib));
    }

    [Fact]
    public void NoSpareHostRam_NoCopies()
    {
        Assert.Equal(0, CudaMoeOffload.AutoHostCopyCap(16 * Gib, 12 * Gib, 0));
        Assert.Equal(0, CudaMoeOffload.AutoHostCopyCap(16 * Gib, 12 * Gib, -Gib));
    }

    /// <summary>A reservation lowers the budget, so the cap rises with the bytes the budget no longer holds; the release restores the lower cap.
    /// </summary>
    [Fact]
    public void ALoweredBudget_RaisesTheCap_AndTheRestoredBudgetLowersItAgain()
    {
        long expertBytes = 16 * Gib;
        long spare = 100 * Gib;
        long before = CudaMoeOffload.AutoHostCopyCap(expertBytes, 12 * Gib, spare);
        long reserved = CudaMoeOffload.AutoHostCopyCap(expertBytes, 11 * Gib, spare);

        Assert.Equal(4 * Gib + Gib / 4, before);
        Assert.Equal(5 * Gib + 5 * Gib / 16, reserved);
        Assert.Equal(before, CudaMoeOffload.AutoHostCopyCap(expertBytes, 12 * Gib, spare));
    }

    /// <summary>The spare counts the copies a cap change drops, so it reads the same whether or not they are allocated yet.</summary>
    [Fact]
    public void TheSpareCountsTheCopiesAChangeDrops()
    {
        // Nine GiB available with three GiB pinned reads the same as twelve GiB available with none: four GiB is spare past the reserve.
        Assert.Equal(4 * Gib, CudaMoeOffload.SpareHostBytes(9 * Gib, 3 * Gib));
        Assert.Equal(CudaMoeOffload.SpareHostBytes(12 * Gib, 0), CudaMoeOffload.SpareHostBytes(9 * Gib, 3 * Gib));
    }

    [Fact]
    public void TheSpareIsNeverNegative()
    {
        Assert.Equal(0, CudaMoeOffload.SpareHostBytes(6 * Gib, 0));
        Assert.Equal(Gib, CudaMoeOffload.SpareHostBytes(6 * Gib, 3 * Gib));
    }

    /// <summary>Without the held copies the spare here is one GiB, so the cap is one GiB; counting them gives four GiB.</summary>
    [Fact]
    public void TheCapUsesTheSpareThatCountsTheCopies()
    {
        Assert.Equal(4 * Gib, CudaMoeOffload.AutoHostCopyCap(16 * Gib, 12 * Gib, CudaMoeOffload.SpareHostBytes(9 * Gib, 3 * Gib)));
    }
}
