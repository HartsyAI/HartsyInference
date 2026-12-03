using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The host-copy cap a streamed LongCat denoise asks for (<see cref="LongCatRecipeSupport.StreamedCopyBytes"/>): what host memory leaves
/// beside the reserve, at most the streamed set and its 1/32 slack, and nothing when the host does not report its memory.</summary>
public sealed class LongCatStreamedCopyTests
{
    private const long Mb = 1L << 20;
    private const long Reserve = LongCatRecipeSupport.HostReserveBytes;

    /// <summary>The 1.6 INT8 release streams 48 blocks, 15,042 MB a forward.</summary>
    private const long Streamed = 15_042 * Mb;

    [Fact]
    public void AHostWithRoomCopiesTheWholeSetWithItsSlack()
    {
        long copies = LongCatRecipeSupport.StreamedCopyBytes(Streamed, availableBytes: 40_000 * Mb, Reserve);

        Assert.Equal(Streamed + Streamed / 32, copies);
    }

    [Fact]
    public void AShortHostCopiesWhatItHasBesideTheReserve()
    {
        long available = 13_000 * Mb;

        long copies = LongCatRecipeSupport.StreamedCopyBytes(Streamed, available, Reserve);

        Assert.Equal(available - Reserve, copies);
        Assert.True(copies < Streamed);
    }

    [Fact]
    public void AHostUnderTheReserveCopiesNothing()
    {
        Assert.Equal(0, LongCatRecipeSupport.StreamedCopyBytes(Streamed, availableBytes: Reserve - 1, Reserve));
        Assert.Equal(0, LongCatRecipeSupport.StreamedCopyBytes(Streamed, availableBytes: 1_000 * Mb, Reserve));
    }

    [Fact]
    public void UnknownHostMemoryOrNothingStreamedCopiesNothing()
    {
        Assert.Equal(0, LongCatRecipeSupport.StreamedCopyBytes(Streamed, availableBytes: null, Reserve));
        Assert.Equal(0, LongCatRecipeSupport.StreamedCopyBytes(0, availableBytes: 40_000 * Mb, Reserve));
    }

    [Fact]
    public void ANegativeStreamedSizeIsRefused() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => LongCatRecipeSupport.StreamedCopyBytes(-1, 40_000 * Mb, Reserve));
}
