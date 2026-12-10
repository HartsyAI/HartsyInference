namespace HartsyInference.Core.Memory.Vram.Streaming;

/// <summary>The device bytes of a streaming window: <c>prefetchAhead + 2</c> streamed blocks at the widest block's size. The controller
/// issues the upload of block <c>k + prefetchAhead</c> before it evicts block <c>k - 1</c> (<see cref="BlockStreamingController.BeforeBlockForward"/>),
/// so during that call the device holds <c>k - 1</c>, <c>k</c> and the <c>prefetchAhead</c> blocks ahead of <c>k</c>. The eviction frees on the
/// compute stream, and the upload's allocation is on the upload stream, so the freed bytes are not reusable for it in time. <see cref="BlockStreamingController.Prime"/>
/// uploads the first blocks right after the placement, so a caller's headroom has to include these bytes; the widest block bounds them.
/// Across passes the bound holds for passes that start at block 0 and run in order, where the controller evicts the previous pass's tail. A
/// pass that skips a block (WanAnimate2's <c>UncondSkipBlockIndex</c>) or runs only a range of blocks is not covered.</summary>
public static class StreamingWindow
{
    /// <summary>The window's bytes for <paramref name="denoiser"/> at <paramref name="prefetchAhead"/>, sized at its largest block.</summary>
    public static long Bytes(IStreamableDenoiser denoiser, int prefetchAhead)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(prefetchAhead);
        return (prefetchAhead + 2) * WidestBlockBytes(denoiser);
    }

    /// <summary>The estimated bytes of <paramref name="denoiser"/>'s largest block, the unit the window is counted in.</summary>
    public static long WidestBlockBytes(IStreamableDenoiser denoiser)
    {
        ArgumentNullException.ThrowIfNull(denoiser);
        long largestBlock = 0;
        for (int i = 0; i < denoiser.BlockCount; i++)
            largestBlock = Math.Max(largestBlock, denoiser.GetBlock(i).EstimatedWeightBytes);
        return largestBlock;
    }
}
