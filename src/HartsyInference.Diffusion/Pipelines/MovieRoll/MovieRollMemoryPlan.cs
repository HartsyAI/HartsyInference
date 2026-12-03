namespace HartsyInference.Diffusion.Pipelines.MovieRoll;

/// <summary>The device memory a MovieRoll run needs beside its DiT blocks, as a function of the clip: the headroom the block streamer keeps free while it
/// sizes the resident prefix. A flat margin (the 6 GiB this pipeline used to pass) covers a short clip at 480x272 but not a long or wide one: the KV
/// cache is F32 and holds about 1.4 GB per latent frame at 480p for every block that keeps its whole history, and for the others the sink chunk and the
/// last encoded chunk, so the cache alone reaches 14 GB at the model's default 864x480 and 81 frames, past what a 24 GB card has left beside a resident DiT.
///
/// <para>The headroom is the larger of <see cref="FloorBytes"/> and the estimate (the window's activations, the cache at its largest, the one-layer
/// concatenation the cache and the attention make, and a safety margin). The floor keeps every clip the flat margin already covered on the plan it had.</para></summary>
internal static class MovieRollMemoryPlan
{
    /// <summary>The margin the pipeline used before the estimate: HunyuanVideo's, measured to hold the 17-frame 480x272 clip. It stays the least headroom.</summary>
    internal const long FloorBytes = 6L << 30;

    /// <summary>Slack on top of the terms: the allocator pool's rounding and the transients the per-token figure does not name.</summary>
    internal const long SafetyBytes = 1L << 30;

    private const long BytesPerElement = sizeof(float);

    /// <summary>F32 elements one token holds at once in a block's forward, beyond the cache: the residual, norm, joined Q, K and V and the attention output
    /// (14 × hidden, the figure LongCat's estimate uses for the same block layout), and the FFN's intermediate and its activation (2 × the MLP width; the
    /// first 4090 run's refused allocation was one such buffer, 253 MB for 8,100 tokens).</summary>
    internal const int ResidualElementsPerHidden = 14;

    /// <summary>What a run needs and what the headroom is.</summary>
    /// <param name="PeakWindowFrames">The most latent frames the queue holds in one forward.</param>
    /// <param name="PeakCachedFrames">The most latent frames the cache holds for a block that keeps its whole history.</param>
    /// <param name="ActivationBytes">The window's activations at <paramref name="PeakWindowFrames"/>.</param>
    /// <param name="KvBytes">The cache at its largest, every block.</param>
    /// <param name="ConcatBytes">The one-layer transient: the cache's re-concatenation and the attention's history-plus-window K and V.</param>
    /// <param name="HeadroomBytes">The bytes the streamer keeps free.</param>
    internal readonly record struct Estimate(int PeakWindowFrames, int PeakCachedFrames, long ActivationBytes, long KvBytes, long ConcatBytes, long HeadroomBytes);

    /// <summary>Estimates the run <paramref name="options"/> describes on a latent grid of <paramref name="latentHeight"/> × <paramref name="latentWidth"/>
    /// tokens per frame, with <paramref name="windowChunks"/> chunks in the queue.</summary>
    internal static Estimate Plan(MovieRollSamplerOptions options, int windowChunks, int blocks, int latentHeight, int latentWidth, int hidden, int mlpDim)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (windowChunks <= 0) throw new ArgumentOutOfRangeException(nameof(windowChunks));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));

        long tokensPerFrame = (long)latentHeight * latentWidth;
        int tail = options.TailChunkFrames == 0 ? options.ChunkFrames : options.TailChunkFrames;
        int rounds = options.NumChunks + windowChunks;
        int[] sizes = new int[rounds];
        for (int round = 0; round < rounds; round++)
            sizes[round] = round == 0 && options.FirstChunkFrames > 0 ? options.FirstChunkFrames : round < options.NumChunks ? options.ChunkFrames : tail;

        // The queue holds up to windowChunks consecutive chunks; the widest span is the window one forward sees.
        int peakWindow = 0;
        for (int end = 0; end < rounds; end++)
        {
            int sum = 0;
            for (int i = Math.Max(0, end - windowChunks + 1); i <= end; i++) sum += sizes[i];
            peakWindow = Math.Max(peakWindow, sum);
        }

        // Every real chunk but the last is encoded into the cache (the last is only emitted). A recompute rebuilds the cache once it holds
        // KvRecomputeThreshold chunks, so a whole-history block holds at most that many chunks.
        int encoded = Math.Max(0, options.NumChunks - 1);
        int kept = options.KvRecomputeEnabled ? Math.Min(encoded, options.KvRecomputeThreshold) : encoded;
        int peakCached = 0;
        for (int i = 0; i < kept; i++) peakCached += sizes[i];
        // A sink-recent block holds the sink chunk and the last encoded chunk.
        int sinkRecent = kept == 0 ? 0 : sizes[0] + (kept > 1 ? sizes[kept - 1] : 0);

        int fullHistory = Math.Clamp(options.FullHistoryBlocks, 0, blocks);
        long frameLayerBytes = tokensPerFrame * hidden * 2 * BytesPerElement;
        long kv = ((long)fullHistory * peakCached + (long)(blocks - fullHistory) * sinkRecent) * frameLayerBytes;
        long concat = (peakCached + peakWindow) * frameLayerBytes;
        long activations = peakWindow * tokensPerFrame * (ResidualElementsPerHidden * (long)hidden + 2L * mlpDim) * BytesPerElement;
        long headroom = Math.Max(FloorBytes, SafetyBytes + activations + kv + concat);
        return new Estimate(peakWindow, peakCached, activations, kv, concat, headroom);
    }
}
