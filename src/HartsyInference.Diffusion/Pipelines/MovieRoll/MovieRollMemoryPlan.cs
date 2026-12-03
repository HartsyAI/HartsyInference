using HartsyInference.Core.Tensors;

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
    /// <param name="ConcatBytes">The one-layer transient: the attention's joined history-plus-window K and V (F32 whatever the cache stores), and the cache's
    /// re-concatenation when it stores F32 or one chunk's widened copy when it stores F16.</param>
    /// <param name="HeadroomBytes">The bytes the streamer keeps free.</param>
    /// <param name="KvStorage">The element type the cache stores in.</param>
    internal readonly record struct Estimate(int PeakWindowFrames, int PeakCachedFrames, long ActivationBytes, long KvBytes, long ConcatBytes, long HeadroomBytes,
        DType KvStorage);

    /// <summary>The setting of <c>vram.movieRollKv</c> that forces F32 storage.</summary>
    internal const string KvF32 = "f32";

    /// <summary>The setting of <c>vram.movieRollKv</c> that forces F16 storage.</summary>
    internal const string KvF16 = "f16";

    /// <summary>The fraction of the DiT's blocks the F32 plan has to keep resident for auto to leave the cache F32: two thirds. Below it the cache narrows to F16.</summary>
    internal const int ResidentThirdsToKeepF32 = 2;

    /// <summary>The storage type of this run's KV cache. <paramref name="setting"/> is <c>vram.movieRollKv</c>: <c>f32</c> and <c>f16</c> force the choice. Auto (null,
    /// empty or <c>auto</c>) keeps F32, the parity lane, unless the F32 estimate needs more than the flat margin (<see cref="FloorBytes"/>) AND the F32 plan would keep
    /// fewer than two thirds of the DiT's blocks resident: the cache narrows only when F32 costs a streamed DiT, since F16 widens its chunks on every read and
    /// ran 30% slower than F32 on 81 frames at 480x272 (45.8 s against 35.2 s sampling) even with every block resident.
    /// <paramref name="freeAfterSharedBytes"/> is the reading of <see cref="FreeAfterShared"/>; <paramref name="blockBytes"/> is one block's weight bytes;
    /// <paramref name="residentBlocks"/> is how many blocks may stay on the card (all of them for a resident DiT), or 0 when a loader feeds the blocks one at a time,
    /// where F32 is kept when the F32 headroom fits beside the one block in flight. The resident count is sized as the block streamer sizes it (all when they fit
    /// beside the headroom, else the blocks that fit once the streaming window is kept free too). A backend with no device memory to report
    /// (<paramref name="freeAfterSharedBytes"/> not positive) stays F32. Every clip the flat margin covered, on any card, stays F32.</summary>
    internal static DType ChooseKvStorage(string? setting, Estimate f32, long freeAfterSharedBytes, long blockBytes, int residentBlocks)
    {
        if (string.Equals(setting, KvF32, StringComparison.OrdinalIgnoreCase)) return DType.F32;
        if (string.Equals(setting, KvF16, StringComparison.OrdinalIgnoreCase)) return DType.F16;
        if (freeAfterSharedBytes <= 0) return DType.F32;
        if (f32.HeadroomBytes <= FloorBytes) return DType.F32;
        long spendable = freeAfterSharedBytes - f32.HeadroomBytes;
        if (residentBlocks <= 0) return spendable >= blockBytes ? DType.F32 : DType.F16;
        if (blockBytes <= 0) return DType.F32;
        long window = (HartsyInference.Core.Memory.Vram.Streaming.BlockStreamingOptions.DefaultPrefetchAhead + 2) * blockBytes;
        long resident = spendable >= residentBlocks * blockBytes ? residentBlocks : Math.Max(0, (spendable - window) / blockBytes);
        return resident * 3 < residentBlocks * ResidentThirdsToKeepF32 ? DType.F16 : DType.F32;
    }

    /// <summary>The device's free bytes after the DiT's shared weights are placed and the allocator pool is trimmed, as <c>BlockStreamingScope</c> measures them
    /// before it sizes the resident prefix (free memory counts pool-retained buffers as used, so an untrimmed read carries earlier generations' transients). The
    /// auto choice of the cache type reads this, so one request on one card gets one answer whatever ran before it. The scope preloads the same weights next,
    /// which finds them placed.</summary>
    internal static long FreeAfterShared(HartsyInference.Core.Backends.IBackend backend, IEnumerable<Tensor> sharedWeights)
    {
        backend.PreloadWeights(sharedWeights);
        backend.TrimMemoryPool();
        return backend.FreeMemoryBytes();
    }

    /// <summary>Estimates the run <paramref name="options"/> describes on a latent grid of <paramref name="latentHeight"/> × <paramref name="latentWidth"/>
    /// tokens per frame, with <paramref name="windowChunks"/> chunks in the queue.</summary>
    internal static Estimate Plan(MovieRollSamplerOptions options, int windowChunks, int blocks, int latentHeight, int latentWidth, int hidden, int mlpDim,
        DType? storageType = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (windowChunks <= 0) throw new ArgumentOutOfRangeException(nameof(windowChunks));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));

        DType kvStorage = storageType ?? DType.F32;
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
        long storedFrameLayerBytes = tokensPerFrame * hidden * 2 * (kvStorage == DType.F16 ? sizeof(ushort) : BytesPerElement);
        long kv = ((long)fullHistory * peakCached + (long)(blocks - fullHistory) * sinkRecent) * storedFrameLayerBytes;
        // The attention joins the history and the window in F32 whatever the cache stores. An F16 cache widens one chunk at a time, so it adds the largest
        // chunk's F32 K and V; an F32 cache adds nothing here (its own re-concatenation is bounded by the join's size).
        long concat = (peakCached + peakWindow) * frameLayerBytes;
        if (kvStorage == DType.F16) concat += (long)sizes.Max() * tokensPerFrame * hidden * 2 * BytesPerElement;
        long activations = peakWindow * tokensPerFrame * (ResidualElementsPerHidden * (long)hidden + 2L * mlpDim) * BytesPerElement;
        long headroom = Math.Max(FloorBytes, SafetyBytes + activations + kv + concat);
        return new Estimate(peakWindow, peakCached, activations, kv, concat, headroom, kvStorage);
    }
}
