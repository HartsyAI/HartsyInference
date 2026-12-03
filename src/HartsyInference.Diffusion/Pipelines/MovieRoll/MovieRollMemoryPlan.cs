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

    /// <summary>The storage type of this run's KV cache. <paramref name="setting"/> is <c>vram.movieRollKv</c>: <c>f32</c> and <c>f16</c> force the choice. Auto (null, empty or <c>auto</c>)
    /// keeps F32, the parity lane, and narrows to F16 only to fit: when the F32 estimate is over the flat margin (<see cref="FloorBytes"/>) AND the F32 headroom alone does not fit the card
    /// (<paramref name="freeAfterSharedBytes"/>, the reading of <see cref="FreeAfterShared"/>, less the F32 headroom is below zero). Streaming every block costs less than F16's widening:
    /// measured on the 4090 (2026-12-03), 81 frames at 864x480 sampled in 354.4 s with F32 and nothing resident against 384.1 s with F16 and 23 blocks resident, and 49 frames in 211.4 s
    /// against 223.4 s; at 480x272 F16 was 10 s slower in both run orders. The estimate carries about 1 GiB of margin, so a plan that is a few hundred MiB short of the streaming window
    /// still ran (spendable 724 MiB against the 1,152 MiB window). <paramref name="blockBytes"/> and <paramref name="residentBlocks"/> matter only on the loader-fed path
    /// (<paramref name="residentBlocks"/> 0, the DiT's blocks read one at a time): F32 is kept when the headroom fits beside the one block in flight. A backend with no device memory to
    /// report (<paramref name="freeAfterSharedBytes"/> not positive) stays F32. Every clip the flat margin covered, on any card, stays F32.</summary>
    internal static DType ChooseKvStorage(string? setting, Estimate f32, long freeAfterSharedBytes, long blockBytes, int residentBlocks)
    {
        if (string.Equals(setting, KvF32, StringComparison.OrdinalIgnoreCase)) return DType.F32;
        if (string.Equals(setting, KvF16, StringComparison.OrdinalIgnoreCase)) return DType.F16;
        if (freeAfterSharedBytes <= 0) return DType.F32;
        if (f32.HeadroomBytes <= FloorBytes) return DType.F32;
        long spendable = freeAfterSharedBytes - f32.HeadroomBytes;
        if (residentBlocks <= 0) return spendable >= blockBytes ? DType.F32 : DType.F16;
        return spendable < 0 ? DType.F16 : DType.F32;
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
        // The attention joins the history and the window in F32 whatever the cache stores. An F16 cache widens its chunks to F32 and joins them with one concat, so the widened history of one
        // operand (K, then V) exists beside the joined tensors: half a frame-layer per cached frame; an F32 cache adds nothing here (its own re-concatenation is bounded by the join's size).
        long concat = (peakCached + peakWindow) * frameLayerBytes;
        // Not counted, covered by SafetyBytes: the joins' own second copy (the joined [cache, window] keys and values are concatenated with the text, so each exists twice for an instant: half a
        // join more), and, with a cache and a text stream, the text rows' window K and V (a window frame-layer; the block builds them, attends and frees them before the image rows' joins exist, so
        // about one and a half window frame-layers beside the first join). At the default clip's fullest window (21 frames of 1,620 tokens, hidden 2048, F32) a frame-layer is 26.5 MiB, so the
        // uncounted transient is at most 0.5 x 38 + 1.5 x 21 - 38 = about 12.5 frame-layers = 330 MiB beyond the join, well under the 1 GiB of SafetyBytes.
        if (kvStorage == DType.F16) concat += peakCached * frameLayerBytes / 2;
        long activations = peakWindow * tokensPerFrame * (ResidualElementsPerHidden * (long)hidden + 2L * mlpDim) * BytesPerElement;
        long headroom = Math.Max(FloorBytes, SafetyBytes + activations + kv + concat);
        return new Estimate(peakWindow, peakCached, activations, kv, concat, headroom, kvStorage);
    }
}
