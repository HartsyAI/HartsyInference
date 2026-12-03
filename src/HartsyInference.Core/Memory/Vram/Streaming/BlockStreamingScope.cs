using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Memory.Vram.Streaming;

/// <summary>Owns one denoise loop's weight placement: decides resident-vs-streamed, sizes the resident prefix, preloads it, drives a <see cref="BlockStreamingController"/> over the remainder, and tears the hook down.</summary>
/// <remarks>The eight pipelines that streamed before this existed each hand-rolled the same twenty lines with a
/// different policy — a hard-coded 6 GB margin here, a planner call there, a resident prefix in a third — so a fix or
/// a measurement in one never reached the others, and a denoiser that had not been hand-wired (Wan) silently ignored
/// <c>vram.lowVram</c> entirely.
/// <para><see cref="VramPlanner"/> resolves the policy (<see cref="LowVramMode"/>) here rather than the split:
/// <see cref="VramPlanner.PlanPhase"/> measures <see cref="IStreamingWeightCache.QueryAvailableWeightCacheBytes"/>
/// while the prefix sizing measures <see cref="IBackend.FreeMemoryBytes"/> after a trim, and near the boundary the
/// two disagree. <see cref="BlockStreamingPolicy.AllOrNothing"/> is the branch that does defer to it.</para></remarks>
public sealed class BlockStreamingScope : IDisposable
{
    private readonly IStreamableDenoiser _denoiser;
    private readonly IBackend _backend;
    private readonly string _modelName;
    private readonly bool _perStepTrim;
    private readonly BlockStreamingController? _streamer;
    private bool _disposed;

    internal BlockStreamingScope(BlockStreamingOptions options, int residentPrefixBlocks,
        BlockStreamingController? streamer, bool prefixSized = false)
    {
        _denoiser = options.Denoiser;
        // The planner leaves this much free while the scope is open; the attention gate budget is half of it (see NoteAttentionHeadroom).
        // Noted for every scope, including forced-stream ones. Cleared in Dispose.
        _backend = options.Backend;
        _backend.NoteAttentionHeadroom(options.HeadroomBytes);
        _modelName = options.ModelName;
        _perStepTrim = options.PerStepTrim;
        _streamer = streamer;
        ResidentPrefixBlocks = residentPrefixBlocks;
        PrefixSized = prefixSized;
    }

    /// <summary>Places <paramref name="options"/>'s denoiser on its backend and returns the scope that owns the placement until it is disposed.</summary>
    public static BlockStreamingScope Open(BlockStreamingOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        IBackend backend = options.Backend;
        IStreamableDenoiser denoiser = options.Denoiser;
        int blockCount = denoiser.BlockCount;
        IStreamingWeightCache? cache = backend.StreamingCache;
        VramPlanner planner = options.Mode is LowVramMode pinned
            ? new VramPlanner(cache, options.ModelName, pinned, backend)
            : new VramPlanner(cache, options.ModelName, backend);

        if (cache is null || !planner.CanStream || blockCount == 0)
        {
            backend.PreloadWeights(EnumerateAll(denoiser));
            Logs.Info($"[VRAM] {options.ModelName}/denoise: resident prefix {blockCount}, streamed 0 " +
                $"({(cache is null ? "backend has no streaming cache" : "the resolved policy forbids streaming")}).");
            return new BlockStreamingScope(options, blockCount, streamer: null);
        }

        IStreamingBlock[] blocks = new IStreamingBlock[blockCount];
        for (int b = 0; b < blockCount; b++) blocks[b] = denoiser.GetBlock(b);
        long[] blockBytes = new long[blockCount];
        long totalBlockBytes = 0;
        for (int b = 0; b < blockCount; b++)
        {
            blockBytes[b] = blocks[b].EstimatedWeightBytes;
            totalBlockBytes += blockBytes[b];
        }

        // Both planners preload the shared weights themselves — the resident-prefix one has to do it before it
        // frees and re-sizes a pinned prefix, the all-or-nothing one after the planner's availability query.
        bool sized = false;
        int prefix = options.Policy == BlockStreamingPolicy.AllOrNothing ? PlanAllOrNothing(options, planner, blocks)
            : PlanResidentPrefix(options, planner, blocks, blockBytes, out sized);

        if (prefix > 0)
        {
            backend.PreloadWeights(BlockRangeWeights(denoiser, 0, prefix));
        }
        if (prefix >= blockCount)
        {
            Logs.Info($"[VRAM] {options.ModelName}/denoise: {blockCount} blocks, {ByteFormat.Mb(totalBlockBytes)} total, " +
                $"resident prefix {blockCount}, streamed 0.");
            return new BlockStreamingScope(options, blockCount, streamer: null, sized);
        }

        IStreamingBlock[] streamed = new IStreamingBlock[blockCount - prefix];
        Array.Copy(blocks, prefix, streamed, 0, streamed.Length);
        BlockStreamingController streamer = new BlockStreamingController(cache, streamed,
            prefetchAhead: options.PrefetchAhead, retainBehind: 0, backend: options.PerStepTrim ? backend : null);
        denoiser.BeforeBlockForward = i => { if (i >= prefix) streamer.BeforeBlockForward(i - prefix); };
        try
        {
            streamer.Prime();
        }
        catch
        {
            // No scope is returned to undo this: unhook, evict what the failed prime did upload, and release the pool and any pinned
            // host copies (vram.streamHostCopyMb) as a disposed scope would.
            denoiser.BeforeBlockForward = null;
            try
            {
                streamer.EvictAll();
            }
            catch (Exception cleanup)
            {
                Logs.Warning($"[VRAM] {options.ModelName}/denoise: evicting after a failed prime also failed: {cleanup.Message}");
            }
            streamer.Dispose();
            throw;
        }
        long streamedBytes = 0;
        for (int b = prefix; b < blockCount; b++) streamedBytes += blockBytes[b];
        Logs.Info($"[VRAM] {options.ModelName}/denoise: {blockCount} blocks, {ByteFormat.Mb(totalBlockBytes)} total, " +
            $"resident prefix {prefix}{(options.Pin?.Resident == true ? " (persistent, no re-upload)" : "")}, " +
            $"streamed {streamed.Length} ({ByteFormat.Mb(streamedBytes)}/forward), " +
            $"prefetchAhead={options.PrefetchAhead}, headroom {ByteFormat.Mb(options.HeadroomBytes)}.");
        return new BlockStreamingScope(options, prefix, streamer, sized);
    }

    /// <summary>Blocks kept device-resident for the whole loop; the streamed suffix starts here.</summary>
    public int ResidentPrefixBlocks { get; }

    /// <summary>True when this placement sized the prefix against the free memory it measured, so the headroom is free beside it. False when the
    /// sizing was skipped: no streaming, forced streaming, a pinned prefix reused while still resident, or a diagnostics-pinned count.</summary>
    public bool PrefixSized { get; }

    /// <summary>Blocks riding the sliding window.</summary>
    public int StreamedBlocks => _denoiser.BlockCount - ResidentPrefixBlocks;

    /// <summary>True when any block is streamed.</summary>
    public bool Streaming => _streamer is not null;

    /// <summary>How many times <see cref="EndStep"/> has been called — the observable that makes a forgotten per-step trim a test failure rather than a VRAM climb nobody notices until step 17.</summary>
    public int StepsEnded { get; private set; }

    /// <summary>Shared weights plus the resident prefix's blocks — what a phase that has to displace the denoiser frees, and what it re-preloads afterwards.</summary>
    public IEnumerable<Tensor> EnumerateResidentWeights()
    {
        foreach (Tensor t in _denoiser.EnumerateSharedWeights()) yield return t;
        foreach (Tensor t in BlockRangeWeights(_denoiser, 0, ResidentPrefixBlocks)) yield return t;
    }

    /// <summary>Call at the end of every denoise step. Returns the streamed path's pool reservations to the driver unless the caller opted out via <see cref="BlockStreamingOptions.PerStepTrim"/>.</summary>
    public void EndStep()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        StepsEnded++;
        if (_perStepTrim)
        {
            _streamer?.TrimAfterStep();
        }
    }

    /// <summary>Unhooks the denoiser and evicts the streamed window. The resident prefix is left alone — whether it survives to the next generation is the pipeline's call, made through <see cref="ResidentPrefixPin"/>.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _backend.NoteAttentionHeadroom(0);
        _denoiser.BeforeBlockForward = null;
        if (_streamer is null) return;
        if (_perStepTrim && StepsEnded == 0)
        {
            Logs.Warning($"[VRAM] {_modelName}/denoise streamed {StreamedBlocks} blocks but " +
                $"{nameof(EndStep)} was never called — the stream-ordered pool grows by roughly a block per step " +
                "without it. Call it at the end of every denoise step.");
        }
        _streamer.EvictAll();
        _streamer.Dispose();
    }

    /// <summary>The <see cref="BlockStreamingPolicy.ResidentPrefix"/> split: trim, measure, park what fits.</summary>
    private static int PlanResidentPrefix(BlockStreamingOptions options, VramPlanner planner,
        IStreamingBlock[] blocks, long[] blockBytes, out bool sized)
    {
        sized = false;
        IBackend backend = options.Backend;
        IStreamableDenoiser denoiser = options.Denoiser;
        ResidentPrefixPin? pin = options.Pin;
        long headroom = options.HeadroomBytes;
        bool forceStream = planner.Mode == LowVramMode.ForceOn;

        backend.PreloadWeights(denoiser.EnumerateSharedWeights());

        if (pin is not null && pin.Resident && (options.TokenLoad > pin.SizedTokens || forceStream))
        {
            // The prefix being freed may be exactly what a previous generation's captured graph baked pointers to
            // (LTX-2 replays one over this very scope), so the graph has to go before the memory does.
            VramGraphGuard.InvalidateBeforeRelease(backend);
            // An unsized pin (PinnedBlocks == -1) holds every block, as ReleasePinnedBlocks assumes; freeing zero blocks would leave them resident.
            int residentBlocks = pin.PinnedBlocks >= 0 ? pin.PinnedBlocks : denoiser.BlockCount;
            backend.FreeWeights(BlockRangeWeights(denoiser, 0, residentBlocks));
            // Freeing a block also frees the LoRA adapter operands it expands to, and those are shared-resident: restore them before the
            // free-memory read, or the prefix is sized against memory the forward still needs.
            backend.PreloadWeights(denoiser.EnumerateSharedWeights());
            backend.TrimMemoryPool();
            pin.Resident = false;
            pin.PinnedBlocks = -1;
            Logs.Info($"[VRAM] {options.ModelName}/denoise: resident prefix released " + (forceStream
                ? "(the resolved policy forces streaming)."
                : $"for re-size (token load {options.TokenLoad} > sized {pin.SizedTokens})."));
        }
        // FreeMemoryBytes counts pool-retained blocks as USED, so an untrimmed read carries the previous phase's
        // transients and sizes the prefix against pressure that is not there.
        if (pin is null || !pin.Resident || pin.TailEvicted)
        {
            backend.TrimMemoryPool();
            if (pin is not null) pin.TailEvicted = false;
        }
        // Return before the sizing, not after it: a prefix sized here is never uploaded, so recording it on the pin
        // would leave a later Auto generation squeezing against a count that describes VRAM nobody parked in.
        if (forceStream)
        {
            return 0;
        }

        // The planner's inputs, read once after the shared preload and the trim: the sizing spends free memory minus the headroom on whole blocks.
        long freeAfterShared = backend.FreeMemoryBytes();
        long sharedBytes = SumBytes(denoiser.EnumerateSharedWeights());
        int prefix;
        if (pin is null)
        {
            prefix = SizePrefix(freeAfterShared, headroom, options.StreamingWindowBytes, blockBytes);
            sized = true;
        }
        else
        {
            if (pin.PinnedBlocks < 0 || options.TokenLoad > pin.SizedTokens)
            {
                pin.PinnedBlocks = SizePrefix(freeAfterShared, headroom, options.StreamingWindowBytes, blockBytes);
                pin.SizedTokens = options.TokenLoad;
                sized = true;
            }
            prefix = pin.PinnedBlocks;
            if (!pin.Resident && prefix > 0)
            {
                // Re-upload path: free VRAM can be tighter than the sizing generation saw. Squeeze THIS generation
                // to what fits but keep the pin, so a later one tops back up instead of re-sizing downward forever.
                int fit = SizePrefix(backend.FreeMemoryBytes(), headroom, options.StreamingWindowBytes, blockBytes);
                sized = true;
                if (fit < prefix)
                {
                    Logs.Info($"[VRAM] {options.ModelName}/denoise: pinned prefix {prefix} squeezed to {fit} for " +
                        "this generation (free VRAM); pin kept — the next generation tops back up.");
                    prefix = fit;
                }
            }
        }
        // Diagnostics only (diagnostics.streamResidentPrefix, default off): pin the count instead of the free-memory sizing.
        if (EngineKnobs.StreamResidentPrefix.Value is int pinnedPrefix)
        {
            prefix = Math.Clamp(pinnedPrefix, 0, blockBytes.Length);
            sized = false;
        }
        Logs.Info($"[VRAM] {options.ModelName}/denoise plan: free after shared {ByteFormat.Mb(freeAfterShared)}, shared {ByteFormat.Mb(sharedBytes)}, " +
            $"headroom {ByteFormat.Mb(headroom)}, window if streamed {ByteFormat.Mb(options.StreamingWindowBytes)}, spendable {ByteFormat.Mb(freeAfterShared - headroom)}, " +
            $"block 0 {ByteFormat.Mb(blockBytes.Length > 0 ? blockBytes[0] : 0)}, prefix {prefix} of {blockBytes.Length}.");
        return prefix;
    }

    /// <summary>The resident prefix for <paramref name="freeBytes"/>: every block when they all fit beside <paramref name="headroomBytes"/>, otherwise the blocks that fit once <paramref name="windowBytes"/> is kept free as well.</summary>
    internal static int SizePrefix(long freeBytes, long headroomBytes, long windowBytes, ReadOnlySpan<long> blockBytes)
    {
        int resident = ResidentPrefixSizing.Size(freeBytes, headroomBytes, blockBytes);
        return resident >= blockBytes.Length || windowBytes <= 0 ? resident
            : ResidentPrefixSizing.Size(freeBytes, headroomBytes + windowBytes, blockBytes);
    }

    private static long SumBytes(IEnumerable<Tensor> tensors)
    {
        long bytes = 0;
        foreach (Tensor tensor in tensors)
            bytes += tensor.DType.ComputeByteCount(tensor.ElementCount);
        return bytes;
    }

    /// <summary>The <see cref="BlockStreamingPolicy.AllOrNothing"/> split, straight off <see cref="VramPlanner"/>.</summary>
    private static int PlanAllOrNothing(BlockStreamingOptions options, VramPlanner planner, IStreamingBlock[] blocks)
    {
        IBackend backend = options.Backend;
        IStreamableDenoiser denoiser = options.Denoiser;
        ResidentPrefixPin? pin = options.Pin;

        // Evict BEFORE planning, never by reordering the planner: PlanPhase honours residency ahead of the force
        // because its availability query cannot see past weights occupying the space it measures. Leaving that order
        // alone and displacing the weights here is what makes a forced stream take effect on a warm generation
        // instead of silently staying resident. Mirrors PlanResidentPrefix's release-on-force branch.
        if (planner.Mode == LowVramMode.ForceOn && pin is not null && pin.Resident)
            ReleasePinnedBlocks(options, blocks.Length, "the resolved policy forces streaming");
        // A warm pin was kept for an earlier geometry; this generation's activations must still fit beside it, or
        // the planner would honour the pin and run into an OOM a streamed plan avoids.
        else if (pin is not null && pin.Resident && planner.ShouldEvictForHeadroom("denoise", options.HeadroomBytes))
            ReleasePinnedBlocks(options, blocks.Length, "this generation's activations do not fit beside them");

        long totalBlockBytes = 0;
        foreach (IStreamingBlock block in blocks) totalBlockBytes += block.EstimatedWeightBytes;
        PhasePlacement placement = planner.PlanPhase("denoise", totalBlockBytes, options.HeadroomBytes,
            alreadyResident: pin?.Resident == true, canStream: true);
        backend.PreloadWeights(denoiser.EnumerateSharedWeights());
        return placement == PhasePlacement.Resident ? blocks.Length : 0;
    }

    /// <summary>Frees a warm pin's resident blocks so the planner decides afresh; an unsized pin means every block.</summary>
    private static void ReleasePinnedBlocks(BlockStreamingOptions options, int blockCount, string reason)
    {
        ResidentPrefixPin pin = options.Pin!;
        int residentBlocks = pin.PinnedBlocks >= 0 ? pin.PinnedBlocks : blockCount;
        VramGraphGuard.InvalidateBeforeRelease(options.Backend);
        options.Backend.FreeWeights(BlockRangeWeights(options.Denoiser, 0, residentBlocks));
        // As in PlanResidentPrefix: the freed blocks' adapter operands are shared-resident, so restore them before the planner reads free memory.
        options.Backend.PreloadWeights(options.Denoiser.EnumerateSharedWeights());
        options.Backend.TrimMemoryPool();
        pin.Resident = false;
        pin.PinnedBlocks = -1;
        Logs.Info($"[VRAM] {options.ModelName}/denoise: resident blocks released ({reason}).");
    }

    private static IEnumerable<Tensor> EnumerateAll(IStreamableDenoiser denoiser)
    {
        foreach (Tensor t in denoiser.EnumerateSharedWeights()) yield return t;
        foreach (Tensor t in BlockRangeWeights(denoiser, 0, denoiser.BlockCount)) yield return t;
    }

    private static IEnumerable<Tensor> BlockRangeWeights(IStreamableDenoiser denoiser, int from, int to)
    {
        for (int b = from; b < to; b++)
        {
            foreach (Tensor t in denoiser.GetBlock(b).EnumerateWeights()) yield return t;
        }
    }

}
