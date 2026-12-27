using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;

namespace HartsyInference.Cuda;

/// <summary>Expert cache on the backend's <see cref="CudaStreamingWeightCache"/>: one expert is one <c>BeginUploadAsync</c> of its weights and scales through the pinned staging ring, on the upload stream.</summary>
/// <remarks>Source pinning stays off: experts are mmap-backed and must reach the device through the pinned staging ring, never host-registration.
/// Expert tensors are excluded from the ≥1 MB auto-promotion, so an evicted expert is never resurrected as a permanent weight.
/// One cache per backend: it changes streaming-cache settings that it restores on dispose. Disposing drains both streams, evicts every expert and returns the staging ring.</remarks>
public sealed class CudaExpertCache : ExpertCacheBase
{
    private readonly CudaStreamingWeightCache _streaming;
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<CudaStreamingWeightCache, object> Active = [];

    private readonly bool _previousPinUploadSource;
    private readonly int _previousStagingSlots;
    private readonly long _previousHostCopyCapBytes;

    /// <summary>Creates a cache of at most <paramref name="budgetBytes"/> resident expert bytes on <paramref name="backend"/>'s device.</summary>
    /// <param name="stagingSlots">Pinned staging slots, one per upload that can be in flight before the host waits; at least the prefetch depth.</param>
    public CudaExpertCache(CudaBackend backend, long budgetBytes, IEnumerable<ExpertBank>? banks = null, int stagingSlots = 4)
        : base(budgetBytes, banks)
    {
        ArgumentNullException.ThrowIfNull(backend);
        _streaming = backend.StreamingCache as CudaStreamingWeightCache
            ?? throw new InvalidOperationException("The backend has no CUDA streaming weight cache.");
        if (!Active.TryAdd(_streaming, this))
            throw new InvalidOperationException("A CudaExpertCache is already active on this backend; the streaming cache settings it changes are not shareable.");
        _previousPinUploadSource = _streaming.PinUploadSource;
        _previousStagingSlots = _streaming.StagingSlotCount;
        _previousHostCopyCapBytes = _streaming.HostCopyCapBytes;
        try
        {
            _streaming.PinUploadSource = false;
            _streaming.StagingSlotCount = Math.Max(_streaming.StagingSlotCount, stagingSlots);
        }
        catch
        {
            RestoreStreamingSettings();
            throw;
        }
    }

    /// <summary>Host bytes for page-locked copies of mapped expert weights on this backend's streaming cache: an upload of a weight with a copy is
    /// one asynchronous copy from it, without reading the file. Restored on dispose.</summary>
    public long HostCopyCapBytes
    {
        get => _streaming.HostCopyCapBytes;
        set => _streaming.HostCopyCapBytes = value;
    }

    /// <summary>Host bytes the cache's owned miss copies hold now (what a change to <see cref="HostCopyCapBytes"/> frees).</summary>
    internal long HostCopyBytesHeld => _streaming.HostCopyBytesHeld;

    /// <summary>Limits miss copies for the lifetime of this placement, including after cache rebalancing.</summary>
    public void LimitHostCopies(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        HostCopyLimitBytes = Math.Min(HostCopyLimitBytes, bytes);
        HostCopyCapBytes = Math.Min(HostCopyCapBytes, HostCopyLimitBytes);
    }

    /// <summary>Maximum allowed by this placement even when later device budget changes free more RAM.</summary>
    internal long HostCopyLimitBytes { get; private set; } = long.MaxValue;

    /// <summary>The expert bytes the automatic miss host-copy cap is sized from (set by <c>CudaMoeOffload.EnableMissHostCopies</c>); 0 when the cap
    /// is fixed by a knob or not set, so it is not recomputed when the budget changes.</summary>
    internal long AutoHostCopyExpertBytes { get; set; }

    /// <inheritdoc/>
    protected override object? BeginUpload(ExpertWeights weights)
    {
        _streaming.ExcludeFromAutoPromotion(weights.Tensors);
        StreamingUploadToken token = _streaming.BeginUploadAsync(weights.Tensors);
        return token.IsEmpty ? null : token;
    }

    /// <inheritdoc/>
    protected override void AwaitUpload(object pending) => _streaming.AwaitWeights((StreamingUploadToken)pending);

    /// <inheritdoc/>
    protected override void AbandonUpload(object pending) => _streaming.SynchronizeUploads();

    /// <inheritdoc/>
    /// <remarks>No free fence: <c>RemoveEntry</c> has already waited on the host for every compute fence of the expert, and a fence would stall prefetch behind compute.</remarks>
    protected override void Evict(ExpertWeights weights) => _streaming.EvictAsync(weights.Tensors, fenceReuse: false);

    /// <inheritdoc/>
    protected override object RecordFence() => _streaming.RecordComputeFence();

    /// <inheritdoc/>
    protected override bool IsFenceDone(object fence) => _streaming.IsFenceDone((nint)fence);

    /// <inheritdoc/>
    protected override void WaitFence(object fence) => _streaming.WaitFence((nint)fence);

    /// <inheritdoc/>
    protected override void DestroyFence(object fence) => _streaming.DestroyFence((nint)fence);

    /// <inheritdoc/>
    protected override void Drain()
    {
        try { _streaming.DrainAndReleasePool(); }
        finally { RestoreStreamingSettings(); }
    }

    private void RestoreStreamingSettings()
    {
        try
        {
            _streaming.PinUploadSource = _previousPinUploadSource;
            _streaming.StagingSlotCount = _previousStagingSlots;
            _streaming.HostCopyCapBytes = _previousHostCopyCapBytes;
        }
        finally { Active.Remove(_streaming); }
    }
}
