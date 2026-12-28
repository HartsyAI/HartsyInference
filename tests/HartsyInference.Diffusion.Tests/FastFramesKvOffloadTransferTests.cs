using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The offloaded cache's copies, against a CPU backend that reports page-locked memory and ahead copies like CUDA's: the rows each layer's
/// attention reads are the resident cache's, a buffer that already holds a layer's rows is not uploaded again, and with page-locked rows every
/// later read finds its rows already uploaded ahead.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class FastFramesKvOffloadTransferTests
{
    private const int Layers = 3, Frames = 4, Tokens = 2, Width = 4;

    private static Tensor Slot(float fill)
    {
        Tensor t = new(new TensorShape([(long)Tokens, Width]), DType.F32);
        for (int i = 0; i < t.AsSpan<float>().Length; i++)
            t.AsSpan<float>()[i] = fill + i * 0.3333f;
        return t;
    }

    [Fact]
    public void FirstCpuWriteReportsExactlyTheAllocatedRowsAndRewritesKeepThem()
    {
        using CpuBackend cpu = new();
        List<long> deltas = [];
        List<Tensor> buffers = [];
        using (FrameKvCache cache = new(cpu, Layers, Frames) { HostRowsMaterialized = deltas.Add })
        {
            Assert.Empty(deltas);
            for (int layer = 0; layer < Layers; layer++)
            {
                IKvPrefixRewrite writer = (IKvPrefixRewrite)cache.RewriteFor(layer, 0);
                KvPrefix prefix = writer.Append(cpu, Slot(1), Slot(2));
                buffers.Add(prefix.Keys);
                buffers.Add(prefix.Values);
                Assert.Equal(layer + 1, deltas.Count);
                Assert.Equal(prefix.Keys.OwnedHostBytes + prefix.Values.OwnedHostBytes, deltas[layer]);
                Assert.Equal(2L * Frames * Tokens * Width * sizeof(float), deltas[layer]);
                cache.Set(layer, 0, Slot(3), Slot(4));
                cache.Set(layer, 1, Slot(5), Slot(6));
                Assert.Equal(layer + 1, deltas.Count);
            }
            Assert.Equal(FrameKvCache.EstimateBytes(Layers, Frames, Tokens, Width, DType.F32), deltas.Sum());
        }
        Assert.All(buffers, static buffer => Assert.Equal(0, buffer.OwnedHostBytes));
    }

    [Fact]
    public void OffloadedRowsReportWiderLastSlotsAndTwoCpuStagingPairs()
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new();
        IBackend backend = transfer.Wrap(cpu);
        List<long> deltas = [];
        using (FrameKvCache cache = new(backend, Layers, Frames, offload: true, storage: DType.F16, pinnedBudgetBytes: long.MaxValue)
            { HostRowsMaterialized = deltas.Add })
        {
            for (int layer = 0; layer < Layers; layer++)
            {
                IKvPrefixRewrite writer = (IKvPrefixRewrite)cache.RewriteFor(layer, 0);
                writer.Append(backend, Slot(1), Slot(2));
                cache.Set(layer, 0, Slot(3), Slot(4));
                Assert.Equal(layer + 3, deltas.Count);
                Assert.Equal(FrameKvCache.OffloadedDeviceBytes(Frames, Tokens, Width, DType.F16), deltas.Take(2).Sum());
                Assert.Equal(transfer.PinnedBytes, deltas.Skip(2).Sum());
            }
            Assert.Equal(FrameKvCache.OffloadedHostBytes(Layers, Frames, Tokens, Width, DType.F16, DType.F32), deltas.Skip(2).Sum());
        }
        Assert.Equal(0, transfer.PinnedBytes);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void PinnedAllocationFailureRollsBackThePairAndAllowsRetry(int fail)
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new() { FailAllocation = fail };
        IBackend backend = transfer.Wrap(cpu);
        long start = PinnedHostMemory.Bytes;
        List<long> deltas = [];
        using (FrameKvCache cache = new(backend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue)
            { HostRowsMaterialized = deltas.Add })
        {
            Assert.Throws<InvalidOperationException>(() => cache.Set(0, 0, Slot(1), Slot(2)));
            Assert.False(cache.Has(0, 0));
            Assert.Empty(deltas);
            Assert.Equal(0, transfer.PinnedBytes);
            Assert.Equal(0, cache.PinnedBytes);
            Assert.Equal(start, PinnedHostMemory.Bytes);
            cache.Set(0, 0, Slot(3), Slot(4));
            Assert.Equal(transfer.PinnedBytes, Assert.Single(deltas));
            Assert.True(cache.Has(0, 0));
        }
        Assert.Equal(start, PinnedHostMemory.Bytes);
        Assert.Equal(0, transfer.PinnedBytes);
    }

    [Fact]
    public void FailedValuePrefetchDrainsTheQueuedKeysBeforeReleasingMemory()
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new() { Late = true, FailAheadUpload = 2 };
        IBackend backend = transfer.Wrap(cpu);
        long start = PinnedHostMemory.Bytes;
        using (FrameKvCache cache = new(backend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue))
        {
            cache.Set(0, 0, Slot(1), Slot(2));
            cache.Set(1, 0, Slot(3), Slot(4));
            IKvPrefixRewrite writer = (IKvPrefixRewrite)cache.RewriteFor(0, 1);
            Assert.Throws<InvalidOperationException>(() => writer.Append(backend, Slot(5), Slot(6)));
            Assert.Single(transfer.Uploads, static upload => upload.Ahead);
            Assert.True(transfer.Pending > 0);
        }
        Assert.Empty(transfer.Outstanding);
        Assert.Equal(0, transfer.Pending);
        Assert.Equal(0, transfer.PinnedBytes);
        Assert.Equal(start, PinnedHostMemory.Bytes);
    }

    [Theory]
    [InlineData("ahead")]
    [InlineData("compute")]
    [InlineData("fence")]
    public void UnconfirmedDrainKeepsBothSidesAndTheWaitTokenUntilRetry(string failure)
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new() { Late = true };
        IBackend backend = transfer.Wrap(cpu);
        long start = PinnedHostMemory.Bytes;
        using FrameKvCache cache = new(backend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue);
        cache.Set(0, 0, Slot(1), Slot(2));
        cache.Set(1, 0, Slot(3), Slot(4));
        IKvPrefixRewrite first = (IKvPrefixRewrite)cache.RewriteFor(0, 1);
        KvPrefix current = first.Append(backend, Slot(5), Slot(6));
        Tensor ahead = Assert.IsType<Tensor>(transfer.LastAheadTarget);
        if (failure != "ahead")
        {
            // Consume the pending upload so only the final compute-stream fence remains.
            IKvPrefixRewrite next = (IKvPrefixRewrite)cache.RewriteFor(1, 1);
            next.Append(backend, Slot(7), Slot(8));
        }
        long pinned = transfer.PinnedBytes;
        if (failure == "fence") transfer.FenceFailures = 2;
        else transfer.HostWaitFailures = 2;
        AggregateException error = Assert.Throws<AggregateException>(cache.Dispose);
        Assert.Equal(2, error.InnerExceptions.Count);
        Assert.Throws<ObjectDisposedException>(() => cache.Keys(0, 0));
        FrameKvCache.DrainPending(cpu);
        Assert.True(transfer.Pending > 0);
        Assert.Equal(pinned, transfer.PinnedBytes);
        Assert.Equal(start + pinned, PinnedHostMemory.Bytes);
        Assert.True(current.Keys.OwnedHostBytes > 0);
        Assert.True(current.Values.OwnedHostBytes > 0);
        Assert.True(ahead.OwnedHostBytes > 0);

        if (failure == "compute") cache.Dispose();
        else
        {
            using FrameKvCache nextClip = new(backend, Layers, Frames);
        }
        Assert.Empty(transfer.Outstanding);
        Assert.Equal(0, transfer.Pending);
        Assert.Equal(0, current.Keys.OwnedHostBytes);
        Assert.Equal(0, current.Values.OwnedHostBytes);
        Assert.Equal(0, ahead.OwnedHostBytes);
        Assert.Equal(0, cache.PinnedBytes);
        Assert.Equal(start, PinnedHostMemory.Bytes);
    }

    [Fact]
    public void FailedReaderAndDeviceWaitRemainOwnedForRetryAndIteratorDisposal()
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new() { Late = true };
        IBackend backend = transfer.Wrap(cpu);
        using (FrameKvCache cache = new(backend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue))
        {
            cache.Set(0, 0, Slot(1), Slot(2));
            cache.Set(1, 0, Slot(3), Slot(4));
            transfer.HostWaitFailures = 1;
            Assert.Throws<InvalidOperationException>(() => cache.Keys(0, 0));
            Assert.Equal(1f, cache.Keys(0, 0).AsReadOnlySpan<float>()[0]);
            IKvPrefixRewrite first = (IKvPrefixRewrite)cache.RewriteFor(0, 1);
            first.Append(backend, Slot(5), Slot(6));
            transfer.DeviceWaitFailures = 1;
            IKvPrefixRewrite next = (IKvPrefixRewrite)cache.RewriteFor(1, 1);
            Assert.Throws<InvalidOperationException>(() => next.Append(backend, Slot(7), Slot(8)));
            transfer.HostWaitFailures = 1;
        }
        Assert.Empty(transfer.Outstanding);
        Assert.Equal(0, transfer.Pending);
        Assert.Equal(0, transfer.PinnedBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedNativeFreeRetainsThePinUntilReleaseSucceeds(bool rollback)
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new() { FailAllocation = rollback ? 2 : 0, FreeFailures = 1 };
        IBackend backend = transfer.Wrap(cpu);
        long start = PinnedHostMemory.Bytes;
        using FrameKvCache cache = new(backend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue);
        if (rollback)
        {
            Assert.Throws<AggregateException>(() => cache.Set(0, 0, Slot(1), Slot(2)));
        }
        else
        {
            cache.Set(0, 0, Slot(1), Slot(2));
            Assert.Throws<AggregateException>(cache.Dispose);
        }
        long remaining = (long)Frames * Tokens * Width * sizeof(float);
        Assert.Equal(remaining, cache.PinnedBytes);
        Assert.Equal(remaining, transfer.PinnedBytes);
        Assert.Equal(start + remaining, PinnedHostMemory.Bytes);
        cache.Dispose();
        Assert.Equal(0, transfer.PinnedBytes);
        Assert.Equal(0, cache.PinnedBytes);
        Assert.Equal(start, PinnedHostMemory.Bytes);
    }

    /// <summary>The leading rows a prefix hands the attention, as floats.</summary>
    private static float[] Read(Tensor buffer, int rows) =>
        buffer.DType == DType.F32
            ? buffer.AsReadOnlySpan<float>()[..(rows * Width)].ToArray()
            : buffer.AsReadOnlySpan<Half>()[..(rows * Width)].ToArray().Select(h => (float)h).ToArray();

    /// <summary>A rollout's order of writes: two passes over every layer per frame, then a refinement write of every layer.</summary>
    private static void Rollout(FrameKvCache resident, FrameKvCache offloaded, IBackend residentBackend, IBackend offloadedBackend)
    {
        for (int frame = 0; frame < Frames; frame++)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                for (int layer = 0; layer < Layers; layer++)
                {
                    float fill = frame * 100 + pass * 10 + layer;
                    KvPrefix expected = ((IKvPrefixRewrite)resident.RewriteFor(layer, frame)).Append(residentBackend, Slot(fill), Slot(-fill));
                    KvPrefix actual = ((IKvPrefixRewrite)offloaded.RewriteFor(layer, frame)).Append(offloadedBackend, Slot(fill), Slot(-fill));
                    Assert.Equal(expected.Tokens, actual.Tokens);
                    Assert.Equal(expected.NextTokens, actual.NextTokens);
                    Assert.Equal(Read(expected.Keys, expected.Tokens), Read(actual.Keys, actual.Tokens));
                    Assert.Equal(Read(expected.Values, expected.Tokens), Read(actual.Values, actual.Tokens));
                }
            }
            for (int layer = 0; layer < Layers; layer++)
            {
                // The refinement network reads the slot it replaces, right after the pass wrote it.
                Assert.Equal(resident.Keys(layer, frame).AsReadOnlySpan<float>().ToArray(), offloaded.Keys(layer, frame).AsReadOnlySpan<float>().ToArray());
                Assert.Equal(resident.Values(layer, frame).AsReadOnlySpan<float>().ToArray(), offloaded.Values(layer, frame).AsReadOnlySpan<float>().ToArray());
                float refined = frame * 100 + 50 + layer;
                resident.Set(layer, frame, Slot(refined), Slot(-refined));
                offloaded.Set(layer, frame, Slot(refined), Slot(-refined));
            }
        }
    }

    /// <summary>With copies that land only when the contract requires them (<see cref="RecordingHostTransfer.Late"/>), the same holds: a read of the
    /// host rows waits for the copies that wrote them, a layer's read awaits its ahead upload, and the cache's dispose waits for its own copies.</summary>
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void TheRowsEachLayerReadsAreTheResidentCachesWithOrWithoutPageLockedMemory(bool pins, bool late)
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new() { Pins = pins, Late = late };
        IBackend backend = transfer.Wrap(cpu);
        using FrameKvCache resident = new(cpu, Layers, Frames);
        using (FrameKvCache offloaded = new(backend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue))
        {
            Rollout(resident, offloaded, cpu, backend);
            for (int layer = 0; layer < Layers; layer++)
            {
                (Tensor rk, Tensor rv) = resident.JoinPrefix(layer, Frames - 1);
                (Tensor ok, Tensor ov) = offloaded.JoinPrefix(layer, Frames - 1);
                using (rk) using (rv) using (ok) using (ov)
                {
                    Assert.Equal(rk.AsReadOnlySpan<float>().ToArray(), ok.AsReadOnlySpan<float>().ToArray());
                    Assert.Equal(rv.AsReadOnlySpan<float>().ToArray(), ov.AsReadOnlySpan<float>().ToArray());
                }
            }
            Assert.Equal(pins ? 2L * Layers * Frames * Tokens * Width * 4 : 0, offloaded.PinnedBytes);
        }
        // Every token was consumed, every copy landed before the memory was freed, and every page-locked block freed.
        Assert.Empty(transfer.Outstanding);
        Assert.Equal(0, transfer.Pending);
        Assert.Equal(0, transfer.PinnedBytes);
    }

    /// <summary>A slot read right after its write sees the write, also when the copy to the host lands late; F16 rows under F32 writes read the
    /// last pair as written.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData("F16")]
    public void ASlotReadRightAfterItsWriteWaitsForTheCopyToTheHost(string? storageName)
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new() { Late = true };
        IBackend backend = transfer.Wrap(cpu);
        DType? storage = storageName is null ? null : DType.F16;
        using FrameKvCache offloaded = new(backend, layers: 1, maxFrames: 2, offload: true, storage: storage, pinnedBudgetBytes: long.MaxValue);
        Tensor keys = Slot(3f);
        float[] written = keys.AsSpan<float>().ToArray();
        offloaded.Set(0, 0, keys, Slot(-3f));
        Assert.True(transfer.Pending > 0);
        Assert.Equal(written, offloaded.Keys(0, 0).AsReadOnlySpan<float>().ToArray());
    }

    /// <summary>Page-locked rows upload ahead: in a three-layer rollout only the first read of frame 1's first layer uploads in compute order (its
    /// prefetch at the end of frame 0 had nothing to upload); every other row arrives ahead. Without page-locked memory nothing runs ahead. Either
    /// way a layer's read uploads only the rows its buffer lacks, never the slot it writes.</summary>
    [Fact]
    public void WithPageLockedRowsEveryLaterReadIsUploadedAhead()
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer pinned = new(), pageable = new() { Pins = false };
        IBackend pinnedBackend = pinned.Wrap(cpu), pageableBackend = pageable.Wrap(cpu);
        using FrameKvCache resident = new(cpu, Layers, Frames), resident2 = new(cpu, Layers, Frames);
        using (FrameKvCache a = new(pinnedBackend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue))
            Rollout(resident, a, cpu, pinnedBackend);
        using (FrameKvCache b = new(pageableBackend, Layers, Frames, offload: true, pinnedBudgetBytes: long.MaxValue))
            Rollout(resident2, b, cpu, pageableBackend);

        Assert.Equal(Tokens, pinned.Uploads.Where(u => !u.Ahead).Sum(u => u.Rows) / 2);
        Assert.DoesNotContain(pageable.Uploads, u => u.Ahead);
        // Running ahead uploads the rows the reads would have, and at most one layer's earlier frames more (the first layer's, for a pass that
        // never comes after the last frame).
        long read = pageable.Uploads.Sum(u => u.Rows);
        Assert.InRange(pinned.Uploads.Sum(u => u.Rows), read, read + 2L * (Frames - 1) * Tokens);
        // No upload is a slot's own write: the most a read uploads is the earlier frames' rows.
        Assert.All(pinned.Uploads, u => Assert.InRange(u.Rows, 1, (Frames - 1L) * Tokens));
    }

    /// <summary>A two-layer cache keeps each layer in its own buffer, so after the first frame nothing is uploaded at all: the passes and the
    /// refinement write the device rows as they write the host's.</summary>
    [Fact]
    public void TwoLayersKeepTheirBuffersAndUploadNothing()
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new();
        IBackend backend = transfer.Wrap(cpu);
        using FrameKvCache offloaded = new(backend, layers: 2, Frames, offload: true, pinnedBudgetBytes: long.MaxValue);
        for (int frame = 0; frame < Frames; frame++)
        {
            for (int layer = 0; layer < 2; layer++)
                ((IKvPrefixRewrite)offloaded.RewriteFor(layer, frame)).Append(backend, Slot(frame + layer), Slot(-frame - layer));
            for (int layer = 0; layer < 2; layer++)
                offloaded.Set(layer, frame, Slot(frame + layer + 0.5f), Slot(-frame - layer - 0.5f));
        }
        Assert.Empty(transfer.Uploads);
        // Each write copies its own slot to the host, keys and values, and nothing more.
        Assert.Equal(2L * 2 * Frames * 2 * Tokens, transfer.DownloadedRows);
    }

    /// <summary>F16 rows under F32 writes: the attention reads the F16 rows, the last pair a layer was written is read back as written (the
    /// refinement network's input), an earlier slot is read back from the F16 rows, and the host waits for the copies before it reads.</summary>
    [Fact]
    public void NarrowerRowsKeepTheLastPairAsWritten()
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new();
        IBackend backend = transfer.Wrap(cpu);
        using FrameKvCache offloaded = new(backend, layers: 1, maxFrames: 3, offload: true, storage: DType.F16, pinnedBudgetBytes: long.MaxValue);
        Tensor k0 = Slot(1f);
        float[] k0Values = k0.AsSpan<float>().ToArray();
        offloaded.Set(0, 0, k0, Slot(-1f));
        Tensor k1 = Slot(7.1234f);
        float[] k1Values = k1.AsSpan<float>().ToArray();
        KvPrefix prefix = ((IKvPrefixRewrite)offloaded.RewriteFor(0, 1)).Append(backend, k1, Slot(-7f));

        Assert.Equal(DType.F16, prefix.Keys.DType);
        Assert.Equal(k0Values.Concat(k1Values).Select(x => (float)(Half)x).ToArray(), Read(prefix.Keys, prefix.Tokens));
        Assert.Equal(DType.F32, offloaded.Keys(0, 1).DType);
        Assert.Equal(k1Values, offloaded.Keys(0, 1).AsReadOnlySpan<float>().ToArray());
        Assert.Equal(k0Values.Select(x => (Half)x).ToArray(), offloaded.Keys(0, 0).AsReadOnlySpan<Half>().ToArray());
        // A host read of the rows waits for the copies to the host; the reads above are device copies in compute order and do not.
        int waits = transfer.HostWaits;
        (Tensor keys, Tensor values) = offloaded.JoinPrefix(0, 1);
        keys.Dispose();
        values.Dispose();
        Assert.True(transfer.HostWaits > waits);
    }

    /// <summary>The budget caps what is page-locked; past it the rows stay in ordinary memory and are read without running ahead.</summary>
    [Fact]
    public void ThePinnedBudgetCapsThePageLockedRows()
    {
        using CpuBackend cpu = new();
        RecordingHostTransfer transfer = new();
        IBackend backend = transfer.Wrap(cpu);
        long oneLayer = 2L * Frames * Tokens * Width * 4;
        using FrameKvCache resident = new(cpu, Layers, Frames);
        using FrameKvCache offloaded = new(backend, Layers, Frames, offload: true, pinnedBudgetBytes: oneLayer);
        Rollout(resident, offloaded, cpu, backend);
        Assert.Equal(oneLayer, offloaded.PinnedBytes);
    }
}
