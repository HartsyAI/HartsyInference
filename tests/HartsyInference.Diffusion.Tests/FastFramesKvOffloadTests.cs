using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The offloaded frame cache: the rows live in host memory and a read stages them on the device, so the keys and values are the
/// same as a resident cache's. The output of a clip does not depend on where the frame cache lives.</summary>
public sealed class FastFramesKvOffloadTests
{
    private static Tensor Slot(int tokens, int channels, float fill)
    {
        Tensor t = new(new TensorShape([(long)tokens, channels]), DType.F32);
        for (int i = 0; i < t.AsSpan<float>().Length; i++)
            t.AsSpan<float>()[i] = fill + i * 0.25f;
        return t;
    }

    [Fact]
    public void AnOffloadedCacheJoinsTheSameKeysAndValuesAsAResidentOne()
    {
        using CpuBackend backend = new();
        using FrameKvCache resident = new(backend, layers: 2, maxFrames: 4);
        using FrameKvCache offloaded = new(backend, layers: 2, maxFrames: 4, offload: true);
        for (int layer = 0; layer < 2; layer++)
            for (int f = 0; f < 4; f++)
            {
                resident.Set(layer, f, Slot(3, 8, layer * 10 + f), Slot(3, 8, -(layer * 10 + f)));
                offloaded.Set(layer, f, Slot(3, 8, layer * 10 + f), Slot(3, 8, -(layer * 10 + f)));
            }

        for (int layer = 0; layer < 2; layer++)
        {
            (Tensor rk, Tensor rv) = resident.JoinPrefix(layer, 3);
            (Tensor ok, Tensor ov) = offloaded.JoinPrefix(layer, 3);
            using (rk) using (rv) using (ok) using (ov)
            {
                Assert.Equal(rk.Shape, ok.Shape);
                Assert.Equal(rk.AsReadOnlySpan<float>().ToArray(), ok.AsReadOnlySpan<float>().ToArray());
                Assert.Equal(rv.AsReadOnlySpan<float>().ToArray(), ov.AsReadOnlySpan<float>().ToArray());
            }
        }
    }

    [Fact]
    public void AReWrittenOffloadedSlotJoinsItsNewValues()
    {
        using CpuBackend backend = new();
        using FrameKvCache offloaded = new(backend, layers: 1, maxFrames: 2, offload: true);
        offloaded.Set(0, 0, Slot(2, 4, 1f), Slot(2, 4, -1f));
        offloaded.Set(0, 1, Slot(2, 4, 5f), Slot(2, 4, -5f));
        offloaded.Set(0, 0, Slot(2, 4, 9f), Slot(2, 4, -9f));

        (Tensor keys, Tensor values) = offloaded.JoinPrefix(0, 1);
        using (keys) using (values)
        {
            Assert.Equal(9f, keys.AsReadOnlySpan<float>()[0]);
            Assert.Equal(-9f, values.AsReadOnlySpan<float>()[0]);
            Assert.Equal(5f, keys.AsReadOnlySpan<float>()[8]);
        }
    }

    [Fact]
    public void OffloadIsOffByDefault()
    {
        using CpuBackend backend = new();
        using FrameKvCache cache = new(backend, layers: 1, maxFrames: 1);
        Assert.False(cache.Offloaded);
    }
}

/// <summary>The auto mode's boundary and the host refusal: a resident cache is chosen only when the same check after the placement passes, and an
/// offloaded cache the host cannot hold is refused before a frame runs.</summary>
public sealed class FastFramesOffloadBoundaryTests
{
    private const long Mb = 1L << 20;

    [Fact]
    public void AResidentCacheFitsExactlyBesideTheWindowTheActivationAllowanceAndTheMarginAndNotOneByteLess()
    {
        long need = 100 * Mb, window = 50 * Mb, margin = 25 * Mb, room = need + window + margin + FastFramesPipeline.DefaultStreamingHeadroomBytes;
        Assert.True(FastFramesPipeline.ResidentCacheFits(freeBytes: room, windowBytes: window, marginBytes: margin, kvNeedBytes: need));
        Assert.False(FastFramesPipeline.ResidentCacheFits(freeBytes: room - 1, windowBytes: window, marginBytes: margin, kvNeedBytes: need));
    }

    [Fact]
    public void ThePlacementHeadroomIsTheCacheNeedPlusTheActivationAllowancePlusTheWindowPlusTheMarginUnlessOverridden()
    {
        const long need = 100 * Mb, window = 50 * Mb, margin = 25 * Mb;
        Assert.Equal(need + FastFramesPipeline.DefaultStreamingHeadroomBytes + window + margin,
            FastFramesPipeline.PlacementHeadroomBytes(need, window, margin, overrideBytes: null));
        Assert.Equal(1L << 30, FastFramesPipeline.DefaultStreamingHeadroomBytes);
        Assert.Equal(7 * Mb, FastFramesPipeline.PlacementHeadroomBytes(kvNeedBytes: 1, windowBytes: 0, marginBytes: 1, overrideBytes: 7 * Mb));
    }

    [Fact]
    public void TheMarginIsOneWidestBlock()
    {
        Assert.Equal(670 * Mb, FastFramesPipeline.PlacementMarginBytes(widestBlockBytes: 670 * Mb));
    }

    /// <summary>The host holds the rows in the storage dtype and, when that is narrower than the branches write, every layer's last pair as written;
    /// no join staging. S at 81 frames on CUDA (F16 rows under F32 branches) holds about 5.8 GiB, against the 12.2 GiB of F32 slots and one block's
    /// staging before; L (F16 both) holds its 26 GiB cache and nothing beside it. The device keeps two blocks' rows in the storage dtype.</summary>
    [Fact]
    public void TheHostNeedIsTheCacheInItsStorageDtypePlusTheLastPairsAsWritten()
    {
        long sRows = 2L * 30 * 21 * 1560 * 1536 * 2, sLastPairs = 2L * 30 * 1560 * 1536 * 4;
        Assert.Equal(sRows + sLastPairs, FrameKvCache.OffloadedHostBytes(30, 21, 1560, 1536, DType.F16, DType.F32));
        Assert.Equal(2L * 40 * 21 * 1560 * 5120 * 2, FrameKvCache.OffloadedHostBytes(40, 21, 1560, 5120, DType.F16, DType.F16));
        Assert.Equal(2L * 2 * 21 * 1560 * 5120 * 2, FrameKvCache.OffloadedDeviceBytes(21, 1560, 5120, DType.F16));
        // L's two device buffers are the one block's cache and join the offloaded need reserved before, so its placement is unchanged.
        Assert.Equal(FastFramesPipeline.KvNeedBytes(1, 21, 1560, 5120, DType.F16), FrameKvCache.OffloadedDeviceBytes(21, 1560, 5120, DType.F16));
        // A host with the rows but not the last pairs is refused.
        Assert.Throws<OutOfHostMemoryException>(() =>
            FastFramesPipeline.CheckHostFits("FastFrames S", sRows + sLastPairs, 21, availableBytes: sRows));
    }

    /// <summary>The 4090 run that failed (L, 81 frames, 62.6 GiB RAM, 2 GiB swap full): 48 717 MiB available at the clip's start, a 25 593 MiB
    /// frame cache and 21 streamed blocks of 14 077 MiB per forward (the 28.6 GB DiT read through the page cache). Before, the whole cache was
    /// page-locked and nothing left the streamed blocks room, so every forward re-read them from disk. Now the plan keeps the streamed blocks as
    /// host copies, read once, because the cache, the copies and the 6 GiB reserve fit (39 670 + 6 144 = 45 814 of 48 717 MiB), and the cache
    /// page-locks whole: 2 903 MiB stays free beyond the reserve.</summary>
    [Fact]
    public void TheFailedL81RunKeepsTheStreamedBlocksAsHostCopiesBesideTheWholeCache()
    {
        const long MiB = 1L << 20;
        FastFramesPipeline.OffloadHostPlan plan = FastFramesPipeline.PlanOffloadHost(cacheBytes: 25_593 * MiB, streamedBytes: 14_077 * MiB,
            availableBytes: 48_717 * MiB, totalBytes: 64_102 * MiB, pinnedNowBytes: 0);
        Assert.Equal(25_593 * MiB, plan.PinnedBytes);
        Assert.Equal(14_077 * MiB, plan.StreamedCopyBytes);
        Assert.True(plan.StreamedSetFits);
        Assert.Equal(2_903 * MiB, 48_717 * MiB - FastFramesPipeline.MinPinnedReserveBytes - plan.PinnedBytes - plan.StreamedCopyBytes);
    }

    /// <summary>When the cache and the streamed blocks do not both fit, no copies are kept and the cache page-locks only what leaves the streamed
    /// working set room as page cache, and the plan says so: 40 000 MiB available leaves 33 856 beyond the reserve, short of 39 670, so the pin
    /// is 33 856 - 14 077 = 19 779 MiB.</summary>
    [Fact]
    public void TooLittleMemoryLeavesTheStreamedSetItsPageCacheAndSaysItDoesNotFit()
    {
        const long MiB = 1L << 20;
        FastFramesPipeline.OffloadHostPlan plan = FastFramesPipeline.PlanOffloadHost(25_593 * MiB, 14_077 * MiB, 40_000 * MiB, 64_102 * MiB, 0);
        Assert.Equal(new FastFramesPipeline.OffloadHostPlan(19_779 * MiB, 0, StreamedSetFits: false), plan);
        // Even less: nothing is locked.
        Assert.Equal(0, FastFramesPipeline.PlanOffloadHost(25_593 * MiB, 14_077 * MiB, 18_000 * MiB, 64_102 * MiB, 0).PinnedBytes);
    }

    /// <summary>No streamed blocks (S on the 3060, all resident): the cache page-locks what is available beyond the 6 GiB reserve, at most itself
    /// and at most what half the RAM leaves beside what the process already locks; nothing when the host does not report its memory.</summary>
    [Fact]
    public void WithoutStreamingTheCacheLocksWhatTheReserveAndTheProcessCapLeave()
    {
        const long Gb = 1L << 30;
        Assert.Equal(new FastFramesPipeline.OffloadHostPlan(3 * Gb, 0, true), FastFramesPipeline.PlanOffloadHost(4 * Gb, 0, 9 * Gb, 49 * Gb, 0));
        Assert.Equal(4 * Gb, FastFramesPipeline.PlanOffloadHost(4 * Gb, 0, 20 * Gb, 49 * Gb, 0).PinnedBytes);
        // Another clip holding 30 GB locked leaves 2 GB under the 32 GB process cap.
        Assert.Equal(2 * Gb, FastFramesPipeline.PlanOffloadHost(26 * Gb, 0, 60 * Gb, 64 * Gb, pinnedNowBytes: 30 * Gb).PinnedBytes);
        Assert.Equal(new FastFramesPipeline.OffloadHostPlan(0, 0, true), FastFramesPipeline.PlanOffloadHost(4 * Gb, 0, null, 64 * Gb, 0));
        Assert.Equal(new FastFramesPipeline.OffloadHostPlan(0, 0, false), FastFramesPipeline.PlanOffloadHost(4 * Gb, 1 * Gb, 40 * Gb, null, 0));
    }

    /// <summary>The process-wide accountant: a reservation past the cap is refused and changes nothing; a release returns it.</summary>
    [Fact]
    public void TheProcessWidePinAccountantRefusesPastItsCap()
    {
        // Other tests may lock and release concurrently, so only caps no concurrent figure can cross are used.
        Assert.False(PinnedHostMemory.TryReserve(10, capBytes: 9));
        Assert.True(PinnedHostMemory.TryReserve(10, capBytes: long.MaxValue / 2));
        PinnedHostMemory.Release(10);
        Assert.Equal(32L << 30, PinnedHostMemory.ProcessCapBytes(64L << 30));
        Assert.Equal(0, PinnedHostMemory.ProcessCapBytes(null));
    }

    [Fact]
    public void AutoChoosesOffloadWhenOnlyTheCacheAndWindowWouldFitWithoutTheAllowance()
    {
        // The cache and the window fit the free VRAM, but not the activation allowance the placement keeps as well.
        Assert.False(FastFramesPipeline.ResidentCacheFits(freeBytes: 150 * Mb, windowBytes: 50 * Mb, marginBytes: 0, kvNeedBytes: 100 * Mb));
    }

    [Fact]
    public void AFreeAmountThatFitsTheCacheButNotTheWindowForcesOffload()
    {
        // The cache fits the free VRAM on its own, but the window the placement uploads after it does not: a resident choice would then fail the check.
        Assert.False(FastFramesPipeline.ResidentCacheFits(freeBytes: 6000 * Mb, windowBytes: 3000 * Mb, marginBytes: 0, kvNeedBytes: 5000 * Mb));
    }

    [Fact]
    public void AHostThatHoldsTheOffloadedCacheExactlyPasses()
    {
        FastFramesPipeline.CheckHostFits("FastFrames L", needBytes: 26 * 1024 * Mb, latentFrames: 21, availableBytes: 26 * 1024 * Mb);
    }

    [Fact]
    public void AHostOneByteShortRefusesTheOffloadedCacheBeforeAFrame()
    {
        OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() =>
            FastFramesPipeline.CheckHostFits("FastFrames L", needBytes: 26 * 1024 * Mb, latentFrames: 21, availableBytes: 26 * 1024 * Mb - 1,
                totalBytes: 62 * 1024 * Mb));
        // The SwarmUI extension matches this text (HostMemoryFailure.IsFastFramesHostCacheRefusal), so it stays as it was.
        Assert.Equal("FastFrames L needs 26624 MiB of host memory for the offloaded frame cache (21 latent frames); the host has 26623 MiB available. "
            + "Generate fewer frames, or free host memory first.", error.Message);
        Assert.Equal(26 * 1024 * Mb, error.RequiredBytes);
        Assert.Equal(26 * 1024 * Mb - 1, error.AvailableBytes);
        Assert.Equal(62 * 1024 * Mb, error.TotalBytes);
    }

    [Fact]
    public void AHostWithUnknownMemoryIsNotChecked()
    {
        FastFramesPipeline.CheckHostFits("FastFrames L", needBytes: long.MaxValue, latentFrames: 21, availableBytes: null);
    }
}
