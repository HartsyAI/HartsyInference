using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed unsafe class Qwen4ExpertPagesTests : IDisposable
{
    private static readonly long Page = Environment.SystemPageSize;
    private readonly string _path = Path.GetTempFileName();

    [Fact]
    public void RoutedCpuMissesComeLastEvenWhenUploadCountersMissThem()
    {
        // Model three packed experts with different quantizations on the down and gate projections.
        int width = Environment.SystemPageSize / 16;
        TensorShape shape = new(width, 256);
        long gate = DType.Q4_K.ComputeByteCount(shape.ElementCount);
        long down = DType.Q8_0.ComputeByteCount(shape.ElementCount);
        long expert = gate * 2 + down;
        using MmapHandle file = Map(3 * expert);
        using Tensor w1 = View(file, 0, shape, DType.Q4_K);
        using Tensor w2 = View(file, gate, shape, DType.Q8_0);
        using Tensor w3 = View(file, gate + down, shape, DType.Q4_K);
        using Tensor g1 = View(file, expert, shape, DType.Q4_K);
        using Tensor g2 = View(file, expert + gate, shape, DType.Q8_0);
        using Tensor g3 = View(file, expert + gate + down, shape, DType.Q4_K);
        using Tensor c1 = View(file, 2 * expert, shape, DType.Q4_K);
        using Tensor c2 = View(file, 2 * expert + gate, shape, DType.Q8_0);
        using Tensor c3 = View(file, 2 * expert + gate + down, shape, DType.Q4_K);
        ExpertKey hot = new(0, 0), gpu = new(0, 1), cold = new(0, 2);
        ExpertWeights[] weights =
        [
            new(hot, new(w1), new(w2), new(w3)), new(gpu, new(g1), new(g2), new(g3)), new(cold, new(c1), new(c2), new(c3)),
        ];
        List<ExpertKey> resolved = [];
        ExpertWeights Resolve(ExpertKey key)
        {
            resolved.Add(key);
            return weights[key.Expert];
        }
        PackedExpertHostRunner host = new(256, width, Resolve);
        using MoeExpertOffload offload = new(new HostExpertCache(expert), host, new DecayedLfuHysteresisPolicy(1, 0.25));
        offload.RegisterLayer(0, 3, Resolve);
        IReadOnlyList<MappedFileRange> all = MappedFilePages.Of(weights.SelectMany(static w => w.Tensors));
        Assert.Equal(new MappedFileRange(file, 0, 3 * expert), Assert.Single(all));
        Assert.Same(all, Qwen4ExpertPages.Order(all, [offload], expert, out _, default));
        Assert.Empty(resolved);
        ExpertCacheBase cache = offload.CacheBase;
        Assert.Equal(1, cache.Prefetch([gpu]));
        List<ExpertKey> missed = [];
        using (cache.AcquireResident([gpu, hot, cold], missed))
        {
            Assert.Equal([hot, cold], missed);
            Assert.Empty(Qwen4ExpertPages.Order(all, [offload], expert, out _, default));
        }
        // Break tied CPU scores by expert index, then verify that this is driven by routes, not file order.
        Assert.Equal([hot, cold], cache.IdleNonresidentRanks()!.Select(static e => e.Key));
        using (cache.AcquireResident([gpu], [])) { }
        using (cache.AcquireResident([gpu, hot], [])) { }
        ExpertCacheStats before = cache.Stats;
        Assert.Equal(0, before.Misses);
        resolved.Clear();
        IReadOnlyList<MappedFileRange> ordered = Qwen4ExpertPages.Order(all, [offload], expert, out long deferred, default);
        Assert.Equal([new MappedFileRange(file, expert, 2 * expert), new MappedFileRange(file, 0, expert)], ordered);
        Assert.Equal(expert, deferred);
        Assert.Equal([hot], resolved);
        Assert.Equal(before, cache.Stats);
        using (cache.AcquireResident([cold], [])) { }
        using (cache.AcquireResident([cold], [])) { }
        Assert.Equal(new MappedFileRange(file, 2 * expert, expert),
            Qwen4ExpertPages.Order(all, [offload], expert, out _, default)[^1]);
        Assert.Same(all, Qwen4ExpertPages.Order(all, [offload], expert - 1, out _, default));
        Assert.Empty(Qwen4ExpertPages.Order(all, [offload], expert, out _, new CancellationToken(true)));
    }

    [Fact]
    public void ColdScanAndLastResortCoverExactlyTheOriginalWholePagesAcrossShards()
    {
        using MmapHandle a = Map(10 * Page);
        using MmapHandle b = MmapHandle.OpenRead(_path);
        MappedFileRange[] all = [new(a, 1, 6 * Page), new(b, 0, 9 * Page)];
        // Two hot projections share a page. Keep both shards independent even when their files match.
        MappedFileRange[] hot = [new(b, Page, 5 * Page), new(a, Page + 1, Page), new(a, 3 * Page - 2, Page)];
        IReadOnlyList<MappedFileRange> ordered = Qwen4ExpertPages.Defer(all, hot, 4 * Page + 1, 8 * Page, out long deferred);
        Assert.Equal(4 * Page, deferred);
        Assert.Equal(8 * Page, ordered.Sum(static r => r.Length));
        Assert.Equal(
        [
            new MappedFileRange(a, 4 * Page, 2 * Page), new(b, 0, Page), new(b, 2 * Page, Page),
            new(a, Page, 2 * Page), new(a, 3 * Page, Page), new(b, Page, Page),
        ], ordered);
        Assert.Same(all, Qwen4ExpertPages.Order(all, [], Page, out long none, default));
        Assert.Equal(0, none);
    }

    [Fact]
    public void DeferredBytesRespectTheMappedWindowAndBothExpertRamLimits()
    {
        const long mib = 1L << 20;
        MemoryPolicy cap = new() { ExpertCacheRam = "3MiB" };
        Assert.Equal(5 * mib, Qwen4ExpertPages.PriorityLimit(5 * mib, null, null));
        Assert.Equal(2 * mib, Qwen4ExpertPages.PriorityLimit(2 * mib, cap, null));
        Assert.Equal(3 * mib, Qwen4ExpertPages.PriorityLimit(5 * mib, cap, null));
        Assert.Equal(3 * mib, Qwen4ExpertPages.PriorityLimit(5 * mib, null, cap));
        Assert.Equal(0, Qwen4ExpertPages.PriorityLimit(5 * mib, cap, new() { ExpertCacheRam = "0" }));
    }

    private MmapHandle Map(long length)
    {
        using (FileStream file = File.OpenWrite(_path)) file.SetLength(length);
        return MmapHandle.OpenRead(_path);
    }

    private static Tensor View(MmapHandle file, long offset, TensorShape shape, DType dtype)
    {
        Tensor tensor = new(file.PointerAt(offset), shape, dtype);
        tensor.SetKeepAlive(file);
        return tensor;
    }

    public void Dispose() => File.Delete(_path);
}
