using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The resident frame cache: one buffer per layer written in place, read by the attention as a leading run of rows, optionally in a
/// narrower dtype than it is written in, with the last pair kept as written for a refinement network.</summary>
public sealed class FastFramesKvPrefixTests
{
    private static Tensor Slot(int tokens, int channels, float fill)
    {
        Tensor t = new(new TensorShape([(long)tokens, channels]), DType.F32);
        for (int i = 0; i < t.AsSpan<float>().Length; i++)
            t.AsSpan<float>()[i] = fill + i * 0.3333f;
        return t;
    }

    [Fact]
    public void AnF16CacheStoresRoundedRowsAndKeepsTheLastPairAsWritten()
    {
        using CpuBackend backend = new();
        using FrameKvCache cache = new(backend, layers: 1, maxFrames: 3, storage: DType.F16);
        Tensor k0 = Slot(2, 4, 1f), v0 = Slot(2, 4, -1f);
        float[] k0Values = k0.AsSpan<float>().ToArray();
        cache.Set(0, 0, k0, v0);
        Tensor k1 = Slot(2, 4, 7f), v1 = Slot(2, 4, -7f);
        cache.Set(0, 1, k1, v1);

        Assert.Equal(DType.F16, cache.Storage);
        // The last pair is the written F32 tensors themselves; an earlier slot is read back from the F16 rows.
        Assert.Same(k1, cache.Keys(0, 1));
        Assert.Same(v1, cache.Values(0, 1));
        Assert.Equal(DType.F16, cache.Keys(0, 0).DType);
        Assert.Equal(k0Values.Select(x => (Half)x).ToArray(), cache.Keys(0, 0).AsSpan<Half>().ToArray());

        (Tensor keys, Tensor values) = cache.JoinPrefix(0, 1);
        using (keys) using (values)
        {
            Assert.Equal(new TensorShape([4L, 4]), keys.Shape);
            Assert.Equal(DType.F16, keys.DType);
            Assert.Equal((Half)7f, keys.AsSpan<Half>()[8]);
            Assert.Equal((Half)(-7f), values.AsSpan<Half>()[8]);
        }
    }

    [Fact]
    public void TheRewriteWritesTheSlotAndHandsTheAttentionTheLeadingRows()
    {
        using CpuBackend backend = new();
        using FrameKvCache cache = new(backend, layers: 2, maxFrames: 4);
        cache.Set(1, 0, Slot(3, 8, 1f), Slot(3, 8, -1f));
        IKvPrefixRewrite rewrite = Assert.IsAssignableFrom<IKvPrefixRewrite>(cache.RewriteFor(1, 1));

        KvPrefix prefix = rewrite.Append(backend, Slot(3, 8, 5f), Slot(3, 8, -5f));

        Assert.Equal(6, prefix.Tokens);
        // The next frame's pass reads one frame more.
        Assert.Equal(9, prefix.NextTokens);
        Assert.Equal(new TensorShape([12L, 8]), prefix.Keys.Shape);
        Assert.Equal(5f, prefix.Keys.AsSpan<float>()[24]);
        Assert.Equal(-1f, prefix.Values.AsSpan<float>()[0]);
        Assert.True(cache.Has(1, 1));
        Assert.False(cache.Has(0, 1));
    }

    [Fact]
    public void TheLastFrameNamesNoNextPrefix()
    {
        using CpuBackend backend = new();
        using FrameKvCache cache = new(backend, layers: 1, maxFrames: 2);
        cache.Set(0, 0, Slot(3, 8, 1f), Slot(3, 8, -1f));
        IKvPrefixRewrite rewrite = Assert.IsAssignableFrom<IKvPrefixRewrite>(cache.RewriteFor(0, 1));

        KvPrefix prefix = rewrite.Append(backend, Slot(3, 8, 5f), Slot(3, 8, -5f));

        Assert.Equal(6, prefix.Tokens);
        Assert.Equal(0, prefix.NextTokens);
    }

    /// <summary>An offloaded cache is read in place too (its staged device rows), and stores in the dtype it is given, as a resident one.</summary>
    [Fact]
    public void AnOffloadedCacheIsAPrefixRewriteAndTakesAStorageDtype()
    {
        using CpuBackend backend = new();
        using FrameKvCache offloaded = new(backend, layers: 1, maxFrames: 2, offload: true, storage: DType.F16);
        Assert.IsAssignableFrom<IKvPrefixRewrite>(offloaded.RewriteFor(0, 0));
        Assert.Equal(DType.F16, offloaded.Storage);
    }

    [Fact]
    public void ARewrittenSlotReplacesItsRowsAndTheReadCopy()
    {
        using CpuBackend backend = new();
        using FrameKvCache cache = new(backend, layers: 1, maxFrames: 2);
        cache.Set(0, 0, Slot(2, 4, 1f), Slot(2, 4, -1f));
        cache.Set(0, 1, Slot(2, 4, 5f), Slot(2, 4, -5f));
        Assert.Equal(1f, cache.Keys(0, 0).AsSpan<float>()[0]);
        cache.Set(0, 0, Slot(2, 4, 9f), Slot(2, 4, -9f));

        Assert.Equal(9f, cache.Keys(0, 0).AsSpan<float>()[0]);
        (Tensor keys, Tensor values) = cache.JoinPrefix(0, 1);
        using (keys) using (values)
        {
            Assert.Equal(9f, keys.AsSpan<float>()[0]);
            Assert.Equal(5f, keys.AsSpan<float>()[8]);
            Assert.Equal(-9f, values.AsSpan<float>()[0]);
        }
    }

    /// <summary>Reading two earlier slots of one layer in turn leaves both reads valid until the layer is written again.</summary>
    [Fact]
    public void TwoEarlierSlotsReadInTurnStayValid()
    {
        using CpuBackend backend = new();
        using FrameKvCache cache = new(backend, layers: 1, maxFrames: 3);
        for (int f = 0; f < 3; f++)
            cache.Set(0, f, Slot(2, 4, 10f * (f + 1)), Slot(2, 4, -10f * (f + 1)));

        Tensor first = cache.Keys(0, 0);
        Tensor second = cache.Keys(0, 1);

        Assert.Equal(10f, first.AsSpan<float>()[0]);
        Assert.Equal(20f, second.AsSpan<float>()[0]);
        Assert.Same(first, cache.Keys(0, 0));
    }

    [Fact]
    public void ASlotOfAnotherDtypeThanF32OrTheStorageIsRefused()
    {
        using CpuBackend backend = new();
        using FrameKvCache cache = new(backend, layers: 1, maxFrames: 2, storage: DType.F16);
        Assert.Throws<ArgumentException>(() => cache.Set(0, 0, new Tensor(new TensorShape([2L, 4]), DType.BF16), new Tensor(new TensorShape([2L, 4]), DType.BF16)));
        Assert.False(cache.Has(0, 0));
    }
}

/// <summary>The cache dtype the Wan transformer picks, against a backend that plans a token-major row shaped like CUDA's cuDNN cast row (F32
/// operands cast to F16 with saturation, half operands read through a view) and against the CPU. Nothing runs; only planning is asked.</summary>
public sealed class FastFramesCacheDTypeTests
{
    [Fact]
    public void F32BranchesOnABackendWhoseRowCastsToF16StoreF16AndTheCpuKeepsF32()
    {
        using TinyWanCheckpoint checkpoint = new();
        using WanVideoTransformer transformer = new(new WanVideoConfig
        {
            NumHeads = TinyWanCheckpoint.Heads, HeadDim = TinyWanCheckpoint.HeadDim, NumLayers = TinyWanCheckpoint.Layers,
            FfnDim = TinyWanCheckpoint.Ffn, InChannels = TinyWanCheckpoint.Channels, OutChannels = TinyWanCheckpoint.Channels,
            VaeLatentChannels = TinyWanCheckpoint.Channels, TextDim = TinyWanCheckpoint.TextDim, FreqDim = TinyWanCheckpoint.FreqDim,
            VaeSpatialCompression = 8,
        });
        transformer.LoadWeights(checkpoint.Weights);
        using CpuBackend cpu = new();

        Assert.Equal(DType.F16, transformer.FrameCacheDType(CastRowPlanner.Create(cpu, castRow: true), tokensPerFrame: 4, maxFrames: 21));
        Assert.Equal(DType.F32, transformer.FrameCacheDType(CastRowPlanner.Create(cpu, castRow: false), tokensPerFrame: 4, maxFrames: 21));
        Assert.Equal(DType.F32, transformer.FrameCacheDType(cpu, tokensPerFrame: 4, maxFrames: 21));
    }

    /// <summary>A CPU backend that serves token-major attention and plans it with one row: a saturating F16 cast row, or an F32 one.</summary>
    public class CastRowPlanner : DispatchProxy
    {
        private CpuBackend? _cpu;
        private IReadOnlyList<AttentionKernelRow>? _rows;

        public static IBackend Create(CpuBackend cpu, bool castRow)
        {
            IBackend backend = DispatchProxy.Create<IBackend, CastRowPlanner>();
            CastRowPlanner proxy = (CastRowPlanner)(object)backend;
            proxy._cpu = cpu;
            AttentionKernelCapability capability = new()
            {
                Id = "test.tokenmajor", Entry = AttentionRoute.TokenMajor,
                QueryTypes = AttentionDTypes.F32 | AttentionDTypes.F16, KvTypes = AttentionDTypes.F32 | AttentionDTypes.F16,
                Layouts = AttentionLayouts.TokenMajor, StridedViews = true,
                Lowering = castRow ? AttentionLowering.Cast : AttentionLowering.None, Saturates = castRow,
            };
            proxy._rows = [new DelegateAttentionRow(capability, null, static (in AttentionCall _) => true, static (in AttentionCall _) => true)];
            return backend;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod!.Name switch
        {
            "get_SupportsTokenMajorAttention" => true,
            nameof(IBackend.PlanAttention) => AttentionPlanner.Plan(_rows!, (AttentionCall)args![0]!),
            _ => targetMethod.Invoke(_cpu, args),
        };
    }
}

/// <summary>The planner's frame-cache need when the resident cache stores narrower than the branches write: S on CUDA stores F16 under F32
/// branches. L, whose branches are F16, keeps the numbers it had.</summary>
public sealed class FastFramesKvPrefixPlanTests
{
    private const long Mb = 1L << 20;

    [Fact]
    public void SOnCudaNeedsTheF16CacheTheF32LastPairsAndOneF32BlockPrefix()
    {
        // 81 frames at 832x480: 21 latent frames of 1560 tokens, 30 blocks of 1536 channels.
        long cache = 2L * 30 * 21 * 1560 * 1536 * 2;
        long lastPairs = 2L * 30 * 1560 * 1536 * 4;
        long prefix = 2L * 21 * 1560 * 1536 * 4;
        Assert.Equal(cache + lastPairs + prefix, FastFramesPipeline.KvNeedBytes(30, 21, 1560, 1536, DType.F16, DType.F32));
        // About 6.5 GiB, against the 11.6 GiB of an F32 cache.
        Assert.InRange(FastFramesPipeline.KvNeedBytes(30, 21, 1560, 1536, DType.F16, DType.F32) / Mb, 6685, 6695);
        Assert.InRange(FastFramesPipeline.KvNeedBytes(30, 21, 1560, 1536, DType.F32) / Mb, 11895, 11905);
    }

    /// <summary>The text K/V cache's gate. S on a 24 GB card at 81 frames: every block resident, 6.5 GiB of frame cache still to be written and
    /// 189 MB of F32 text K/V (30 blocks, 512 tokens, 1536 wide) fit. L on 24 GB streams, so the cache stays off and the placement is as before.
    /// Too little free VRAM keeps it off; a backend that reports no VRAM (the CPU) keeps it.</summary>
    [Fact]
    public void TheTextKvCacheOpensOnlyWhenEveryBlockIsResidentAndItFits()
    {
        long sKv = FastFramesPipeline.KvNeedBytes(30, 21, 1560, 1536, DType.F16, DType.F32);
        long sText = 30L * 2 * 512 * 1536 * 4;
        Assert.True(FastFramesPipeline.TextKvCacheFits(streamed: false, freeBytes: 14_000 * Mb, totalBytes: 24_564 * Mb, sKv, sText));
        Assert.False(FastFramesPipeline.TextKvCacheFits(streamed: true, freeBytes: 14_000 * Mb, totalBytes: 24_564 * Mb, sKv, sText));
        long lText = 40L * 2 * 512 * 5120 * 2;
        Assert.False(FastFramesPipeline.TextKvCacheFits(streamed: true, freeBytes: 6_000 * Mb, totalBytes: 24_564 * Mb,
            FastFramesPipeline.KvNeedBytes(1, 21, 1560, 5120, DType.F16), lText));
        long exact = sKv + FastFramesPipeline.DefaultStreamingHeadroomBytes + sText;
        Assert.True(FastFramesPipeline.TextKvCacheFits(streamed: false, freeBytes: exact, totalBytes: 24_564 * Mb, sKv, sText));
        Assert.False(FastFramesPipeline.TextKvCacheFits(streamed: false, freeBytes: exact - 1, totalBytes: 24_564 * Mb, sKv, sText));
        Assert.True(FastFramesPipeline.TextKvCacheFits(streamed: false, freeBytes: 0, totalBytes: 0, sKv, sText));
    }

    [Fact]
    public void AStorageEqualToTheBranchDtypeKeepsTheEarlierNeed()
    {
        // L: F16 branches, F16 cache, resident and offloaded alike.
        Assert.Equal(FastFramesPipeline.KvNeedBytes(40, 3, 1560, 5120, DType.F16),
            FastFramesPipeline.KvNeedBytes(40, 3, 1560, 5120, DType.F16, DType.F16));
        Assert.Equal(2L * 40 * 3 * 1560 * 5120 * 2 + 2L * 3 * 1560 * 5120 * 2, FastFramesPipeline.KvNeedBytes(40, 3, 1560, 5120, DType.F16));
        Assert.Equal(0, FrameKvCache.LastPairBytes(40, 1560, 5120, DType.F16, DType.F16));
    }
}
