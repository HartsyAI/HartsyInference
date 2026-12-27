using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using Xunit;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>Self-consistency of the Duo forward on the H3 stack, on a tiny geometry with random weights. These show that the
/// visibility rules reach the output; they are not parity with upstream Duo (that is the L0/L1 step, against the Python reference).</summary>
public sealed class MiniMaxH3DuoForwardTests
{
    internal const int Hidden = 8, Heads = 2, HeadDim = 96, Inner = Heads * HeadDim, Ffn = 16, TextDim = 5;
    internal const int VideoIn = 96, AudioIn = 32, TimeEmbedDim = 6, TimeEmbedHidden = 8;
    internal const int VideoRowCount = 12, AudioRowCount = 6, TextRowCount = 5;

    [Fact]
    public void CausalReferenceRowsDoNotSeeNoisyRows()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        float[] video = Values(1, VideoRowCount * VideoIn);
        float[] perturbed = (float[])video.Clone();
        // Video row 4 of the layout is packed row 9, a noisy row of time 1.
        for (int c = 0; c < VideoIn; c++)
        {
            perturbed[4 * VideoIn + c] += 0.5f;
        }

        float[] baseline = Run(transformer, backend, layout, DuoAttentionMode.Causal, video);
        float[] changed = Run(transformer, backend, layout, DuoAttentionMode.Causal, perturbed);

        // Reference rows (video rows 0..3) read only reference and shared keys, so a later noisy row cannot reach them.
        AssertRowsEqual(baseline, changed, 0, 4);
        // The noisy row itself does move, so the perturbation is real.
        Assert.True(MaxDiff(baseline, changed, 4, 5) > 1e-4f);
    }

    [Fact]
    public void BidirectionalReferenceRowsSeeNoisyRows()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        float[] video = Values(1, VideoRowCount * VideoIn);
        float[] perturbed = (float[])video.Clone();
        for (int c = 0; c < VideoIn; c++)
        {
            perturbed[4 * VideoIn + c] += 0.5f;
        }

        float[] baseline = Run(transformer, backend, layout, DuoAttentionMode.Bidirectional, video);
        float[] changed = Run(transformer, backend, layout, DuoAttentionMode.Bidirectional, perturbed);

        // With no mask, the reference rows read every key, so the noisy row moves them. The effect is small (one key of 128 in a
        // softmax with small weights), so the bound is "moved at all", not a size; a mask that dropped the key would leave it at exactly zero.
        float moved = MaxDiff(baseline, changed, 0, 4);
        Assert.True(moved > 0f, $"reference rows did not move: {moved}.");
    }

    [Fact]
    public void RoleEmbeddingsAreRefused()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(3, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));

        Assert.Throws<NotSupportedException>(() => transformer.ForwardDuo(backend, layout, DuoAttentionMode.Causal,
            RefinerGroups(), text, video, audio, Times(), roleEmbeddingEnabled: true));
    }

    [Fact]
    public void MissingAudioRowsAreRefusedWhenTheLayoutHasAudio()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(3, VideoRowCount * VideoIn));

        Assert.Throws<ArgumentException>(() => transformer.ForwardDuo(backend, layout, DuoAttentionMode.Causal,
            RefinerGroups(), text, video, audioRows: null, Times()));
    }

    [Fact]
    public void LargeClockPositionsStayFiniteAndCausal()
    {
        // A clock near 1e6 (about 11 hours of 25 ms ticks) must not lose the RoPE angle to double-to-F32 rounding
        // or overflow the path: the output stays finite, and the reference rows still do not see the noisy row.
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        double[] positions = layout.Positions;
        for (int r = 0; r < layout.Length; r++)
        {
            positions[r * 3] += 1_000_000.0;
        }
        float[] video = Values(1, VideoRowCount * VideoIn);
        float[] perturbed = (float[])video.Clone();
        for (int c = 0; c < VideoIn; c++)
        {
            perturbed[4 * VideoIn + c] += 0.5f;
        }

        float[] baseline = Run(transformer, backend, layout, DuoAttentionMode.Causal, video);
        float[] changed = Run(transformer, backend, layout, DuoAttentionMode.Causal, perturbed);

        Assert.All(baseline, value => Assert.True(float.IsFinite(value)));
        AssertRowsEqual(baseline, changed, 0, 4);
    }

    [Fact]
    public void AudioHeadReturnsOneRowPerAudioRowAtItsPatchWidth()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(3, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));

        (Tensor v, Tensor? a) = transformer.ForwardDuo(backend, layout, DuoAttentionMode.Causal, RefinerGroups(), text, video, audio, Times());
        using (v)
        using (a)
        {
            Assert.NotNull(a);
            Assert.Equal(VideoRowCount, (int)v.Shape[0]);
            Assert.Equal(VideoIn, (int)v.Shape[1]);
            Assert.Equal(AudioRowCount, (int)a!.Shape[0]);
            Assert.Equal(AudioIn, (int)a.Shape[1]);
            Assert.All(a.AsSpan<float>().ToArray(), value => Assert.True(float.IsFinite(value)));
        }
    }

    [Fact]
    public void TimeIdBeyondTheGivenTimestepsIsRefused()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(3, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));

        // The layout's noisy rows name timestep 1, so a single timestep is one too few.
        Assert.Throws<ArgumentOutOfRangeException>(() => transformer.ForwardDuo(backend, layout, DuoAttentionMode.Causal,
            RefinerGroups(), text, video, audio, times: [0f]));
    }

    [Fact]
    public void ALayoutWithTextRowsNeedsTextStates_InBothForwards()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor empty = new(new TensorShape(0, TextDim), DType.F32);
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(3, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));
        DuoStreamCache cache = new DuoStreamCache(TestBackends.Cpu, blocks: 1, width: Inner, capacityRows: 4);

        ArgumentException full = Assert.Throws<ArgumentException>(() => transformer.ForwardDuo(backend, layout, DuoAttentionMode.Causal,
            [], empty, video, audio, Times()));
        ArgumentException cached = Assert.Throws<ArgumentException>(() => transformer.ForwardDuoCached(backend, layout, DuoAttentionMode.Causal,
            [], null, video, audio, Times(), cache, commit: false));

        Assert.Equal("textStates", full.ParamName);
        Assert.Equal("textStates", cached.ParamName);
    }

    [Fact]
    public void NoTimestepIsRefusedByTheNameOfTheCallersParameter()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(3, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));

        ArgumentException error = Assert.Throws<ArgumentException>(() => transformer.ForwardDuo(backend, layout, DuoAttentionMode.Causal,
            RefinerGroups(), text, video, audio, times: []));
        Assert.Equal("times", error.ParamName);
    }

    [Fact]
    public void RefinerGroupBeyondTheTextRowsIsRefused()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), Values(3, VideoRowCount * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));
        IReadOnlyList<DuoGroup> tooLong = [new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 0, TextRowCount + 4)];

        Assert.Throws<ArgumentException>(() => transformer.ForwardDuo(backend, layout, DuoAttentionMode.Causal,
            tooLong, text, video, audio, Times()));
    }

    [Fact]
    public void TiledBiasMatchesTheDenseBiasCausal()
    {
        // The dense route (one [S, S] bias) and the tiled route (a [tile, S] bias per query tile) must agree on the same layout.
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        float[] video = Values(1, VideoRowCount * VideoIn);

        float[] dense = Run(transformer, backend, layout, DuoAttentionMode.Causal, video);
        float[] tiled = Run(transformer, backend, layout, DuoAttentionMode.Causal, video, chunkRows: 32);

        Assert.True(MaxDiff(dense, tiled, 0, VideoRowCount) <= 1e-5f, $"tiled differs from dense by {MaxDiff(dense, tiled, 0, VideoRowCount)}.");
    }

    [Fact]
    public void TiledBiasHandlesAPartialLastTileAndBidirectionalMode()
    {
        // 40 does not divide the 128-row layout, so the last tile is 8 rows; the bidirectional mask has no zero tiles.
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        float[] video = Values(1, VideoRowCount * VideoIn);

        float[] dense = Run(transformer, backend, layout, DuoAttentionMode.Bidirectional, video);
        float[] tiled = Run(transformer, backend, layout, DuoAttentionMode.Bidirectional, video, chunkRows: 40);

        Assert.True(MaxDiff(dense, tiled, 0, VideoRowCount) <= 1e-5f, $"tiled differs from dense by {MaxDiff(dense, tiled, 0, VideoRowCount)}.");
    }

    [Theory]
    [InlineData(128, int.MaxValue, false, int.MaxValue)]
    [InlineData(128, 128, false, 128)]
    [InlineData(128, 32, true, 32)]
    [InlineData(128, 40, true, 40)]
    [InlineData(40000, int.MaxValue, true, 1677)]
    [InlineData(40000, 512, true, 512)]
    [InlineData(65536, int.MaxValue, true, 1024)]
    public void RouteIsDenseWhenItFitsAndTiledWithinTheBudgetOtherwise(int seq, int chunkRows, bool tiled, int expectedChunk)
    {
        MiniMaxH3Transformer.DuoRoute route = MiniMaxH3Transformer.ResolveDuoRoute(seq, chunkRows, heads: 1);
        Assert.Equal(tiled, route.Tiled);
        Assert.Equal(expectedChunk, route.ChunkRows);
    }

    [Theory]
    [InlineData(8757, int.MaxValue, int.MaxValue)]
    [InlineData(8758, int.MaxValue, 1094)]
    [InlineData(10120, int.MaxValue, 947)]
    [InlineData(12070, 4096, 794)]
    [InlineData(14020, int.MaxValue, 683)]
    [InlineData(10120, 256, 256)]
    public void PackedRouteCountsAllHeadsAndPreservesSmallerChunks(int seq, int chunkRows, int expected)
    {
        // The park continuation has 10120 rows before adding up to two 1950-row memory blocks.
        MiniMaxH3Transformer.DuoRoute route = MiniMaxH3Transformer.ResolveDuoRoute(seq, chunkRows, heads: 56);
        Assert.Equal(expected, route.ChunkRows);
        Assert.Equal(expected < seq, route.Tiled);
    }

    [Fact]
    public void PackedRouteRejectsInvalidOrUnrepresentableScoreShapes()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => MiniMaxH3Transformer.ResolveDuoRoute(128, 128, heads: 0));
        Assert.Throws<NotSupportedException>(() => MiniMaxH3Transformer.ResolveDuoRoute(int.MaxValue, 128, int.MaxValue));
    }

    [Fact]
    public void RouteRefusesALayoutWhoseBudgetLeavesTooFewTileRows()
    {
        // 2^21 rows: the 256 MiB budget leaves 32 rows per [tile, S] mask, below the 64-row minimum.
        Assert.Throws<NotSupportedException>(() => MiniMaxH3Transformer.ResolveDuoRoute(1 << 21, int.MaxValue, heads: 1));
    }

    [Fact]
    public void TileIntoABufferMatchesTheWholeBiasAndRefusesBadRanges()
    {
        IReadOnlyList<DuoMaskRect> rects = [new DuoMaskRect(0, 6, 0, 3), new DuoMaskRect(2, 6, 3, 6)];
        float[] whole = DuoAttentionBias.Build(rects, 6, 6);
        float[] tile = new float[2 * 6];
        DuoAttentionBias.BuildRowsInto(rects, 6, 2, 2, 6, tile);
        Assert.Equal(whole[12..24], tile);

        // rowStart + rowCount must not be evaluated in a way that overflows.
        Assert.Throws<ArgumentOutOfRangeException>(() => DuoAttentionBias.BuildRowsInto(rects, 6, int.MaxValue, 2, 6, tile));
        Assert.Throws<ArgumentException>(() => DuoAttentionBias.BuildRowsInto(rects, 6, 2, 2, 6, new float[5]));
    }

    [Fact]
    public void ChunkRowsOverrideMustBePositive()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoLayout layout = DuoLayoutBuilder.Build([OneBlock()], DuoRopePolicy.Old);
        Assert.Throws<ArgumentOutOfRangeException>(() => Run(transformer, backend, layout, DuoAttentionMode.Causal, Values(1, VideoRowCount * VideoIn), chunkRows: 0));
    }

    /// <summary>Two layers commit their two groups block by block (each block's rows are sliced as it finishes), so the second layer's history
    /// must be its own, not the first's.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void CachedCurrentRowsMatchTheFullForwardOverTheSameHistory(int layers)
    {
        // The full layout is shared text, reference video, then noisy video. The cached run commits the first two groups, then
        // denoises the noisy rows against that history. Causal masks make the noisy rows the same in both, so they must agree.
        using MiniMaxH3Transformer transformer = Transformer(layers);
        IBackend backend = TestBackends.Cpu;
        float[] times = Times();
        IReadOnlyList<DuoGroup> refiner = [new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 0, 2)];
        float[] videoAll = Values(5, 6 * VideoIn);
        using Tensor text = MakeTensor(new TensorShape(2, TextDim), Values(2, 2 * TextDim));
        using Tensor videoFull = MakeTensor(new TensorShape(6, VideoIn), videoAll);

        DuoLayout full = CachedLayout(
            [new DuoGroup(0, 0, DuoGroupKind.Shared, DuoModality.None, 0, 2), new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 2, 4),
             new DuoGroup(0, 0, DuoGroupKind.Noisy, DuoModality.Video, 4, 8)],
            [1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1], [2, 3, 4, 5, 6, 7], [0, 1], [0, 1], [2], 0);
        (Tensor fullVideo, Tensor? fullAudio) = transformer.ForwardDuo(backend, full, DuoAttentionMode.Causal, refiner, text, videoFull, null, times);
        float[] expected = fullVideo.AsSpan<float>().ToArray();
        fullVideo.Dispose();
        fullAudio?.Dispose();

        DuoLayout prefix = CachedLayout(
            [new DuoGroup(0, 0, DuoGroupKind.Shared, DuoModality.None, 0, 2), new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 2, 4)],
            [1, 1, 0, 0], [0, 0, 0, 0], [2, 3], [0, 1], [0, 1], [], 0);
        DuoStreamCache cache = new DuoStreamCache(TestBackends.Cpu, blocks: layers, width: Inner, capacityRows: 8);
        using Tensor prefixVideo = MakeTensor(new TensorShape(2, VideoIn), videoAll[..(2 * VideoIn)]);
        (Tensor prefixOut, _) = transformer.ForwardDuoCached(backend, prefix, DuoAttentionMode.Causal, refiner, text, prefixVideo, null, times, cache, commit: true);
        prefixOut.Dispose();
        Assert.Equal(4, cache.Length);
        Assert.Equal(2, cache.Groups.Count);
        Assert.All(Enumerable.Range(0, layers), layer => Assert.Equal(2, cache.Store.Count(layer)));

        DuoLayout current = CachedLayout(
            [new DuoGroup(0, 0, DuoGroupKind.Noisy, DuoModality.Video, 0, 4)],
            [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3], [], [], [0], 4);
        using Tensor currentVideo = MakeTensor(new TensorShape(4, VideoIn), videoAll[(2 * VideoIn)..]);
        (Tensor currentOut, _) = transformer.ForwardDuoCached(backend, current, DuoAttentionMode.Causal, [], null, currentVideo, null, times, cache, commit: false);
        float[] got = currentOut.AsSpan<float>().ToArray();
        currentOut.Dispose();

        // The uncommitted forward left the history alone.
        Assert.Equal(4, cache.Length);
        for (int i = 0; i < 4 * VideoIn; i++)
        {
            Assert.True(MathF.Abs(got[i] - expected[2 * VideoIn + i]) <= 1e-5f, $"element {i}: cached {got[i]} vs full {expected[2 * VideoIn + i]}.");
        }
    }

    [Fact]
    public void CachedGroupsThatReadDifferentKeysMatchTheFullForward()
    {
        // Text reads the history and itself, the noisy rows read both and themselves, padding reads only padding: three calls in the cached
        // forward, one biased call in the full one.
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        float[] times = Times();
        IReadOnlyList<DuoGroup> refiner =
            [new DuoGroup(0, 0, DuoGroupKind.Shared, DuoModality.None, 0, 2), new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 2, 4)];
        float[] videoAll = Values(5, 6 * VideoIn);
        using Tensor text = MakeTensor(new TensorShape(4, TextDim), Values(2, 4 * TextDim));
        using Tensor videoFull = MakeTensor(new TensorShape(6, VideoIn), videoAll);
        DuoGroup shared = new(0, 0, DuoGroupKind.Shared, DuoModality.None, 0, 2), reference = new(0, -1, DuoGroupKind.Reference, DuoModality.Video, 2, 4);

        DuoLayout full = CachedLayout(
            [shared, reference, new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 4, 6),
             new DuoGroup(0, 0, DuoGroupKind.Noisy, DuoModality.Video, 6, 10), new DuoGroup(-1, -1, DuoGroupKind.Padding, DuoModality.None, 10, 12)],
            [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, -1, -1], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], [2, 3, 6, 7, 8, 9], [0, 1, 4, 5], [0, 1, 2, 3], [3], 0);
        (Tensor fullVideo, _) = transformer.ForwardDuo(backend, full, DuoAttentionMode.Causal, refiner, text, videoFull, null, times);
        float[] expected = fullVideo.AsSpan<float>().ToArray();
        fullVideo.Dispose();

        DuoStreamCache cache = new DuoStreamCache(TestBackends.Cpu, blocks: 1, width: Inner, capacityRows: 4);
        DuoLayout prefix = CachedLayout([shared, reference], [1, 1, 0, 0], [0, 0, 0, 0], [2, 3], [0, 1], [0, 1], [], 0);
        using Tensor prefixVideo = MakeTensor(new TensorShape(2, VideoIn), videoAll[..(2 * VideoIn)]);
        (Tensor prefixOut, _) = transformer.ForwardDuoCached(backend, prefix, DuoAttentionMode.Causal, refiner, text, prefixVideo, null, times, cache, commit: true);
        prefixOut.Dispose();

        // The group order is not the row order: the plan is built from rows, so this must not matter.
        DuoLayout current = CachedLayout(
            [new DuoGroup(0, 0, DuoGroupKind.Noisy, DuoModality.Video, 2, 6), new DuoGroup(-1, -1, DuoGroupKind.Padding, DuoModality.None, 6, 8),
             new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 0, 2)],
            [1, 1, 0, 0, 0, 0, -1, -1], [0, 0, 1, 1, 1, 1, 0, 0], [2, 3, 4, 5], [0, 1], [2, 3], [0], 4);
        using Tensor currentVideo = MakeTensor(new TensorShape(4, VideoIn), videoAll[(2 * VideoIn)..]);
        (Tensor currentOut, _) = transformer.ForwardDuoCached(backend, current, DuoAttentionMode.Causal, refiner, text, currentVideo, null, times, cache, commit: false);
        float[] got = currentOut.AsSpan<float>().ToArray();
        currentOut.Dispose();

        for (int i = 0; i < 4 * VideoIn; i++)
        {
            Assert.True(MathF.Abs(got[i] - expected[2 * VideoIn + i]) <= 1e-5f, $"element {i}: cached {got[i]} vs full {expected[2 * VideoIn + i]}.");
        }
    }

    [Fact]
    public void CommitBeyondTheCacheCapacityLeavesTheCacheUnchanged()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        float[] times = Times();
        IReadOnlyList<DuoGroup> refiner = [new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 0, 2)];
        float[] videoAll = Values(5, 6 * VideoIn);
        using Tensor text = MakeTensor(new TensorShape(2, TextDim), Values(2, 2 * TextDim));
        DuoLayout prefix = CachedLayout(
            [new DuoGroup(0, 0, DuoGroupKind.Shared, DuoModality.None, 0, 2), new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 2, 4)],
            [1, 1, 0, 0], [0, 0, 0, 0], [2, 3], [0, 1], [0, 1], [], 0);
        DuoStreamCache cache = new DuoStreamCache(TestBackends.Cpu, blocks: 1, width: Inner, capacityRows: 5);
        using Tensor prefixVideo = MakeTensor(new TensorShape(2, VideoIn), videoAll[..(2 * VideoIn)]);
        (Tensor prefixOut, _) = transformer.ForwardDuoCached(backend, prefix, DuoAttentionMode.Causal, refiner, text, prefixVideo, null, times, cache, commit: true);
        prefixOut.Dispose();
        Assert.Equal(4, cache.Length);

        // Two more reference rows would take the cache to 6 of 5. The refusal must leave the cache exactly as it was.
        DuoLayout overflow = CachedLayout(
            [new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 0, 2)],
            [0, 0], [0, 0], [0, 1], [], [], [], 4);
        using Tensor overflowVideo = MakeTensor(new TensorShape(2, VideoIn), videoAll[..(2 * VideoIn)]);
        Assert.Throws<InvalidOperationException>(() => transformer.ForwardDuoCached(backend, overflow, DuoAttentionMode.Causal, [], null,
            overflowVideo, null, times, cache, commit: true));
        Assert.Equal(4, cache.Length);
        Assert.Equal(2, cache.Groups.Count);
    }

    [Fact]
    public void StreamCacheCommitIsAllOrNothing()
    {
        IBackend backend = TestBackends.Cpu;
        using DuoStreamCache cache = new(backend, blocks: 2, width: 4, capacityRows: 3);
        using Tensor keys0 = HeadMajor(2), keys1 = HeadMajor(2), values0 = HeadMajor(2), values1 = HeadMajor(2);
        IReadOnlyList<Tensor> keys = [keys0, keys1], values = [values0, values1];
        IReadOnlyList<DuoGroup> groups = [new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 0, 1)];

        // A group that names rows beyond the tensors is refused, and nothing is appended to either block.
        Assert.Throws<ArgumentException>(() => cache.Commit(keys, values,
            [new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 0, 3)]));
        Assert.Equal(0, cache.Length);
        Assert.Empty(cache.Groups);
        Assert.Equal(0, cache.Store.Count(0));

        // One key tensor for two blocks is refused before anything is touched.
        Assert.Throws<ArgumentException>(() => cache.Commit([keys0], values, groups));
        Assert.Equal(0, cache.Store.Count(1));

        // Two rows fit; a second commit of two more rows does not, and leaves the first commit in place.
        cache.Commit(keys, values, [new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 0, 2)]);
        Assert.Equal(2, cache.Length);
        Assert.Throws<InvalidOperationException>(() => cache.Commit(keys, values,
            [new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 0, 2)]));
        Assert.Equal(2, cache.Length);
        Assert.Equal(1, cache.Store.Count(0));
        Assert.Equal(1, cache.Store.Count(1));
    }

    private static Tensor HeadMajor(int rows) => new(new TensorShape(new long[] { 1, 1, rows, 4 }), DType.F32);

    /// <summary>Slicing each block as the forward finishes it and committing the slices gives the cache a commit of the full rows gives, and a
    /// commit of slices past the capacity leaves the cache as it was.</summary>
    [Fact]
    public void ASlicedCommitHoldsWhatAFullCommitHolds()
    {
        IBackend backend = TestBackends.Cpu;
        IReadOnlyList<DuoGroup> groups =
            [new DuoGroup(0, -1, DuoGroupKind.Reference, DuoModality.Video, 0, 1), new DuoGroup(0, 0, DuoGroupKind.Clean, DuoModality.Audio, 2, 4)];
        using Tensor keys0 = Rows(4, 0f), keys1 = Rows(4, 100f), values0 = Rows(4, 200f), values1 = Rows(4, 300f);
        using DuoStreamCache full = new(backend, blocks: 2, width: 4, capacityRows: 5);
        using DuoStreamCache sliced = new(backend, blocks: 2, width: 4, capacityRows: 5);

        full.Commit([keys0, keys1], [values0, values1], groups);
        sliced.CommitSliced([sliced.SliceGroups(keys0, values0, groups), sliced.SliceGroups(keys1, values1, groups)], groups);

        Assert.Equal(full.Groups, sliced.Groups);
        Assert.Equal(3, sliced.Length);
        for (int b = 0; b < 2; b++)
        {
            (Tensor fullKeys, Tensor fullValues) = full.Store.Join(b, 0, full.Store.Count(b));
            (Tensor slicedKeys, Tensor slicedValues) = sliced.Store.Join(b, 0, sliced.Store.Count(b));
            using (fullKeys)
            using (fullValues)
            using (slicedKeys)
            using (slicedValues)
            {
                Assert.Equal(fullKeys.AsSpan<float>().ToArray(), slicedKeys.AsSpan<float>().ToArray());
                Assert.Equal(fullValues.AsSpan<float>().ToArray(), slicedValues.AsSpan<float>().ToArray());
            }
        }
        // Three more rows pass the five-row capacity: refused, and the cache keeps its first commit.
        Assert.Throws<InvalidOperationException>(() => sliced.CommitSliced(
            [sliced.SliceGroups(keys0, values0, groups), sliced.SliceGroups(keys1, values1, groups)], groups));
        Assert.Equal(3, sliced.Length);
        Assert.Equal(2, sliced.Store.Count(0));
    }

    /// <summary>A head-major <c>[1, 1, rows, 4]</c> tensor whose values count up from <paramref name="first"/>.</summary>
    private static Tensor Rows(int rows, float first)
    {
        Tensor tensor = HeadMajor(rows);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = first + i;
        }
        return tensor;
    }

    [Fact]
    public void CachedForwardRefusesBidirectionalMode()
    {
        using MiniMaxH3Transformer transformer = Transformer();
        IBackend backend = TestBackends.Cpu;
        DuoStreamCache cache = new DuoStreamCache(TestBackends.Cpu, blocks: 1, width: Inner, capacityRows: 8);
        DuoLayout current = CachedLayout(
            [new DuoGroup(0, 0, DuoGroupKind.Noisy, DuoModality.Video, 0, 4)],
            [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3], [], [], [0], 4);
        using Tensor currentVideo = MakeTensor(new TensorShape(4, VideoIn), Values(6, 4 * VideoIn));

        Assert.Throws<NotSupportedException>(() => transformer.ForwardDuoCached(backend, current, DuoAttentionMode.Bidirectional,
            [], null, currentVideo, null, Times(), cache, commit: false));
    }

    /// <summary>A layout over <paramref name="groups"/>, with positions that continue from <paramref name="rowOffset"/> so that a
    /// cached layout and the full layout it splits from carry the same rotary angles for the same rows.</summary>
    internal static DuoLayout CachedLayout(IReadOnlyList<DuoGroup> groups, int[] tags, int[] timeIds, int[] videoRows, int[] textRows,
        int[] textSource, IReadOnlyList<int> noisy, int rowOffset)
    {
        int length = tags.Length;
        double[] positions = new double[length * 3];
        for (int r = 0; r < length; r++)
        {
            int row = rowOffset + r;
            positions[r * 3] = row * 0.5;
            positions[r * 3 + 1] = row % 2;
            positions[r * 3 + 2] = row / 2;
        }
        return new DuoLayout(groups, length, length, positions, tags, timeIds, videoRows, [], textRows, textSource, noisy);
    }

    private static float[] Run(MiniMaxH3Transformer transformer, IBackend backend, DuoLayout layout, DuoAttentionMode mode,
        float[] videoValues, int? chunkRows = null)
    {
        using Tensor text = MakeTensor(new TensorShape(TextRowCount, TextDim), Values(2, TextRowCount * TextDim));
        using Tensor video = MakeTensor(new TensorShape(VideoRowCount, VideoIn), videoValues);
        using Tensor audio = MakeTensor(new TensorShape(AudioRowCount, AudioIn), Values(4, AudioRowCount * AudioIn));
        (Tensor v, Tensor? a) = transformer.ForwardDuo(backend, layout, mode, RefinerGroups(), text, video, audio, Times(),
            chunkRowsOverride: chunkRows);
        float[] result = v.AsSpan<float>().ToArray();
        v.Dispose();
        a?.Dispose();
        return result;
    }

    internal static IReadOnlyList<DuoGroup> RefinerGroups() => [new DuoGroup(0, 0, DuoGroupKind.Text, DuoModality.None, 0, TextRowCount)];

    private static float[] Times() => [0f, 0.7f];

    internal static DuoSampleInput OneBlock() => new()
    {
        SampleId = 7,
        SharedDescriptionRows = 2,
        SharedCueRows = 1,
        Reference = new DuoGrid(1, 4, 4),
        Blocks =
        [
            new DuoBlockInput
            {
                StartMs = 0.0,
                BodyTextRows = 2,
                Video = new DuoGrid(2, 4, 4),
                AudioSteps = 3,
                FrameStartsMs = [0.0, 100.0],
            },
        ],
        CleanBlocks = 0,
        NoisyBlocks = [0],
    };

    /// <summary>The tiny model: <paramref name="layers"/> blocks (block 0 has the same weights at any count), with or without the block
    /// <c>adaln_proj</c> weights.</summary>
    internal static MiniMaxH3Transformer Transformer(int layers = 1, bool blockAdaln = true, Action<Dictionary<string, Tensor>>? edit = null)
    {
        MiniMaxH3Transformer transformer = new(new MiniMaxH3Config
        {
            HiddenSize = Hidden,
            NumLayers = layers,
            TokenRefinerNumLayers = 1,
            NumAttentionHeads = Heads,
            AttentionHeadDim = HeadDim,
            FfnHiddenSize = Ffn,
            LatentsDim = 24,
            HasAudio = true,
            TextDim = TextDim,
            OutputHeadCount = 4,
            TimeEmbedHiddenSize = TimeEmbedHidden,
            TimeEmbedDim = TimeEmbedDim,
        });
        Dictionary<string, Tensor> weights = Weights(layers);
        edit?.Invoke(weights);
        if (!blockAdaln)
        {
            foreach (string key in weights.Keys.Where(k => k.StartsWith("blocks.", StringComparison.Ordinal) && k.Contains(".adaln_proj.", StringComparison.Ordinal)).ToList())
            {
                weights[key].Dispose();
                weights.Remove(key);
            }
        }
        transformer.LoadWeights(weights);
        return transformer;
    }

    /// <summary>The tiny model's weights, owned by the caller.</summary>
    internal static Dictionary<string, Tensor> Weights(int layers = 1)
    {
        Dictionary<string, Tensor> weights = new()
        {
            ["video_patch_proj.weight"] = Weight(Hidden, VideoIn, 10),
            ["audio_patch_proj.weight"] = Weight(Hidden, AudioIn, 11),
            ["condition_proj.weight"] = Weight(Hidden, TextDim, 12),
            ["time_embedder.proj_in.weight"] = Weight(TimeEmbedHidden, 256, 13),
            ["time_embedder.proj_out.weight"] = Weight(TimeEmbedDim, TimeEmbedHidden, 14),
            ["token_refiner.blocks.0.norm1.weight"] = Ones(Hidden),
            ["token_refiner.blocks.0.norm2.weight"] = Ones(Hidden),
            ["token_refiner.blocks.0.attn.qkv_proj.weight"] = Weight(3 * Inner, Hidden, 15),
            ["token_refiner.blocks.0.attn.q_norm.weight"] = Ones(HeadDim),
            ["token_refiner.blocks.0.attn.k_norm.weight"] = Ones(HeadDim),
            ["token_refiner.blocks.0.attn.out_proj.weight"] = Weight(Hidden, Inner, 16),
            ["token_refiner.blocks.0.mlp.fc1.weight"] = Weight(2 * Ffn, Hidden, 17),
            ["token_refiner.blocks.0.mlp.fc2.weight"] = Weight(Hidden, Ffn, 18),
            ["token_refiner.final_norm.weight"] = Ones(Hidden),
            ["blocks.0.norm1.weight"] = Ones(Hidden),
            ["blocks.0.norm2.weight"] = Ones(Hidden),
            ["blocks.0.adaln_proj.linear.weight"] = Weight(6 * Hidden * 3, TimeEmbedDim, 19),
            ["blocks.0.attn.qkv_proj.weight"] = Weight(3 * Inner, Hidden, 20),
            ["blocks.0.attn.q_norm.weight"] = Ones(HeadDim),
            ["blocks.0.attn.k_norm.weight"] = Ones(HeadDim),
            ["blocks.0.attn.out_proj.weight"] = Weight(Hidden, Inner, 21),
            ["blocks.0.mlp.fc1.weight"] = Weight(2 * Ffn, Hidden, 22),
            ["blocks.0.mlp.fc2.weight"] = Weight(Hidden, Ffn, 23),
            ["final_layer.norm.weight"] = Ones(Hidden),
            ["final_layer.adaln_proj.linear.weight"] = Weight(2 * Hidden, TimeEmbedDim, 24),
            ["final_layer.video_out.weight"] = Weight(VideoIn, Hidden, 25),
            ["final_layer.audio_out.weight"] = Weight(AudioIn, Hidden, 26),
        };
        for (int layer = 1; layer < layers; layer++)
        {
            int seed = 100 * layer;
            string p = $"blocks.{layer}";
            weights[$"{p}.norm1.weight"] = Ones(Hidden);
            weights[$"{p}.norm2.weight"] = Ones(Hidden);
            weights[$"{p}.adaln_proj.linear.weight"] = Weight(6 * Hidden * 3, TimeEmbedDim, seed);
            weights[$"{p}.attn.qkv_proj.weight"] = Weight(3 * Inner, Hidden, seed + 1);
            weights[$"{p}.attn.q_norm.weight"] = Ones(HeadDim);
            weights[$"{p}.attn.k_norm.weight"] = Ones(HeadDim);
            weights[$"{p}.attn.out_proj.weight"] = Weight(Hidden, Inner, seed + 2);
            weights[$"{p}.mlp.fc1.weight"] = Weight(2 * Ffn, Hidden, seed + 3);
            weights[$"{p}.mlp.fc2.weight"] = Weight(Hidden, Ffn, seed + 4);
        }
        return weights;
    }

    private static Tensor Weight(int rows, int cols, int seed) => MakeTensor(new TensorShape(rows, cols), Values(seed, rows * cols, 0.2f));

    internal static Tensor MakeTensor(TensorShape shape, float[] values)
    {
        Tensor tensor = new(shape, DType.F32);
        values.AsSpan().CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    internal static float[] Values(int seed, int count, float scale = 1f)
    {
        float[] data = new float[count];
        for (int i = 0; i < count; i++)
        {
            data[i] = scale * MathF.Sin(seed * 1.7f + i * 0.37f);
        }
        return data;
    }

    private static Tensor Ones(int count)
    {
        float[] data = new float[count];
        Array.Fill(data, 1f);
        return MakeTensor(new TensorShape(count), data);
    }

    private static float MaxDiff(float[] a, float[] b, int fromRow, int toRow)
    {
        float max = 0f;
        for (int i = fromRow * VideoIn; i < toRow * VideoIn; i++)
        {
            max = MathF.Max(max, MathF.Abs(a[i] - b[i]));
        }
        return max;
    }

    private static void AssertRowsEqual(float[] a, float[] b, int fromRow, int toRow)
    {
        float diff = MaxDiff(a, b, fromRow, toRow);
        Assert.True(diff <= 1e-6f, $"rows [{fromRow}, {toRow}) differ by {diff}.");
    }
}
