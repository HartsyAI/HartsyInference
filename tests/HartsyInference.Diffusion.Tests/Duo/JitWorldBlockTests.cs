using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using Xunit;
using static HartsyInference.Diffusion.Tests.Duo.MiniMaxH3DuoForwardTests;

namespace HartsyInference.Diffusion.Tests.Duo;

public sealed class JitWorldBlockTests
{
    [Fact]
    public void FirstFrameIsPrivateAndOnlyTargetPatchesSeeLabels()
    {
        JitWorldBlock block = new JitWorldBlock([2, 2, 1], [0, 1, 1, 1, 1],
            [true, true, true, false, false, true, false, false, false, false], 1, true, 2, 2);
        DuoLayout layout = block.Layout;
        Assert.Equal(18, layout.Length);
        Assert.Equal(new[] { 12, 13, 14, 15, 16 }, block.OutputRows);
        Assert.Equal(new[] { 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 1 }, layout.TimeIds);
        Assert.Equal(layout.Positions[12 * 3] - 1, layout.Positions[17 * 3]);
        float[] mask = DuoAttentionBias.Build(block.Attention, layout.Length, layout.Length);
        bool Visible(int q, int k) => mask[q * layout.Length + k] == 0;
        Assert.True(Visible(12, 2) && Visible(12, 4) && Visible(13, 3));
        Assert.False(Visible(13, 4) || Visible(14, 2) || Visible(15, 4));
        Assert.True(Visible(2, 3) && Visible(12, 17) && Visible(17, 17));
        Assert.False(Visible(17, 12) || Visible(2, 4) || Visible(2, 12));
        Assert.True(Visible(0, 5) && Visible(5, 0) && Visible(10, 5) && Visible(12, 10));
        Assert.False(Visible(5, 10) || Visible(5, 2) || Visible(10, 2) || Visible(10, 12));
    }

    [Fact]
    public void ChangingOneLabelAffectsOnlyItsVisibleRowsInOneLayer()
    {
        JitWorldBlock block = new JitWorldBlock([2, 3], [0, 1, 1, 1, 1],
            [false, true, false, true, false], 1, true, 2, 2);
        using CpuBackend backend = new CpuBackend();
        using MiniMaxH3Transformer model = Transformer();
        using Tensor text = MakeTensor(new TensorShape(5, TextDim), Values(31, 5 * TextDim));
        using Tensor video = MakeTensor(new TensorShape(11, VideoIn), Values(32, 11 * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(2, AudioIn), Values(33, 2 * AudioIn));
        using Tensor result = model.ForwardJitWorld(backend, block, text, video, audio, 0.25f);
        using Tensor tiled = model.ForwardJitWorld(backend, block, text, video, audio, 0.25f, chunkRowsOverride: 3);
        Assert.Equal(new TensorShape(5, VideoIn), result.Shape);
        float[] before = result.AsSpan<float>().ToArray();
        float[] other = tiled.AsSpan<float>().ToArray();
        for (int i = 0; i < before.Length; i++)
            Assert.InRange(MathF.Abs(before[i] - other[i]), 0, 1e-5f);

        text.AsSpan<float>()[(2 * TextDim)..].Fill(1f);
        using Tensor changed = model.ForwardJitWorld(backend, block, text, video, audio, 0.25f);
        for (int i = 0; i < 5; i++)
        {
            ReadOnlySpan<float> row = changed.AsSpan<float>().Slice(i * VideoIn, VideoIn);
            Assert.Equal(i % 2 == 0, row.SequenceEqual(before.AsSpan(i * VideoIn, VideoIn)));
        }
        Assert.Throws<ArgumentException>(() => model.ForwardJitWorld(backend, block, text, video, text, 0.5f));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.ForwardJitWorld(backend, block, text, video, audio, float.NaN));
    }

    [Fact]
    public void FourStepSamplingUsesDataVelocityAndFreshNoiseWithoutChangingInputs()
    {
        JitWorldBlock block = new JitWorldBlock([2], [1, 1], [], 1, false, 2, 2);
        using CpuBackend backend = new CpuBackend();
        using MiniMaxH3Transformer model = Transformer();
        using Tensor text = MakeTensor(new TensorShape(2, TextDim), Values(31, 2 * TextDim));
        using Tensor audio = MakeTensor(new TensorShape(2, AudioIn), Values(33, 2 * AudioIn));
        TensorShape shape = new TensorShape(5, VideoIn);
        using Tensor boxes = MakeTensor(shape, Values(32, 5 * VideoIn));
        using Tensor first = MakeTensor(shape, Values(55, 5 * VideoIn));
        using Tensor second = MakeTensor(shape, Values(56, 5 * VideoIn));
        using Tensor third = MakeTensor(shape, Values(57, 5 * VideoIn));
        using Tensor fourth = MakeTensor(shape, Values(58, 5 * VideoIn));
        Tensor[] noise = [first, second, third, fourth];
        float[] expected = first.AsSpan<float>().ToArray();
        float[] time = [0f, 1f - 0.9f, 0.25f, 0.5f];
        using Tensor input = new Tensor(new TensorShape(10, VideoIn), DType.F32);
        boxes.AsSpan<float>().CopyTo(input.AsSpan<float>());
        for (int i = 0; i < time.Length; i++)
        {
            expected.CopyTo(input.AsSpan<float>()[expected.Length..]);
            using Tensor velocity = model.ForwardJitWorld(backend, block, text, input, audio, time[i]);
            for (int j = 0; j < expected.Length; j++)
            {
                expected[j] += (1 - time[i]) * velocity.AsSpan<float>()[j];
                if (i < 3)
                    expected[j] = time[i + 1] * expected[j] + (1 - time[i + 1]) * noise[i + 1].AsSpan<float>()[j];
            }
        }
        using Tensor got = JitWorldSampler.Sample(backend, model, block, text, boxes, audio, null, noise);
        for (int i = 0; i < expected.Length; i++)
            Assert.InRange(MathF.Abs(expected[i] - got.AsSpan<float>()[i]), 0f, 1e-5f);
        Assert.Equal(Values(55, 5 * VideoIn), first.AsSpan<float>().ToArray());
        Assert.Throws<ArgumentException>(() => JitWorldSampler.Sample(backend, model, block, text, boxes, audio, null, noise[..3]));
        Assert.Throws<OperationCanceledException>(() =>
            JitWorldSampler.Sample(backend, model, block, text, boxes, audio, null, noise, new CancellationToken(true)));
    }

    [Fact]
    public void ImmutableMasksKeepDistinctRangesOfTheSameHeightAndTheShortTail()
    {
        DuoMaskRect[] rects = [new(0, 2, 0, 3), new(2, 4, 1, 4), new(4, 5, 3, 5)];
        using CpuBackend backend = new CpuBackend();
        using MiniMaxH3Transformer.DuoTileMasks tiles = new(rects, 5);
        tiles.Prepare(backend, 2, CancellationToken.None);
        Tensor first = tiles.Tile(0, 2);
        Assert.NotSame(first, tiles.Tile(2, 2));
        foreach (int start in new[] { 4, 2, 0, 4, 0 })
        {
            int count = Math.Min(2, 5 - start);
            Assert.Equal(DuoAttentionBias.BuildRows(rects, 5, start, count, 5),
                tiles.Tile(start, count).AsReadOnlySpan<float>().ToArray());
        }
        Assert.Same(first, tiles.Tile(0, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => tiles.Tile(1, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => tiles.Tile(4, 2));
        Assert.Throws<InvalidOperationException>(() => tiles.Prepare(backend, 2, CancellationToken.None));
        using MiniMaxH3Transformer.DuoTileMasks fallback = new(rects, 5);
        Assert.Same(fallback.Tile(0, 2), fallback.Tile(2, 2));
        using MiniMaxH3Transformer.DuoTileMasks interrupted = new(rects, 5);
        Assert.Throws<OperationCanceledException>(() => interrupted.Prepare(backend, 2, new CancellationToken(true)));
    }

    [Fact]
    public void HostCopyBudgetLeavesHeadroomAndRequiresExplicitCapacity()
    {
        const long gib = 1L << 30;
        Assert.Equal(0, MiniMaxH3Transformer.JitSession.CopyBudget(0, 32 * gib));
        Assert.Equal(0, MiniMaxH3Transformer.JitSession.CopyBudget(1024, null));
        Assert.Equal(0, MiniMaxH3Transformer.JitSession.CopyBudget(1024, 6 * gib));
        Assert.Equal(0, MiniMaxH3Transformer.JitSession.CopyBudget(1024, long.MinValue));
        Assert.Equal(gib, MiniMaxH3Transformer.JitSession.CopyBudget(1024, 16 * gib));
        Assert.Equal(9 * gib, MiniMaxH3Transformer.JitSession.CopyBudget(long.MaxValue, 15 * gib));
    }

    [Fact]
    public void MaskReuseRequiresBothBudgetsAndHonoursTheCap()
    {
        const long gib = 1L << 30;
        DeviceMemoryUsage memory = new(11 * gib, 12 * gib, 0, 0, 0, 0);
        MiniMaxH3Config config = new MiniMaxH3Config();
        MiniMaxH3Transformer.DuoRoute route = MiniMaxH3Transformer.ResolveDuoRoute(14020, int.MaxValue, 56);
        Assert.True(MiniMaxH3Transformer.JitSession.CanRetainMasks(memory, 8 * gib, config, 14020, route));
        Assert.False(MiniMaxH3Transformer.JitSession.CanRetainMasks(memory, null, config, 14020, route));
        Assert.False(MiniMaxH3Transformer.JitSession.CanRetainMasks(memory, 4 * gib, config, 14020, route));
        Assert.False(MiniMaxH3Transformer.JitSession.CanRetainMasks(memory, 8 * gib, config, 16000, route));
        Assert.False(MiniMaxH3Transformer.JitSession.CanRetainMasks(memory with { FreeBytes = 8 * gib },
            8 * gib, config, 14020, route));
    }

    [Fact]
    public void StagingBudgetCountsReusablePoolPagesButReservesLiveBuffersAndScores()
    {
        const long gib = 1L << 30;
        MiniMaxH3Config config = new MiniMaxH3Config();
        MiniMaxH3Transformer.DuoRoute route = MiniMaxH3Transformer.ResolveDuoRoute(14020, int.MaxValue, 56);
        DeviceMemoryUsage memory = new(3 * gib, 12 * gib, 8 * gib, gib, 0, 0);
        Assert.True(MiniMaxH3Transformer.JitSession.CanStage(memory, config, 14020, route));
        Assert.False(MiniMaxH3Transformer.JitSession.CanStage(memory with { PoolUsedBytes = 7 * gib }, config, 14020, route));
        Assert.False(MiniMaxH3Transformer.JitSession.CanStage(memory with { PoolUsedBytes = -1 }, config, 14020, route));
        Assert.False(MiniMaxH3Transformer.JitSession.CanStage(default, config, 14020, route));
    }

    [Fact]
    public void RecordingSessionPreservesAllFourTimesAcrossReorderedCallsAndDifferentInputs()
    {
        JitWorldBlock block = new JitWorldBlock([2, 3], [0, 1, 1, 1, 1],
            [false, true, false, true, false], 1, true, 2, 2);
        using CpuBackend backend = new CpuBackend();
        using MiniMaxH3Transformer model = Transformer(layers: 2);
        using MiniMaxH3Transformer.JitSession session = new(model, backend);
        using Tensor text = MakeTensor(new TensorShape(5, TextDim), Values(31, 5 * TextDim));
        using Tensor video = MakeTensor(new TensorShape(11, VideoIn), Values(32, 11 * VideoIn));
        using Tensor audio = MakeTensor(new TensorShape(2, AudioIn), Values(33, 2 * AudioIn));
        foreach (int step in new[] { 0, 1, 2, 3, 2, 0 })
        {
            video.AsSpan<float>()[VideoIn] += 0.1f;
            float time = JitWorldSampler.Time(step);
            using Tensor expected = model.ForwardJitWorld(backend, block, text, video, audio, time, chunkRowsOverride: 3);
            using Tensor result = model.ForwardJitWorld(backend, block, text, video, audio, time,
                chunkRowsOverride: 3, session: session, step: step);
            Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), result.AsReadOnlySpan<float>().ToArray());
        }
        Assert.Throws<ArgumentException>(() => session.Validate(model, backend, 1, 0f, 1f));
        Assert.Throws<ArgumentException>(() => session.Validate(model, backend, 0, 0f, 0.5f));
        using MiniMaxH3Transformer other = Transformer();
        Assert.Throws<ArgumentException>(() => session.Validate(other, backend, 0, 0f, 1f));
        Assert.Throws<OperationCanceledException>(() => model.ForwardJitWorld(backend, block, text, video, audio,
            0f, session: session, step: 0, cancel: new CancellationToken(true)));
        session.Dispose();
        Assert.Throws<ObjectDisposedException>(() => session.Validate(model, backend, 0, 0f, 1f));
    }

    [Fact]
    public void EmptySceneNeedsNoLabelOrMemoryRows()
    {
        JitWorldBlock block = new JitWorldBlock([1], [1], [], 1, false);
        Assert.Equal(3903, block.Layout.Length);
        DuoAttentionBias.ValidateRows(block.Attention, 3903, 3903);
        Assert.Throws<ArgumentException>(() => new JitWorldBlock([1, 1], [1, 1], [], 1, true));
        Assert.Throws<ArgumentException>(() => new JitWorldBlock([0], [], [], 1, false));
        Assert.Throws<ArgumentException>(() => new JitWorldBlock([1], [3], [], 1, false));
    }
}
