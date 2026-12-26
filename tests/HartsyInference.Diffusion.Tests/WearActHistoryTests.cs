using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class WearActHistoryTests
{
    private const int Width = 12;
    private const int Tokens = 2;

    [Fact]
    public void EveryReferenceCountPinsTheFirstCleanBlockAndRollsTheLastFourFrames()
    {
        using CpuBackend backend = new();
        WanRope rope = new(Width, 10000, 32);
        for (int refs = 1; refs <= 8; refs++)
        {
            using WearActHistory history = new(backend, rope, 1, Tokens, 1, refs, 93);
            int[] garment = Enumerable.Range(0, refs).ToArray();
            Check(history.Prime(), garment, [], garment);
            for (int index = 0; index < 12; index++)
            {
                int next = refs + 2 * index;
                int[] prefix = [.. garment, .. Enumerable.Range(refs, 2 * index).Where(f => f < refs + 2 || f >= next - 4)];
                long expectedBytes = prefix.Length * Tokens * Width * sizeof(float) * 2;
                for (int step = 0; step < (index == 0 ? 4 : 2); step++)
                {
                    int[] noisy = [next + 100, next + 101];
                    int[] current = step == 0 ? [.. noisy, next + 200, next + 201] : noisy;
                    int[] positions = Enumerable.Range(0, current.Length).Select(i => prefix.Length + i % 2).ToArray();
                    Check(history.Denoise(index, step == 0), current, prefix, positions);
                    Assert.Equal(expectedBytes, history.Bytes);
                }
                Check(history.Commit(index), [next, next + 1], [], [0, 1]);
            }
        }

        void Check(WearActHistory.Window pass, int[] current, int[] prefix, int[] positions)
        {
            using WearActHistory.Window window = pass;
            (Tensor k, Tensor v) = window.Rewrite(backend, Values(current), Values(current, 300));
            using Tensor keys = k, values = v;
            int[] all = [.. prefix, .. current];
            using Tensor rawValues = Values(all, 300);
            Assert.Equal(rawValues.AsReadOnlySpan<float>().ToArray(), values.AsReadOnlySpan<float>().ToArray());
            int[] times = [.. Enumerable.Range(0, prefix.Length), .. positions];
            for (int i = 0; i < times.Length; i++)
            {
                int offset = i * Tokens * Width;
                float x = all[i];
                Assert.InRange(Math.Abs(keys.AsReadOnlySpan<float>()[offset] - x * (Math.Cos(times[i]) - Math.Sin(times[i]))), 0, 0.0001);
            }
            for (int i = 0; i < positions.Length; i++)
            {
                int offset = i * Tokens * Width;
                Assert.Equal(Math.Cos(positions[i]), window.Cos.AsReadOnlySpan<float>()[offset], 5);
                Assert.Equal(Math.Sin(positions[i]), window.Sin.AsReadOnlySpan<float>()[offset], 5);
            }
        }
    }

    [Fact]
    public void RejectsGapsStaleWindowsPrecisionChangesAndCancelledCallsAndRestartsCleanly()
    {
        using CpuBackend backend = new();
        using WearActHistory history = new(backend, new WanRope(Width, 10000, 32), 1, Tokens, 1, 1, 1);
        Assert.Throws<InvalidOperationException>(() => history.Denoise(0, true));
        using WearActHistory.Window stale = history.Prime();
        using WearActHistory.Window prime = history.Prime();
        Apply(prime);
        Assert.Throws<InvalidOperationException>(() => history.Prime());
        Assert.Throws<InvalidOperationException>(() => Apply(stale));
        Assert.True(history.Bytes > 0);
        using WearActHistory.Window read = history.Denoise(0, false);
        Assert.Throws<ArgumentException>(() => Apply(read, DType.F16));
        Assert.Equal(0, history.Bytes);
        using WearActHistory.Window restart = history.Prime();
        Apply(restart);
        using CancellationTokenSource cancel = new();
        using WearActHistory.Window cancelled = history.Commit(0, cancel.Token);
        cancel.Cancel();
        Assert.Throws<OperationCanceledException>(() => Apply(cancelled));
        Assert.Equal(0, history.Bytes);
        using WearActHistory.Window again = history.Prime();
        Apply(again);
        using WearActHistory.Window final = history.Commit(0);
        Apply(final);
        Assert.Throws<ArgumentOutOfRangeException>(() => history.Commit(1));
        Assert.Throws<InvalidOperationException>(() => history.Commit(0));

        void Apply(WearActHistory.Window pass, DType? dtype = null)
        {
            (Tensor k, Tensor v) = pass.Rewrite(backend, new Tensor(new TensorShape(Tokens, Width), dtype ?? DType.F32), new Tensor(new TensorShape(Tokens, Width), dtype ?? DType.F32));
            k.Dispose();
            v.Dispose();
        }
    }

    [Fact]
    public void WanBlockMatchesFullAttentionAfterEviction()
    {
        using CpuBackend backend = new();
        using TinyWanCheckpoint checkpoint = new();
        WanVideoConfig config = new() { NumHeads = TinyWanCheckpoint.Heads, HeadDim = TinyWanCheckpoint.HeadDim };
        WanVideoBlock block = new(config, crossAttnNorm: true);
        block.LoadWeights(checkpoint.Weights, "blocks.0");
        WanRope rope = new(config.HeadDim, 10000, 32);
        using WearActHistory history = new(backend, rope, 1, Tokens, config.NumHeads, 1, 37);
        Random random = new(23);
        using Tensor context = IrisZTestData.Random(random, 3, config.InnerDim);
        using Tensor temb = IrisZTestData.Random(random, 1, 6, config.InnerDim);
        using Tensor full = new(new TensorShape(11 * Tokens, config.InnerDim), DType.F32);
        int offset = 0;
        Save(history.Prime(), 1, true);
        for (int i = 0; i < 4; i++) Save(history.Commit(i), 2, i != 1);
        using WearActHistory.Window window = history.Denoise(4, true);
        using Tensor live = IrisZTestData.Random(random, 4 * Tokens, config.InnerDim);
        live.AsReadOnlySpan<float>().CopyTo(full.AsSpan<float>()[offset..]);
        (Tensor cos, Tensor sin) = rope.BuildCosSin([0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 8], 1, Tokens);
        using Tensor allCos = cos, allSin = sin;
        using Tensor expected = block.Forward(backend, full, context, temb, rope, cos, sin, 11 * Tokens);
        using Tensor actual = block.Forward(backend, live, context, temb, rope, window.Cos, window.Sin, 4 * Tokens, selfAttnKvRewrite: window);
        for (int i = 0; i < actual.AsReadOnlySpan<float>().Length; i++)
            Assert.InRange(Math.Abs(expected.AsReadOnlySpan<float>()[offset + i] - actual.AsReadOnlySpan<float>()[i]), 0, 1e-5f);

        void Save(WearActHistory.Window pass, int frames, bool retain)
        {
            using WearActHistory.Window call = pass;
            using Tensor x = IrisZTestData.Random(random, frames * Tokens, config.InnerDim);
            using Tensor y = block.Forward(backend, x, context, temb, rope, call.Cos, call.Sin, frames * Tokens, selfAttnKvRewrite: call);
            if (!retain) return;
            x.AsReadOnlySpan<float>().CopyTo(full.AsSpan<float>()[offset..]);
            offset += x.AsReadOnlySpan<float>().Length;
        }
    }

    private static Tensor Values(int[] frames, int add = 0)
    {
        Tensor result = new(new TensorShape(frames.Length * Tokens, Width), DType.F32);
        for (int i = 0; i < frames.Length; i++)
            result.AsSpan<float>().Slice(i * Tokens * Width, Tokens * Width).Fill(add + frames[i]);
        return result;
    }
}
