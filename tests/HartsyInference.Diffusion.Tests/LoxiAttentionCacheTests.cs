using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class LoxiAttentionCacheTests
{
    private const int Tokens = 2;
    private const int Width = 4;

    [Fact]
    public void FourStepHistoryKeepsLocalAnchorsAndRotatesOnlyOnRead()
    {
        using CpuBackend backend = new();
        using LoxiAttentionCache cache = new(backend, Tokens, 2, 2);
        for (int start = 0; start <= 11; start = start == 0 ? 2 : start + 1)
        {
            int count = start == 0 ? 5 : Math.Min(start, 5) + 3;
            using Tensor cos = Filled(count * Tokens, 2, 0);
            using Tensor sin = Filled(count * Tokens, 2, 1);
            for (int step = 0; step < 4; step++)
            {
                int here = step * 100;
                int previous = (step | 1) * 100;
                int[] live = start == 0 ? [here + 90, here, here + 1, here + 50, here + 51] : [here + start, here + start + 50];
                List<int> expected = [];
                if (start > 0)
                {
                    expected.AddRange([here + 90, here]);
                    for (int frame = Math.Max(1, start - 4); frame < start; frame++)
                        expected.Add(previous + frame);
                }
                expected.AddRange(live);
                LoxiAttentionCache.Window window = cache.ForStep(start, step, cos, sin);
                (Tensor keys, Tensor values) = window.Rewrite(backend, Rows(live, 0), Rows(live, 1000));
                using (keys)
                using (values)
                {
                    Assert.Equal(new TensorShape(expected.Count * Tokens, Width), keys.Shape);
                    Assert.Equal(keys.Shape, values.Shape);
                    for (int i = 0; i < keys.ElementCount; i++)
                    {
                        float code = expected[i / (Tokens * Width)] + (i / Width % Tokens) * 0.5f;
                        Assert.Equal(i % 2 == 0 ? -code : code, keys.AsReadOnlySpan<float>()[i]);
                        Assert.Equal(code + 1000, values.AsReadOnlySpan<float>()[i]);
                    }
                }
            }
            int groups = 8 + 2 * Math.Min(4, Math.Max(1, start));
            Assert.Equal(groups * Tokens * Width * 2L * sizeof(float), cache.Bytes);
        }
        cache.Reset();
        Assert.Equal(0, cache.Bytes);
    }

    [Fact]
    public void HalfPrecisionKeysAndValuesSurviveTheFirstPrefixRead()
    {
        using CpuBackend backend = new();
        using LoxiAttentionCache cache = new(backend, 1, 1, 2);
        using Tensor cos = Filled(5, 2, 1);
        using Tensor sin = Filled(5, 2, 0);
        for (int i = 0; i <= 4; i++)
        {
            int rows = i == 4 ? 2 : 5;
            Tensor k = new(new TensorShape(rows, 2), DType.F16);
            Tensor v = new(k.Shape, DType.F16);
            k.AsSpan<Half>().Fill((Half)(i + 1));
            v.AsSpan<Half>().Fill((Half)(10 * (i + 1)));
            (Tensor keys, Tensor values) = cache.ForStep(i == 4 ? 2 : 0, i % 4, cos, sin).Rewrite(backend, k, v);
            using (keys)
            using (values)
            {
                if (i != 4) continue;
                ReadOnlySpan<int> expected = [1, 1, 2, 5, 5];
                for (int j = 0; j < 10; j++)
                {
                    Assert.Equal((Half)expected[j / 2], keys.AsReadOnlySpan<Half>()[j]);
                    Assert.Equal((Half)(10 * expected[j / 2]), values.AsReadOnlySpan<Half>()[j]);
                }
            }
        }
    }

    [Fact]
    public void CancellationAndResetInvalidateThePreviousClip()
    {
        using CpuBackend backend = new();
        using LoxiAttentionCache cache = new(backend, Tokens, 2, 2);
        using Tensor cos = Filled(5 * Tokens, 2, 1);
        using Tensor sin = Filled(5 * Tokens, 2, 0);
        Assert.Throws<InvalidOperationException>(() => cache.ForStep(2, 0, cos, sin));
        LoxiAttentionCache.Window first = cache.ForStep(0, 0, cos, sin);
        Run(first);
        Assert.Throws<InvalidOperationException>(() => Run(first));
        Assert.True(cache.Bytes > 0);
        using CancellationTokenSource cts = new();
        LoxiAttentionCache.Window pending = cache.ForStep(0, 1, cos, sin, cts.Token);
        cts.Cancel();
        Assert.Throws<OperationCanceledException>(() => Run(pending));
        Assert.Equal(0, cache.Bytes);
        LoxiAttentionCache.Window stale = cache.ForStep(0, 0, cos, sin);
        cache.Reset();
        Assert.Throws<InvalidOperationException>(() => Run(stale));
        Run(cache.ForStep(0, 0, cos, sin));
        Assert.Throws<OperationCanceledException>(() => cache.ForStep(0, 1, cos, sin, cts.Token));
        Assert.Equal(0, cache.Bytes);
        cache.Dispose();
        Assert.Throws<ObjectDisposedException>(() => cache.ForStep(0, 1, cos, sin));

        void Run(LoxiAttentionCache.Window window)
        {
            (Tensor keys, Tensor values) = window.Rewrite(backend, Filled(5 * Tokens, Width, 1), Filled(5 * Tokens, Width, 2));
            keys.Dispose();
            values.Dispose();
        }
    }

    [Fact]
    public void InvalidTablesAndMismatchedLiveRowsAreRejected()
    {
        using CpuBackend backend = new();
        using LoxiAttentionCache cache = new(backend, Tokens, 2, 2);
        using Tensor cos = Filled(5 * Tokens, 2, 1);
        using Tensor wrong = Filled(2 * Tokens, 2, 0);
        Assert.Throws<ArgumentException>(() => cache.ForStep(0, 0, cos, wrong));
        LoxiAttentionCache.Window window = cache.ForStep(0, 0, cos, cos);
        Assert.Throws<ArgumentException>(() => window.Rewrite(backend, Filled(5 * Tokens, Width, 1), Filled(2 * Tokens, Width, 2)));
        Assert.Equal(0, cache.Bytes);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void WanBlockMatchesFullRecomputationAcrossTheFirstTwoWindows()
    {
        using CpuBackend backend = new();
        using TinyWanCheckpoint checkpoint = new();
        WanVideoConfig config = new() { NumHeads = TinyWanCheckpoint.Heads, HeadDim = TinyWanCheckpoint.HeadDim };
        WanVideoBlock block = new(config, crossAttnNorm: true);
        block.LoadWeights(checkpoint.Weights, "blocks.0");
        WanRope rope = new(config.HeadDim, 10000, 32);
        const int rows = 5 * Tokens;
        using LoxiAttentionCache cache = new(backend, Tokens, config.NumHeads, config.HeadDim);
        Random random = new(7);
        using Tensor input = IrisZTestData.Random(random, rows, config.InnerDim);
        using Tensor context = IrisZTestData.Random(random, 3, config.InnerDim);
        using Tensor temb = IrisZTestData.Random(random, 1, 6, config.InnerDim);
        using Tensor cos = Filled(rows, config.HeadDim, 0.6f);
        using Tensor sin = Filled(rows, config.HeadDim, 0.8f);
        using Tensor plain = block.Forward(backend, input, context, temb, rope, cos, sin, rows);
        using Tensor first = block.Forward(backend, input, context, temb, rope, cos, sin, rows,
            selfAttnKvRewrite: cache.ForStep(0, 0, cos, sin));
        Assert.True(plain.AsReadOnlySpan<float>().SequenceEqual(first.AsReadOnlySpan<float>()));

        using Tensor nextStep = IrisZTestData.Random(random, rows, config.InnerDim);
        for (int step = 1; step < 4; step++)
        {
            using Tensor other = block.Forward(backend, step == 1 ? nextStep : input, context, temb, rope, cos, sin, rows,
                selfAttnKvRewrite: cache.ForStep(0, step, cos, sin));
        }

        // Step 0 reads its own R and G0 followed by step 1's G1 and the live G2 and D2.
        int group = Tokens * config.InnerDim;
        using Tensor live = IrisZTestData.Random(random, 2 * Tokens, config.InnerDim);
        using Tensor full = new(input.Shape, DType.F32);
        input.AsReadOnlySpan<float>()[..(2 * group)].CopyTo(full.AsSpan<float>());
        nextStep.AsReadOnlySpan<float>().Slice(2 * group, group).CopyTo(full.AsSpan<float>()[(2 * group)..]);
        live.AsReadOnlySpan<float>().CopyTo(full.AsSpan<float>()[(3 * group)..]);
        using Tensor queryCos = Filled(2 * Tokens, config.HeadDim, 0);
        using Tensor querySin = Filled(2 * Tokens, config.HeadDim, 1);
        cos.AsSpan<float>()[(3 * Tokens * config.HeadDim)..].Clear();
        sin.AsSpan<float>()[(3 * Tokens * config.HeadDim)..].Fill(1);
        using Tensor expected = block.Forward(backend, full, context, temb, rope, cos, sin, rows);
        using Tensor actual = block.Forward(backend, live, context, temb, rope, queryCos, querySin, 2 * Tokens,
            selfAttnKvRewrite: cache.ForStep(2, 0, cos, sin));
        for (int i = 0; i < 2 * group; i++)
            Assert.InRange(Math.Abs(expected.AsReadOnlySpan<float>()[3 * group + i] - actual.AsReadOnlySpan<float>()[i]), 0, 1e-5f);
    }

    private static Tensor Rows(int[] groups, int offset)
    {
        Tensor rows = new(new TensorShape(groups.Length * Tokens, Width), DType.F32);
        for (int i = 0; i < groups.Length * Tokens; i++)
            rows.AsSpan<float>().Slice(i * Width, Width).Fill(offset + groups[i / Tokens] + (i % Tokens) * 0.5f);
        return rows;
    }

    private static Tensor Filled(int rows, int width, float value)
    {
        Tensor tensor = new(new TensorShape(rows, width), DType.F32);
        tensor.AsSpan<float>().Fill(value);
        return tensor;
    }
}
