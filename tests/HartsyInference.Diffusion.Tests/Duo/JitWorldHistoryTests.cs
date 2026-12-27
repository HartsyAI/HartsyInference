using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using Xunit;
using static HartsyInference.Diffusion.Tests.Duo.MiniMaxH3DuoForwardTests;

namespace HartsyInference.Diffusion.Tests.Duo;

public sealed class JitWorldHistoryTests
{
    private static JitWorldBlock Previous() => new JitWorldBlock([2, 1], [1, 0, 1],
        [true, false, true, false, true], 1, true, 2, 2);

    private static JitWorldBlock Current() => new JitWorldBlock([1, 1], [1, 1],
        [false, true, true, false, false], 1, true, 2, 2);

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void EveryQueryObeysTemporalAndRegionalVisibility(int count)
    {
        JitWorldBlock block = new JitWorldBlock(Previous(), Current(), count);
        DuoLayout layout = block.Layout;
        int rows = 30 + count * 5;
        Assert.Equal(rows, layout.Length);
        Assert.Equal(Enumerable.Range(24, 5), block.OutputRows);
        Assert.Equal(new[] { 0, 1, 2, 15, 16 }, layout.TextRows);
        Assert.Equal(Enumerable.Range(0, 5), layout.TextSourceRows);
        Assert.Equal(new[] { 8, 9, 22, 23 }, layout.AudioRows);
        Assert.Equal(Enumerable.Range(0, rows), layout.VideoRows.Concat(layout.AudioRows).Concat(layout.TextRows).Order());
        Assert.All(layout.TimeIds[10..15], id => Assert.Equal(0, id));
        Assert.All(layout.TimeIds[24..29], id => Assert.Equal(3, id));
        Assert.All(layout.TimeIds[29..], id => Assert.Equal(1, id));
        Assert.False(DuoMask.Visible(block.Prompts[0], block.Prompts[2], DuoAttentionMode.Causal, refiner: true));
        const double span = 17 * 5.0 / 3;
        const double origin = 3 + span;
        double Time(int i) => layout.Positions[i * 3];
        Assert.Equal(origin, Time(10), 9);
        Assert.Equal(origin + span, Time(24), 9);
        Assert.Equal(origin - 1, Time(29), 9);
        Assert.Equal(origin - 2, Time(15), 9);
        for (int i = 0; i < count * 5; i++)
            Assert.Equal(Time(10 + i % 5) + (i / 5 - 3) * span, Time(30 + i), 9);

        float[] mask = DuoAttentionBias.Build(block.Attention, rows, rows);
        for (int q = 0; q < rows; q++)
        {
            for (int k = 0; k < rows; k++)
            {
                bool expected = q switch
                {
                    2 or 16 or 29 => q == k,
                    < 8 => k < 8 && k != 2,
                    < 10 => k < 10 && k != 2,
                    < 15 => k < 15 && (k != 2 || q % 2 == 0),
                    < 22 => k is >= 15 and < 22 and not 16,
                    < 24 => k is >= 15 and < 24 and not 16,
                    < 29 => k >= 10 && (k != 16 || q is 25 or 26),
                    _ => k >= 30 && (q - 30) / 5 == (k - 30) / 5,
                };
                Assert.Equal(expected, mask[q * rows + k] == 0);
            }
        }
    }

    [Fact]
    public void RejectsNestedWindowsAndExcessHistory()
    {
        JitWorldBlock a = Previous();
        JitWorldBlock b = Current();
        Assert.Throws<ArgumentOutOfRangeException>(() => new JitWorldBlock(a, b, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => new JitWorldBlock(a, b, -1));
        Assert.Throws<ArgumentException>(() => new JitWorldBlock(new JitWorldBlock(a, b, 0), b, 0));
        Assert.Throws<ArgumentException>(() => new JitWorldBlock(a, new JitWorldBlock([1], [1], [], 1, false, 2, 4), 0));
    }

    [Fact]
    public void ContinuationUsesCleanAndRetrievedRowsWithoutMutatingThem()
    {
        using CpuBackend cpu = new CpuBackend();
        using MiniMaxH3Transformer model = Transformer();
        JitWorldBlock block = new JitWorldBlock(Previous(), Current(), 1);
        using Tensor text = MakeTensor(new TensorShape(5, TextDim), Values(31, 5 * TextDim));
        using Tensor audio = MakeTensor(new TensorShape(4, AudioIn), Values(33, 4 * AudioIn));
        using Tensor frame = MakeTensor(new TensorShape(1, VideoIn), Values(34, VideoIn));
        Tensor Rows(int seed) => MakeTensor(new TensorShape(5, VideoIn), Values(seed, 5 * VideoIn));
        using Tensor boxes = Rows(32);
        using Tensor prior = Rows(35);
        using Tensor clean = Rows(36);
        using Tensor older = Rows(37);
        using Tensor first = Rows(55);
        using Tensor second = Rows(56);
        using Tensor third = Rows(57);
        using Tensor fourth = Rows(58);
        Tensor[] noise = [first, second, third, fourth];
        Tensor Draw(Tensor? previous, Tensor? cached, Tensor[]? memory) =>
            JitWorldSampler.Sample(cpu, model, block, text, boxes, audio, frame, noise,
                previousBoxes: previous, clean: cached, history: memory);
        Assert.Throws<ArgumentException>(() => Draw(null, clean, [older]));
        Assert.Throws<ArgumentException>(() => Draw(prior, null, [older]));
        Assert.Throws<ArgumentException>(() => Draw(prior, clean, []));
        Assert.Throws<ArgumentException>(() => Draw(prior, clean, [frame]));
        using Tensor baseline = Draw(prior, clean, [older]);
        using Tensor otherClean = Draw(prior, boxes, [older]);
        using Tensor otherHistory = Draw(prior, clean, [boxes]);
        float[] result = baseline.AsReadOnlySpan<float>().ToArray();
        Assert.All(result, x => Assert.True(float.IsFinite(x)));
        Assert.False(result.AsSpan().SequenceEqual(otherClean.AsReadOnlySpan<float>()));
        Assert.False(result.AsSpan().SequenceEqual(otherHistory.AsReadOnlySpan<float>()));
        Assert.Equal(Values(36, 5 * VideoIn), clean.AsReadOnlySpan<float>().ToArray());
        Assert.Equal(Values(37, 5 * VideoIn), older.AsReadOnlySpan<float>().ToArray());
    }
}
