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
