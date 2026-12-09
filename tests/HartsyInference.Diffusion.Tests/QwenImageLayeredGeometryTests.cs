using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Schedulers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The geometry rules of Qwen-Image-Layered outside the DiT. Expected values are computed from the upstream formulas
/// (<c>calculate_dimensions</c>, the schedule's linear shift) in float64 numpy/Python, not from the engine.</summary>
public sealed class QwenImageLayeredGeometryTests
{
    [Theory]
    [InlineData(640, 1024, 768, 736, 544)]
    [InlineData(640, 512, 512, 640, 640)]
    [InlineData(1024, 1920, 1080, 1376, 768)]
    [InlineData(640, 1000, 300, 1184, 352)]
    [InlineData(640, 768, 1024, 544, 736)]
    public void Dimensions_MatchCalculateDimensions(int resolution, int sourceW, int sourceH, int width, int height)
    {
        Assert.Equal((width, height), QwenImageLayered.Dimensions(resolution, sourceW, sourceH));
    }

    [Fact]
    public void Dimensions_RefusesAnUnknownBucket()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => QwenImageLayered.Dimensions(768, 512, 512));
    }

    [Fact]
    public void ConditionMu_IsTheRootOfTheTokenRatio()
    {
        Assert.Equal(2.5, QwenImageLayered.ConditionMu(1600), 12);   // 640 px bucket, square: 40 x 40 packed tokens
        Assert.Equal(4.0, QwenImageLayered.ConditionMu(4096), 12);
    }

    [Fact]
    public void LinearShiftOverLinspace_IsTheEnginesStaticShiftRule()
    {
        // numpy: t = linspace(1, 0, 5)[:-1]; mu / (mu + (1/t - 1)) with mu = 2.5
        double[] expected = [1.0, 0.8823529411764707, 0.7142857142857143, 0.45454545454545453, 0.0];
        FlowMatchEulerDiscreteScheduler scheduler = new(shift: (float)QwenImageLayered.ConditionMu(1600));
        scheduler.SetTimesteps(4);
        float[] sigmas = scheduler.Sigmas();
        Assert.Equal(expected.Length, sigmas.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], sigmas[i], 6);
    }

    [Fact]
    public void ForwardRefGrids_AreOneMainGridPerLayerThenTheCondition()
    {
        (int H, int W)[] grids = QwenImageLayered.ForwardRefGrids(3, 4, 6, [(4, 6)]);
        Assert.Equal(new (int, int)[] { (4, 6), (4, 6), (4, 6), (4, 6) }, grids);
        Assert.Throws<ArgumentException>(() => QwenImageLayered.ForwardRefGrids(2, 4, 6, [(4, 6), (4, 6)]));
        Assert.Throws<ArgumentOutOfRangeException>(() => QwenImageLayered.ForwardRefGrids(0, 4, 6, [(4, 6)]));
    }

    [Fact]
    public unsafe void SliceFrame_CutsEachChannelsRowsOfTheStack()
    {
        const int channels = 2, frames = 3, latentH = 2, width = 3;
        Tensor stacked = new(new TensorShape(1, channels, frames * latentH, width), DType.F32);
        Span<float> values = stacked.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
            values[i] = i;

        using Tensor frame = QwenImageLayered.SliceFrame(stacked, 1, latentH);

        Assert.Equal(new TensorShape(1, channels, latentH, width), frame.Shape);
        ReadOnlySpan<float> got = frame.AsSpan<float>();
        for (int c = 0; c < channels; c++)
            for (int i = 0; i < latentH * width; i++)
                Assert.Equal((c * frames * latentH + latentH) * width + i, got[c * latentH * width + i]);
        Assert.Throws<ArgumentOutOfRangeException>(() => QwenImageLayered.SliceFrame(stacked, frames, latentH));
    }
}
