using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Utilities;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>PixVid's text-to-video transformer against the unchanged upstream code (Roblox/PixVid, commit 478cfe80) on a random
/// two-layer model under the released key names and dtypes, F32 on the CPU on both sides. Regenerate with
/// <c>tests/python-reference/pixvid/dump_pixvid.py tiny</c>.</summary>
public sealed class PixVidParityTests(ITestOutputHelper output)
{
    private const double Tolerance = 2e-5;

    [Theory]
    [InlineData("uniform", new[] { 600f })]
    [InlineData("uniform", new[] { 600f, 600f, 600f, 600f })]
    [InlineData("frames", new[] { 900f, 400f, 600f, 20f })]
    [InlineData("low", new[] { 20f })]
    public void EveryStageMatchesUpstream(string run, float[] timesteps)
    {
        using CpuBackend backend = new();
        using PixVidReference reference = PixVidReference.Tiny();

        AssertClose(reference.Compare(backend, run, "x", timesteps));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void TheHeadInChunksStillMatchesUpstream(int framesPerChunk)
    {
        using CpuBackend backend = new();
        using PixVidReference reference = PixVidReference.Tiny();

        AssertClose(reference.Compare(backend, "frames", "x", [900f, 400f, 600f, 20f], framesPerChunk));
    }

    [Fact]
    public void TheConfigIsReadFromTheWeights()
    {
        using PixVidReference reference = PixVidReference.Tiny();
        WanVideoConfig config = reference.Config;

        Assert.True(config.PredictsPixels);
        Assert.Equal((256, 2, 2, 64), (config.InnerDim, config.NumHeads, config.NumLayers, config.FfnDim));
        Assert.Equal((3, 3, 3), (config.InChannels, config.OutChannels, config.VaeLatentChannels));
        Assert.Equal((1, 4, 4), config.PatchSize);
        Assert.Equal((1, 1), (config.VaeSpatialCompression, config.VaeTemporalCompression));
        Assert.Equal(256, config.FreqDim);
    }

    /// <summary>Upstream's <c>time_map</c>: the plain calibration, and the one of the 960p model, which pools its input 2x2. Upstream's
    /// pooled gain applies before the pooling, so it is twice the composed input scale.</summary>
    [Fact]
    public void TheNoiseCalibrationMatchesUpstream()
    {
        using PixVidReference reference = PixVidReference.Tiny();
        SnrCalibration pooled = new SnrCalibration(2f).Compose(reference.Calibration);

        AssertCalibration(reference, "uniform", reference.Calibration, [0.6f, 0.6f, 0.6f, 0.6f], 1f);
        AssertCalibration(reference, "frames", reference.Calibration, [0.9f, 0.4f, 0.6f, 0.02f], 1f);
        AssertCalibration(reference, "pool2", pooled, [0.6f, 0.6f, 0.6f, 0.6f], 2f);
    }

    [Fact]
    public void TheColourSpaceMatchesUpstream()
    {
        using PixVidReference reference = PixVidReference.Tiny();
        using Tensor srgb = reference.Get("srgb"), okLab = reference.Get("oklab");
        using Tensor normalized = reference.Get("normalized"), back = reference.Get("denormalized");
        OkLabNormalization normalization = new(reference.Weights["lift.mean"].AsReadOnlySpan<float>(),
            reference.Weights["lift.std"].AsReadOnlySpan<float>());
        int pixels = (int)(srgb.Shape.ElementCount / 3);

        float[] values = new float[3 * pixels];
        OkLab.FromSrgbPlanar(srgb.AsReadOnlySpan<float>(), values, pixels);
        Assert.InRange(PixVidReference.RelativeRms(okLab.AsReadOnlySpan<float>(), values), 0, 1e-6);
        normalization.Normalize(values, pixels);
        Assert.InRange(PixVidReference.RelativeRms(normalized.AsReadOnlySpan<float>(), values), 0, 2e-6);
        normalization.Denormalize(values, pixels);
        OkLab.ToSrgbPlanar(values, values, pixels, clip: false);
        Assert.InRange(PixVidReference.RelativeRms(back.AsReadOnlySpan<float>(), values), 0, 5e-6);
    }

    /// <summary>Upstream's <c>gamut_clamp</c>: the velocity of a prediction clamped to the sRGB range, through the predictor's x0 transform.</summary>
    [Fact]
    public void TheClampedVelocityMatchesUpstream()
    {
        using CpuBackend backend = new();
        using PixVidReference reference = PixVidReference.Tiny();
        using Tensor sample = reference.Get("x"), prediction = reference.Get("wide_x0"), expected = reference.Get("clamped_v");
        OkLabNormalization normalization = new(reference.Weights["lift.mean"].AsReadOnlySpan<float>(),
            reference.Weights["lift.std"].AsReadOnlySpan<float>());

        float[] unclamped = reference.Velocity(backend, sample, PixVidReference.ChannelFirst(prediction), 0.6f);
        float[] actual = reference.Velocity(backend, sample, PixVidReference.ChannelFirst(prediction), 0.6f, (clean, _) =>
        {
            Span<float> values = clean.AsSpan<float>();
            int pixels = values.Length / 3;
            normalization.Denormalize(values, pixels);
            OkLab.ToSrgbPlanar(values, values, pixels, clip: true);
            OkLab.FromSrgbPlanar(values, values, pixels);
            normalization.Normalize(values, pixels);
            return clean;
        });

        Assert.InRange(PixVidReference.RelativeRms(expected.AsReadOnlySpan<float>(), actual), 0, Tolerance);
        Assert.True(PixVidReference.RelativeRms(expected.AsReadOnlySpan<float>(), unclamped) > 0.1, "the clamp changes nothing here");
    }

    private static void AssertCalibration(PixVidReference reference, string run, SnrCalibration calibration, float[] sigmas, float pooling)
    {
        using Tensor scale = reference.Get($"{run}.k"), level = reference.Get($"{run}.tau");
        for (int t = 0; t < sigmas.Length; t++)
        {
            Assert.Equal(scale.AsReadOnlySpan<float>()[t], pooling * calibration.InputScale(sigmas[t]), 5);
            Assert.Equal(level.AsReadOnlySpan<float>()[t], calibration.Sigma(sigmas[t]), 5);
        }
    }

    private void AssertClose(Dictionary<string, double> errors)
    {
        foreach ((string stage, double error) in errors) output.WriteLine($"{stage}: {error:E2}");
        Assert.All(errors, entry => Assert.True(entry.Value <= Tolerance, $"{entry.Key}: {entry.Value:E3} exceeds {Tolerance:E0}"));
    }
}
