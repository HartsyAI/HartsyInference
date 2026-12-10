using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>Depth Anything 3's single-view models (mono and metric large) on tiny random weights and hand-made tensors, so CI runs them without a checkpoint: the preset read from
/// a checkpoint's shape, the two model classes' refusals, the sky fill's arithmetic, and the whole model's shapes, ranges and per-image independence.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class Da3SingleViewSyntheticTests
{
    private static Da3Preset TinyPreset => new()
    {
        Name = "tiny-single",
        Backbone = new Dinov2Preset { Name = "tiny", HiddenSize = 32, NumLayers = 6, NumHeads = 2, IntermediateSize = 64, ImageSize = 56, PatchSize = 14 } with { FinalNormEps = 1e-5f },
        AltStart = -1, OutLayers = [1, 2, 4, 5], Features = 8, OutChannels = [4, 8, 12, 16], CatToken = false,
    };

    [Fact]
    public void TheSingleViewLargePreset_IsTheMonoAndMetricShape()
    {
        Da3Preset preset = Da3Preset.SingleViewLarge;

        Assert.True(preset.IsSingleView);
        Assert.Equal((1024, 24, 16), (preset.Backbone.HiddenSize, preset.Backbone.NumLayers, preset.Backbone.NumHeads));
        Assert.Equal([4, 11, 17, 23], preset.OutLayers);
        Assert.Equal(256, preset.Features);
        Assert.Equal([256, 512, 1024, 1024], preset.OutChannels);
        Assert.Equal(1024, preset.HeadWidth);   // no cat token: a tap is one normed output
        Assert.DoesNotContain("MONO", preset.Name, StringComparison.OrdinalIgnoreCase);     // the preset is both models' shape: it names neither
        Assert.DoesNotContain("METRIC", preset.Name, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(1e-5f, preset.Backbone.FinalNormEpsilon);
        Assert.False(Da3Preset.Small.IsSingleView);
    }

    [Theory]
    [InlineData("model.", true)]    // official
    [InlineData("model.", false)]   // Comfy-Org repack
    public void FromWeights_ReadsTheSingleViewLargeModelFromItsTensors(string root, bool official)
    {
        Dictionary<string, Tensor> weights = SingleViewLargeStub(root, official, blocks: 24, withSky: true);

        Assert.Equal(Da3Preset.SingleViewLarge.Name, Da3Preset.FromWeights(weights).Name);
        Assert.True(Da3Preset.FromWeights(weights).IsSingleView);
    }

    [Theory]
    [InlineData(24, false)]   // no sky decoder: some other camera-less model
    [InlineData(12, true)]    // not the large size
    public void FromWeights_RefusesACameraLessFileThatIsNotTheSingleViewLarge(int blocks, bool withSky)
    {
        Dictionary<string, Tensor> weights = SingleViewLargeStub("model.", official: true, blocks, withSky);

        Assert.Throws<NotSupportedException>(() => Da3Preset.FromWeights(weights));
    }

    [Fact]
    public void EachModelClassRefusesTheOtherKindOfPreset()
    {
        Assert.Throws<ArgumentException>(() => new Da3Model(Da3Preset.SingleViewLarge));
        Assert.Throws<ArgumentException>(() => new Da3SingleViewModel(Da3Preset.Small));
    }

    [Fact]
    public void Forward_BeforeLoadWeights_Throws()
    {
        Da3SingleViewModel model = new(TinyPreset);
        using CpuBackend backend = new();
        using Tensor pixels = new(new TensorShape(1, 3, 28, 28), DType.F32);

        Assert.Throws<InvalidOperationException>(() => model.Forward(backend, pixels));
    }

    [Fact]
    public void TheModel_RefusesNon32BitWeights()
    {
        Dictionary<string, Tensor> weights = Da3RandomWeights.SingleViewModel(TinyPreset, seed: 3);
        weights["model.backbone.pretrained.norm.weight"] = weights["model.backbone.pretrained.norm.weight"].CastTo(DType.F16);

        Assert.Throws<NotSupportedException>(() => new Da3SingleViewModel(TinyPreset).LoadWeights(weights));
    }

    [Fact]
    public void TheWholeModel_RunsOnRandomWeights_AndEachImageStandsAlone()
    {
        Da3SingleViewModel model = new(TinyPreset);
        model.LoadWeights(Da3RandomWeights.SingleViewModel(TinyPreset, seed: 7));
        using CpuBackend backend = new();
        using Tensor pair = Pixels(new Random(9), 2, 28, 42);

        Da3SingleViewPrediction both = model.Forward(backend, pair);

        Assert.Equal((2, 28, 42), (both.Images, both.Height, both.Width));
        Assert.Equal(2 * 28 * 42, both.Depth.Length);
        Assert.Equal(both.Depth.Length, both.Sky.Length);
        Assert.All(both.Depth, d => Assert.True(d > 0 && float.IsFinite(d)));   // exp of the logits
        Assert.All(both.Sky, s => Assert.True(s >= 0 && float.IsFinite(s)));    // ReLU of the logits
        Assert.True(both.Depth.Max() > both.Depth.Min());                       // the depth head is live

        // No attention crosses images: the second image alone gives the second image's answer.
        using Tensor second = Pixels(new Random(9), 2, 28, 42, keepOnly: 1);
        Da3SingleViewPrediction alone = model.Forward(backend, second);
        Assert.Equal(both.DepthOf(1).ToArray(), alone.DepthOf(0).ToArray(), new FloatTolerance(1e-4f));
        Assert.Equal(both.SkyOf(1).ToArray(), alone.SkyOf(0).ToArray(), new FloatTolerance(1e-4f));
    }

    [Fact]
    public void TheModel_RefusesAnImageThatIsNotAMultipleOfThePatch()
    {
        Da3SingleViewModel model = new(TinyPreset);
        model.LoadWeights(Da3RandomWeights.SingleViewModel(TinyPreset, seed: 7));
        using CpuBackend backend = new();
        using Tensor pixels = new(new TensorShape(1, 3, 30, 42), DType.F32);

        Assert.Throws<ArgumentException>(() => model.Forward(backend, pixels));
    }

    [Fact]
    public void SkyFill_SetsSkyPixelsToTheNinetyNinthPercentileOfTheRest()
    {
        // 200 non-sky pixels with depth 1..200 and 20 sky pixels. Rank 0.99 * 199 = 197.01 of the sorted values 1..200 is 198 + 0.01 * (199 - 198) = 198.01.
        float[] depth = [.. Enumerable.Range(1, 200).Select(i => (float)i), .. Enumerable.Repeat(-5f, 20)];
        float[] sky = [.. Enumerable.Repeat(0.1f, 200), .. Enumerable.Repeat(0.9f, 20)];

        float[] filled = Da3SkyFill.Fill(depth, sky);

        Assert.Equal(depth[..200], filled[..200]);
        Assert.All(filled[200..], v => Assert.Equal(198.01f, v, 3));
        Assert.Equal(-5f, depth[200]);   // the input is not touched
    }

    [Fact]
    public void SkyFill_UsesTheNonSkyThresholdOfPointThree()
    {
        // 0.29 is non-sky, 0.3 is sky.
        float[] depth = [.. Enumerable.Repeat(2f, 30), 7f, 9f];
        float[] sky = [.. Enumerable.Repeat(0f, 30), 0.29f, 0.3f];
        float[] many = [.. Enumerable.Repeat(0f, 30), .. Enumerable.Repeat(0.3f, 12)];

        // Only one sky pixel: below the ten-pixel floor, so nothing changes.
        Assert.Equal(depth, Da3SkyFill.Fill(depth, sky));
        // Twelve sky pixels and thirty non-sky: filled with the percentile of thirty 2s.
        float[] filled = Da3SkyFill.Fill([.. Enumerable.Repeat(2f, 30), .. Enumerable.Repeat(50f, 12)], many);
        Assert.All(filled, v => Assert.Equal(2f, v));
    }

    [Fact]
    public void SkyFill_LeavesTheDepthAloneWhenTooFewPixelsAreOnEitherSide()
    {
        float[] depth = [.. Enumerable.Range(1, 40).Select(i => (float)i)];
        float[] noSky = new float[40];
        float[] allSky = [.. Enumerable.Repeat(1f, 40)];
        float[] fewNonSky = [.. Enumerable.Repeat(1f, 30), .. Enumerable.Repeat(0f, 10)];   // ten non-sky pixels is not more than ten

        Assert.Equal(depth, Da3SkyFill.Fill(depth, noSky));
        Assert.Equal(depth, Da3SkyFill.Fill(depth, allSky));
        Assert.Equal(depth, Da3SkyFill.Fill(depth, fewNonSky));
    }

    [Fact]
    public void SkyFill_RefusesMismatchedLengths() =>
        Assert.Throws<ArgumentException>(() => Da3SkyFill.Fill(new float[4], new float[5]));

    // A file with only the tensors FromWeights reads (their shapes, not their values).
    private static Dictionary<string, Tensor> SingleViewLargeStub(string root, bool official, int blocks, bool withSky)
    {
        string prefix = official ? root + "backbone.pretrained." : root + "backbone.";
        Dictionary<string, Tensor> w = new()
        {
            [prefix + (official ? "cls_token" : "embeddings.cls_token")] = new Tensor(new TensorShape(1, 1, 1024), DType.F32),
        };
        for (int i = 0; i < blocks; i++)
            w[prefix + (official ? $"blocks.{i}.norm1.weight" : $"encoder.layer.{i}.norm1.weight")] = new Tensor(new TensorShape(1), DType.F32);
        if (withSky) w[root + "head.scratch.sky_output_conv2.0.weight"] = new Tensor(new TensorShape(1), DType.F32);
        return w;
    }

    private static Tensor Pixels(Random random, int images, int height, int width, int keepOnly = -1)
    {
        long plane = 3L * height * width;
        float[] all = [.. Enumerable.Range(0, (int)(images * plane)).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        if (keepOnly < 0)
        {
            Tensor tensor = new(new TensorShape(images, 3, height, width), DType.F32);
            all.CopyTo(tensor.AsSpan<float>());
            return tensor;
        }
        Tensor one = new(new TensorShape(1, 3, height, width), DType.F32);
        all.AsSpan((int)(keepOnly * plane), (int)plane).CopyTo(one.AsSpan<float>());
        return one;
    }

    private sealed class FloatTolerance(float tolerance) : IEqualityComparer<float>
    {
        public bool Equals(float x, float y) => Math.Abs(x - y) <= tolerance * Math.Max(1f, Math.Abs(y));
        public int GetHashCode(float obj) => 0;
    }
}
