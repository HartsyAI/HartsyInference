using HartsyInference.Core.Imaging;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Depth Anything 3 mono and metric large through <c>VisionService</c>: the result built from a prediction (source size, sky mask, metric scaling, no camera for mono), what is
/// refused before any load (no weights), and, with <c>HARTSY_DA3_MONO_WEIGHTS</c> / <c>HARTSY_DA3_METRIC_WEIGHTS</c> set, a real image on the CPU.</summary>
public sealed class Da3SingleViewServiceTests
{
    private const string MonoVariable = "HARTSY_DA3_MONO_WEIGHTS", MetricVariable = "HARTSY_DA3_METRIC_WEIGHTS";

    private static ImageData Scene(int width = 100, int height = 70)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int p = (y * width + x) * 3;
                bool floor = y > height / 2, box = x > 30 && x < 55 && y > 25 && y < 50;
                rgb[p] = (byte)(box ? 200 : floor ? 90 + (x * 7 + y * 3) % 40 : 150 + x / 2);
                rgb[p + 1] = (byte)(box ? 60 : floor ? 70 + y : 170);
                rgb[p + 2] = (byte)(box ? 50 : floor ? 40 : 210 - y);
            }
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    private static ModelSpec Spec(string id, string? path = null) =>
        new() { Requested = id, Modality = Modality.Vision, Catalog = ModelCatalog.Find(id), LocalPath = path };

    // 42x28: depth 1 + index / 100; the first 100 pixels are sky (logit 0.9), the next 20 sit between the fill threshold and the exported one (0.4), the rest are 0.
    private static Da3SingleViewPrediction Prediction()
    {
        int plane = 42 * 28;
        float[] depth = [.. Enumerable.Range(0, plane).Select(i => 1f + i / 100f)];
        float[] sky = new float[plane];
        for (int i = 0; i < 100; i++) sky[i] = 0.9f;
        for (int i = 100; i < 120; i++) sky[i] = 0.4f;
        return new Da3SingleViewPrediction(depth, sky, 1, 28, 42);
    }

    [Fact]
    public void TheMonoResultIsRelativeDepthWithTheSkyFilledAndMaskedAndNoCamera()
    {
        Da3SingleViewPrediction prediction = Prediction();

        VisionResult result = VisionService.DepthAnything3SingleViewResult(prediction, 42, 28, focalLengthPx: null);

        Assert.Equal(VisionDepthKind.Relative, result.DepthMap!.Kind);
        Assert.Null(result.Camera);
        float[] expected = Da3SkyFill.Fill(prediction.DepthOf(0), prediction.SkyOf(0));
        Assert.Equal(expected, result.DepthMap.Values.Data);
        Assert.NotEqual(prediction.Depth[0], result.DepthMap.Values.Data[0]);   // a sky pixel was filled
        Assert.Equal(prediction.Depth[120], result.DepthMap.Values.Data[120]);  // a non-sky pixel was not
        float[] valid = result.DepthMap.ValidMask!.Data;
        Assert.Equal(0f, valid[99]);   // logit 0.9: sky
        Assert.Equal(1f, valid[100]);  // logit 0.4: filled as sky-ish but not in the exported mask (0.5)
        Assert.Equal(1f, valid[500]);
        Assert.Equal((28, 42), (result.DepthMap.Values.Height, result.DepthMap.Values.Width));
        Assert.Equal((42, 28), (result.Image!.Width, result.Image.Height));
    }

    [Fact]
    public void TheMetricResultScalesCanonicalDepthByTheFocalLengthAtTheProcessedSize()
    {
        // The network ran at 42x28 on an 84x56 image: a focal length of 420 px in the image is 210 px at the processed size, so metres = depth * 210 / 300.
        float[] depth = [.. Enumerable.Repeat(3f, 42 * 28)];
        Da3SingleViewPrediction prediction = new(depth, new float[42 * 28], 1, 28, 42);

        VisionResult result = VisionService.DepthAnything3SingleViewResult(prediction, 84, 56, focalLengthPx: 420);

        Assert.Equal(VisionDepthKind.MetricMeters, result.DepthMap!.Kind);
        Assert.Equal((56, 84), (result.DepthMap.Values.Height, result.DepthMap.Values.Width));
        Assert.All(result.DepthMap.Values.Data, d => Assert.Equal(3f * 210f / 300f, d, 4));
        VisionCamera camera = result.Camera!;
        Assert.Equal((420.0, 420.0, 42.0, 28.0, 84, 56), (camera.Fx, camera.Fy, camera.Cx, camera.Cy, camera.Width, camera.Height));
        Assert.Null(camera.WorldToCamera);   // no pose is predicted
    }

    [Fact]
    public async Task MetricDepthWithoutAFocalLengthIsRefusedBeforeAnyLoad()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");

        ArgumentException ex = await Assert.ThrowsAsync<ArgumentException>(
            () => engine.Vision.RunAsync(Spec("da3-metric-l"), new VisionRequest { Image = Scene(), Mode = VisionMode.MetricDepth }));
        Assert.Contains("focal length", ex.Message);
        await Assert.ThrowsAsync<ArgumentException>(
            () => engine.Vision.RunAsync(Spec("da3-metric-l"), new VisionRequest { Image = Scene(), Mode = VisionMode.MetricDepth, FocalLengthPx = 0 }));
        await Assert.ThrowsAsync<ArgumentException>(
            () => engine.Vision.RunAsync(Spec("da3-metric-l"), new VisionRequest { Image = Scene(), Mode = VisionMode.MetricDepth, FocalLengthPx = double.NaN }));
    }

    [Fact]
    public async Task MetricDepthFromTheMonoRowIsRefused()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");

        NotSupportedException ex = await Assert.ThrowsAsync<NotSupportedException>(
            () => engine.Vision.RunAsync(Spec("da3-mono-l"), new VisionRequest { Image = Scene(), Mode = VisionMode.MetricDepth, FocalLengthPx = 500 }));
        Assert.Contains("da3-metric-l", ex.Message);
    }

    [Theory]
    [InlineData("da3-mono-l")]
    [InlineData("da3-metric-l")]
    public async Task SeveralImagesAreNotViewsOfOneScene(string id)
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        VisionBatchRequest views = new() { Images = [Scene(), Scene()], Mode = VisionMode.Depth, Kind = VisionSequenceKind.Views };

        NotSupportedException ex = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Vision.RunViewsAsync(Spec(id), views));
        Assert.Contains("one image at a time", ex.Message);
    }

    [Fact]
    public async Task MonoDepthNeedsTheCheckpointAfterTheRequestIsAccepted()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");

        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(
            () => engine.Vision.RunAsync(Spec("da3-mono-l"), new VisionRequest { Image = Scene(), Mode = VisionMode.Depth }));
        Assert.Contains("da3-mono-l", missing.Message);
    }

    [Fact]
    public async Task MetricNeedsTheCheckpointOnlyOnceTheFocalLengthIsGiven_AndDepthModeIsTheMonoModels()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        ModelSpec metric = Spec("da3-metric-l");

        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(
            () => engine.Vision.RunAsync(metric, new VisionRequest { Image = Scene(), Mode = VisionMode.MetricDepth, FocalLengthPx = 500 }));
        Assert.Contains("da3-metric-l", missing.Message);
        NotSupportedException depthMode = await Assert.ThrowsAsync<NotSupportedException>(
            () => engine.Vision.RunAsync(metric, new VisionRequest { Image = Scene(), Mode = VisionMode.Depth }));
        Assert.Contains("MetricDepth", depthMode.Message);
    }

    [RealWeightsFact(MonoVariable)]
    public async Task MonoOnARealImage_GivesRelativeDepthAtItsOwnSizeWithASkyMaskAndNoCamera()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        ImageData image = Scene();

        VisionResult result = await engine.Vision.RunAsync(Spec("da3-mono-l", Environment.GetEnvironmentVariable(MonoVariable)), new VisionRequest { Image = image, Mode = VisionMode.Depth });

        Assert.Equal(VisionDepthKind.Relative, result.DepthMap!.Kind);
        Assert.Equal((image.Height, image.Width), (result.DepthMap.Values.Height, result.DepthMap.Values.Width));
        Assert.All(result.DepthMap.Values.Data, d => Assert.True(d > 0 && float.IsFinite(d)));
        Assert.Equal(image.Width * image.Height, result.DepthMap.ValidMask!.Data.Length);
        Assert.All(result.DepthMap.ValidMask.Data, v => Assert.True(v is 0f or 1f));
        Assert.Null(result.Camera);
        Assert.Equal((image.Width, image.Height), (result.Image!.Width, result.Image.Height));
    }

    [RealWeightsFact(MetricVariable)]
    public async Task MetricOnARealImage_GivesMetresScaledByTheCallersFocalLength()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        ImageData image = Scene();
        ModelSpec spec = Spec("da3-metric-l", Environment.GetEnvironmentVariable(MetricVariable));

        VisionResult near = await engine.Vision.RunAsync(spec, new VisionRequest { Image = image, Mode = VisionMode.MetricDepth, FocalLengthPx = 120 });
        VisionResult far = await engine.Vision.RunAsync(spec, new VisionRequest { Image = image, Mode = VisionMode.MetricDepth, FocalLengthPx = 240 });

        Assert.Equal(VisionDepthKind.MetricMeters, near.DepthMap!.Kind);
        Assert.Equal(120.0, near.Camera!.Fx);
        Assert.All(near.DepthMap.Values.Data, d => Assert.True(d > 0 && float.IsFinite(d)));
        // Metres are linear in the focal length (focal * depth / 300 at the processed size): doubling it doubles every pixel.
        for (int i = 0; i < near.DepthMap.Values.Data.Length; i += 97)
            Assert.Equal(near.DepthMap.Values.Data[i] * 2f, far.DepthMap!.Values.Data[i], 3);
    }
}
