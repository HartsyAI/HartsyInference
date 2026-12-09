using HartsyInference.Engine.Dispatch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Depth Anything 3 through <c>VisionService</c>: what reaches it and what is refused before any load (no weights), and, with <c>HARTSY_DA3_WEIGHTS</c> set, a single image and
/// two views on the CPU.</summary>
public sealed class Da3VisionServiceTests
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
    private const string ComfyVariable = "HARTSY_DA3_COMFY_WEIGHTS";
    private const int Width = 100, Height = 70;

    private static ImageData Scene(bool mirror, int width = Width, int height = Height)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int sx = mirror ? width - 1 - x : x, p = (y * width + x) * 3;
                bool floor = y > height / 2, box = sx > 30 && sx < 55 && y > 25 && y < 50;
                rgb[p] = (byte)(box ? 200 : floor ? 90 + (sx * 7 + y * 3) % 40 : 150 + sx / 2);
                rgb[p + 1] = (byte)(box ? 60 : floor ? 70 + y : 170);
                rgb[p + 2] = (byte)(box ? 50 : floor ? 40 : 210 - y);
            }
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    private static ModelSpec Spec(string id, string? path = null) =>
        new() { Requested = id, Modality = Modality.Vision, Catalog = ModelCatalog.Find(id), LocalPath = path };

    [Fact]
    public async Task ViewsReachDepthAnything3ForDepthOnly()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        VisionBatchRequest views = new() { Images = [Scene(false), Scene(true)], Mode = VisionMode.Depth, Kind = VisionSequenceKind.Views };

        // Depth Anything 3 accepts the views and then needs its checkpoint.
        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(() => engine.Vision.RunViewsAsync(Spec("da3-s"), views));
        Assert.Contains("da3-s", missing.Message);
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.Vision.RunViewsAsync(Spec("da3-s"), views with { Mode = VisionMode.MetricDepth }));
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.Vision.RunViewsAsync(Spec("depth-anything"), views));
    }

    [Fact]
    public async Task MoreViewsThanTheCapAreRefusedBeforeAnyLoad()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        VisionBatchRequest views = new()
        {
            Images = [.. Enumerable.Range(0, Da3Model.MaxViews + 1).Select(_ => Scene(false))], Mode = VisionMode.Depth, Kind = VisionSequenceKind.Views,
        };

        ArgumentException ex = await Assert.ThrowsAsync<ArgumentException>(() => engine.Vision.RunViewsAsync(Spec("da3-s"), views));
        Assert.Contains($"at most {Da3Model.MaxViews}", ex.Message);
    }

    [Fact]
    public async Task ViewsOfDifferentSizesAreRefusedBeforeAnyLoad()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        VisionBatchRequest views = new() { Images = [Scene(false), Scene(false, 80, 60)], Mode = VisionMode.Depth, Kind = VisionSequenceKind.Views };

        ArgumentException ex = await Assert.ThrowsAsync<ArgumentException>(() => engine.Vision.RunViewsAsync(Spec("da3-s"), views));
        Assert.Contains("share one size", ex.Message);
    }

    [RealWeightsFact(WeightsVariable)]
    public async Task ASingleImageGivesRelativeDepthAtItsOwnSizeWithACameraInItsPixels()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");

        VisionResult result = await engine.Vision.RunAsync(Spec("da3-s", Environment.GetEnvironmentVariable(WeightsVariable)),
            new VisionRequest { Image = Scene(false), Mode = VisionMode.Depth });

        Check(result);
    }

    /// <summary>The Comfy-Org repack (split q/k/v, Hugging Face DINOv2 names) through the service: it answers as the official file does.</summary>
    [RealWeightsFact(ComfyVariable, WeightsVariable)]
    public async Task TheComfyRepackAnswersLikeTheOfficialFile()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        VisionRequest request = new() { Image = Scene(false), Mode = VisionMode.Depth };

        VisionResult official = await engine.Vision.RunAsync(Spec("da3-s", Environment.GetEnvironmentVariable(WeightsVariable)), request);
        VisionResult comfy = await engine.Vision.RunAsync(Spec("da3-s", Environment.GetEnvironmentVariable(ComfyVariable)), request);

        Check(comfy);
        Assert.Equal(official.DepthMap!.Values.Data, comfy.DepthMap!.Values.Data);
        Assert.Equal(official.Camera!.WorldToCamera, comfy.Camera!.WorldToCamera);
    }

    [RealWeightsFact(WeightsVariable)]
    public async Task TwoViewsGiveOneResultEachWithTheirOwnCamera()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");

        VisionResult result = await engine.Vision.RunViewsAsync(Spec("da3-s", Environment.GetEnvironmentVariable(WeightsVariable)),
            new VisionBatchRequest { Images = [Scene(false), Scene(true)], Mode = VisionMode.Depth, Kind = VisionSequenceKind.Views });

        Assert.Equal(2, result.Views!.Count);
        foreach (VisionResult view in result.Views) Check(view);
        Assert.NotEqual(result.Views[0].DepthMap!.Values.Data, result.Views[1].DepthMap!.Values.Data);
    }

    // The success path on random SMALL-shaped weights, so it runs on CI: a wide short image (upscaled to 504x14 by the cubic path) and a wider one (shrunk by the area path)
    // reach the model through the service, and the depth, camera and preview come back in the source's own size.
    [Theory]
    [InlineData(144, 4)]    // 504x14 after the long side is scaled up
    [InlineData(2016, 56)]  // 504x14 after the long side is scaled down by area averaging
    public async Task RandomWeights_ASingleImageComesBackAtItsOwnSizeWithScaledIntrinsics(int width, int height)
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        ImageData image = Stripes(width, height, 0);

        VisionResult result = await engine.Vision.RunAsync(RandomSpec(), new VisionRequest { Image = image, Mode = VisionMode.Depth });

        (Da3Prediction expected, int processedWidth, int processedHeight) = Direct([image]);
        Assert.Equal((504, 14), (processedWidth, processedHeight));
        AssertSourceSizedResult(result, expected, 0, width, height);
    }

    [Fact]
    public async Task RandomWeights_TwoViewsComeBackOneResultEachInTheirOwnSize()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        ImageData[] images = [Stripes(144, 4, 0), Stripes(144, 4, 37)];

        VisionResult result = await engine.Vision.RunViewsAsync(RandomSpec(),
            new VisionBatchRequest { Images = images, Mode = VisionMode.Depth, Kind = VisionSequenceKind.Views });

        (Da3Prediction expected, _, _) = Direct(images);
        Assert.Equal(2, result.Views!.Count);
        for (int view = 0; view < 2; view++) AssertSourceSizedResult(result.Views[view], expected, view, 144, 4);
        Assert.NotEqual(result.Views[0].DepthMap!.Values.Data, result.Views[1].DepthMap!.Values.Data);
    }

    [Fact]
    public async Task ACancelledRequestStopsBeforeTheForward()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        using CancellationTokenSource cancel = new();
        cancel.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Vision.RunAsync(RandomSpec(),
            new VisionRequest { Image = Stripes(144, 4, 0), Mode = VisionMode.Depth }, cancel.Token));
    }

    private static ModelSpec RandomSpec() => Spec("da3-s", Da3RandomWeights.SmallCheckpoint());

    private static ImageData Stripes(int width, int height, int shift)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i / 3 % width * 255 / width + shift + i % 3 * 60 + i / (3 * width) * 40) % 256);
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    // The model run directly on the same preprocessing, for the numbers the service must reproduce.
    private static (Da3Prediction Prediction, int Width, int Height) Direct(IReadOnlyList<ImageData> images)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Da3RandomWeights.SmallCheckpoint());
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using Da3Model model = new(Da3Preset.FromWeights(weights));
        model.LoadWeights(weights);
        using Tensor pixels = new Da3Preprocessor().Preprocess([.. images.Select(i => (i.Rgb, i.Width, i.Height))]);
        using CpuBackend backend = new();
        return (model.Forward(backend, pixels), (int)pixels.Shape[3], (int)pixels.Shape[2]);
    }

    private static void AssertSourceSizedResult(VisionResult result, Da3Prediction processed, int view, int width, int height)
    {
        Assert.Equal(VisionDepthKind.Relative, result.DepthMap!.Kind);
        Assert.Equal([height, width], result.DepthMap.Values.Shape);
        Assert.All(result.DepthMap.Values.Data, v => Assert.True(v > 0 && float.IsFinite(v)));
        Assert.Equal((width, height), (result.Image!.Width, result.Image.Height));

        // The depth is the processed map resized bilinearly to the source size.
        float[] plane = processed.Depth.AsSpan(view * processed.Width * processed.Height, processed.Width * processed.Height).ToArray();
        float[] resized = new float[width * height];
        Resample.BilinearPlaneF32(plane, processed.Width, processed.Height, resized, width, height);
        Assert.Equal(resized, result.DepthMap.Values.Data);

        // The camera is the processed one scaled to the source: intrinsics by the size ratio per axis, the pose unchanged.
        Da3Camera camera = processed.Cameras[view];
        VisionCamera actual = result.Camera!;
        double scaleX = (double)width / processed.Width, scaleY = (double)height / processed.Height;
        Assert.Equal((width, height), (actual.Width, actual.Height));
        Assert.Equal(camera.Fx * scaleX, actual.Fx, 6);
        Assert.Equal(camera.Fy * scaleY, actual.Fy, 6);
        Assert.Equal(width / 2.0, actual.Cx, 6);
        Assert.Equal(height / 2.0, actual.Cy, 6);
        Assert.Equal(camera.WorldToCamera, actual.WorldToCamera);
    }

    private static void Check(VisionResult result)
    {
        Assert.Equal(VisionDepthKind.Relative, result.DepthMap!.Kind);
        Assert.Equal([Height, Width], result.DepthMap.Values.Shape);
        Assert.All(result.DepthMap.Values.Data, v => Assert.True(v > 0 && float.IsFinite(v)));
        Assert.Equal((Width, Height), (result.Image!.Width, result.Image.Height));
        VisionCamera camera = result.Camera!;
        Assert.Equal((Width, Height), (camera.Width, camera.Height));
        Assert.Equal(Width / 2.0, camera.Cx, 6);
        Assert.Equal(Height / 2.0, camera.Cy, 6);
        Assert.True(camera.Fx > 0 && camera.Fy > 0);
        Assert.Equal(12, camera.WorldToCamera!.Length);
    }
}
