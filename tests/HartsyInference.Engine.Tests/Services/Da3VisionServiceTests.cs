using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Depth Anything 3 through <c>VisionService</c>: what reaches it and what is refused before any load (no weights), and, with <c>HARTSY_DA3_WEIGHTS</c> set, a single image and
/// two views on the CPU.</summary>
public sealed class Da3VisionServiceTests
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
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
