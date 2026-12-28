using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>hartsy vision</c> with a Depth Anything 3 id: the mode the id implies, a model file found by its tensors, and (with <c>HARTSY_DA3_WEIGHTS</c> set) a single image and a
/// folder of views through the CLI dispatch on CPU.</summary>
public sealed class Da3CliTests : IDisposable
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
    private const string MonoVariable = "HARTSY_DA3_MONO_WEIGHTS", MetricVariable = "HARTSY_DA3_METRIC_WEIGHTS";
    private const int Width = 100, Height = 70;

    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-da3-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    [Theory]
    [InlineData("da3-s", "depth")]
    [InlineData("DA3-B", "depth")]
    [InlineData("depth-anything", "depth")]
    [InlineData("da3-mono-l", "depth")]
    [InlineData("da3-metric-l", "metric-depth")]   // the metric model's point is metres
    public void TheModelIdImpliesDepth(string model, string mode) => Assert.Equal(mode, VisionCommand.InferMode(model));

    [Fact]
    public void AModelPathToADepthAnything3FileIsFoundByItsTensors()
    {
        string da3 = Path.Combine(_folder, "da3.safetensors"), other = Path.Combine(_folder, "other.safetensors");
        using (Tensor ray = new(new TensorShape(64, 64, 1, 1), DType.F32))
        using (Tensor norm = new(new TensorShape(768), DType.F32))
        {
            SafeTensorsWriter.Save(da3, new Dictionary<string, Tensor>
            {
                ["model.head.scratch.refinenet1_aux.out_conv.weight"] = ray, ["model.head.norm.weight"] = norm,
            });
            SafeTensorsWriter.Save(other, new Dictionary<string, Tensor> { ["model.head.norm.weight"] = norm });
        }

        Assert.True(VisionCommand.IsDepthAnything3File(da3));
        Assert.False(VisionCommand.IsDepthAnything3File(other));
        Assert.False(VisionCommand.IsDepthAnything3File(Path.Combine(_folder, "missing.safetensors")));
        Assert.False(VisionCommand.IsDepthAnything3File(null));
    }

    [Fact]
    public void AModelPathToASingleViewFileIsFoundByItsTensors()
    {
        string single = Path.Combine(_folder, "single.safetensors");
        using (Tensor sky = new(new TensorShape(32, 128, 3, 3), DType.F32))
        using (Tensor project = new(new TensorShape(256, 1024, 1, 1), DType.F32))
        {
            SafeTensorsWriter.Save(single, new Dictionary<string, Tensor>
            {
                ["model.head.scratch.sky_output_conv2.0.weight"] = sky, ["model.head.projects.0.weight"] = project,
            });
        }

        Assert.True(VisionCommand.IsDepthAnything3File(single));
    }

    [RealWeightsFact(MonoVariable)]
    public async Task MonoGivesRelativeDepthAndASkyMaskAndNoCamera()
    {
        using InferenceEngine engine = new("cpu");

        string dir = await RunAsync(engine, WriteScene("scene.png", mirror: false), Environment.GetEnvironmentVariable(MonoVariable), "da3-mono-l");

        JsonElement root = Result(dir, "");
        Assert.Equal("relative", root.GetProperty("depthKind").GetString(), ignoreCase: true);
        Assert.True(!root.TryGetProperty("camera", out JsonElement camera) || camera.ValueKind == JsonValueKind.Null);
        Assert.Equal(Width * Height, Depth(dir, "").Length);
        Assert.True(File.Exists(Path.Combine(dir, "depth-valid.npy")));
    }

    [RealWeightsFact(MetricVariable)]
    public async Task MetricGivesMetresWithAFocalLength_AndIsRefusedWithoutOne()
    {
        string image = WriteScene("scene.png", mirror: false);
        using InferenceEngine engine = new("cpu");

        string dir = await RunAsync(engine, image, Environment.GetEnvironmentVariable(MetricVariable), "da3-metric-l", focalPx: 120);

        JsonElement root = Result(dir, "");
        Assert.Equal("metricMeters", root.GetProperty("depthKind").GetString(), ignoreCase: true);
        Assert.Equal(120.0, root.GetProperty("camera").GetProperty("fx").GetDouble());
        await Assert.ThrowsAsync<ArgumentException>(() => RunAsync(engine, image, Environment.GetEnvironmentVariable(MetricVariable), "da3-metric-l"));
    }

    [RealWeightsFact(WeightsVariable)]
    public async Task ASingleImageGivesRelativeDepthAndACamera()
    {
        string image = WriteScene("scene.png", mirror: false);
        using InferenceEngine engine = new("cpu");

        string dir = await RunAsync(engine, image);

        JsonElement root = Result(dir, "");
        Assert.Equal("relative", root.GetProperty("depthKind").GetString(), ignoreCase: true);
        Assert.Equal(Width, root.GetProperty("camera").GetProperty("width").GetInt32());
        Assert.Equal(Width * Height, Depth(dir, "").Length);
        Assert.True(File.Exists(Path.Combine(dir, "image.png")));
    }

    [RealWeightsFact(WeightsVariable)]
    public async Task AFolderOfViewsGivesOneDepthAndOneCameraPerView()
    {
        string views = Directory.CreateDirectory(Path.Combine(_folder, "views")).FullName;
        File.Move(WriteScene("v0.png", mirror: false), Path.Combine(views, "v0.png"));
        File.Move(WriteScene("v1.png", mirror: true), Path.Combine(views, "v1.png"));
        using InferenceEngine engine = new("cpu");

        string dir = await RunAsync(engine, views);

        foreach (string prefix in new[] { "view-00.", "view-01." })
        {
            JsonElement camera = Result(dir, prefix).GetProperty("camera");
            Assert.Equal(Width / 2.0, camera.GetProperty("cx").GetDouble(), 6);
            Assert.Equal(12, camera.GetProperty("worldToCamera").GetArrayLength());
            Assert.Equal(Width * Height, Depth(dir, prefix).Length);
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task MemoryPolicyReachesImageAndFolderDispatchBeforeLoading(int views)
    {
        const int width = 144, height = 4;
        string folder = Directory.CreateDirectory(Path.Combine(_folder, "views")).FullName;
        string input = WriteStripes(Path.Combine("views", "one.png"), width, height, 0);
        if (views == 2)
        {
            WriteStripes(Path.Combine("views", "two.png"), width, height, 37);
            input = folder;
        }
        ModelSpec spec = ModelResolver.Resolve("da3-s", Da3RandomWeights.SmallCheckpoint(), Modality.Vision);
        using InferenceEngine engine = new("cpu");
        MemoryPolicy limits = new() { RamLimit = "1MiB", Retention = "unload" };
        MemoryFit forecast = await engine.MemoryEstimation.AssessAsync(spec,
            new MemoryEstimateRequest(width, height, Batch: views) { Memory = limits });
        Assert.Equal(MemoryFitVerdict.Infeasible, forecast.Verdict);
        Assert.Equal(views, forecast.Host!.Vision!.Views);
        ParamState parameters = new(Modality.Vision) { Memory = limits };
        parameters.Put("mode", "depth");
        HartsyInferenceException refusal = await Assert.ThrowsAnyAsync<HartsyInferenceException>(() =>
            GenerationDispatch.RunAsync(engine, spec, input, parameters, _folder, quiet: true, CancellationToken.None));
        Assert.Equal(forecast.Reason, refusal.Message);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    [Fact]
    public async Task MemoryPolicyRefusesUnloadForAnUnsupportedVisionLoader()
    {
        string input = WriteStripes("one.png", 144, 4, 0);
        ModelSpec spec = new() { Requested = "depth-anything", Modality = Modality.Vision };
        using InferenceEngine engine = new("cpu");
        ParamState parameters = new(Modality.Vision) { Memory = new VisionCommand.Settings { Retention = "unload" }.Policy() };
        parameters.Put("mode", "depth");
        NotSupportedException refusal = await Assert.ThrowsAsync<NotSupportedException>(() =>
            GenerationDispatch.RunAsync(engine, spec, input, parameters, _folder, quiet: true, CancellationToken.None));
        Assert.Contains("unload", refusal.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    // The success path on random SMALL-shaped weights, so it runs on CI: a 144x4 image (504x14 once processed) and a folder of two views come back in their own size.
    [Fact]
    public async Task RandomWeights_ASingleImageAndAFolderOfViewsWriteSourceSizedDepthAndCameras()
    {
        const int w = 144, h = 4;
        using InferenceEngine engine = new("cpu");
        string single = await RunAsync(engine, WriteStripes("one.png", w, h, 0), Da3RandomWeights.SmallCheckpoint());

        string views = Directory.CreateDirectory(Path.Combine(_folder, "random-views")).FullName;
        WriteStripes(Path.Combine("random-views", "v0.png"), w, h, 0);
        WriteStripes(Path.Combine("random-views", "v1.png"), w, h, 37);
        string many = await RunAsync(engine, views, Da3RandomWeights.SmallCheckpoint());

        foreach ((string dir, string prefix) in new[] { (single, ""), (many, "view-00."), (many, "view-01.") })
        {
            JsonElement root = Result(dir, prefix);
            Assert.Equal("relative", root.GetProperty("depthKind").GetString(), ignoreCase: true);
            JsonElement camera = root.GetProperty("camera");
            Assert.Equal((w, h), (camera.GetProperty("width").GetInt32(), camera.GetProperty("height").GetInt32()));
            Assert.Equal(w / 2.0, camera.GetProperty("cx").GetDouble(), 6);
            Assert.Equal(h / 2.0, camera.GetProperty("cy").GetDouble(), 6);
            Assert.Equal(12, camera.GetProperty("worldToCamera").GetArrayLength());
            VisionArray depth = VisionArrayCodec.FromNpy(File.ReadAllBytes(Path.Combine(dir, prefix + "depth.npy")));
            Assert.Equal([h, w], depth.Shape);
            Assert.All(depth.Data, v => Assert.True(v > 0 && float.IsFinite(v)));
        }
    }

    private string WriteStripes(string name, int width, int height, int shift)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i / 3 % width * 255 / width + shift + i % 3 * 60 + i / (3 * width) * 40) % 256);
        string path = Path.Combine(_folder, name);
        File.WriteAllBytes(path, PngEncoder.Encode(rgb, width, height));
        return path;
    }

    private async Task<string> RunAsync(InferenceEngine engine, string input, string? weights = null, string model = "da3-s", double? focalPx = null)
    {
        ModelSpec spec = ModelResolver.Resolve(model, weights ?? Environment.GetEnvironmentVariable(WeightsVariable), Modality.Vision);
        ParamState parameters = new(Modality.Vision);
        parameters.Put("mode", VisionCommand.InferMode(model));
        if (focalPx is double focal) parameters.Put("focal-px", focal.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        string output = Directory.CreateDirectory(Path.Combine(_folder, "run-" + Guid.NewGuid().ToString("N"))).FullName;

        await GenerationDispatch.RunAsync(engine, spec, input, parameters, output, quiet: true, CancellationToken.None);

        return Directory.GetDirectories(output).Single();
    }

    private static JsonElement Result(string dir, string prefix) =>
        JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dir, prefix + "result.json"))).RootElement;

    private static float[] Depth(string dir, string prefix)
    {
        VisionArray depth = VisionArrayCodec.FromNpy(File.ReadAllBytes(Path.Combine(dir, prefix + "depth.npy")));
        Assert.Equal([Height, Width], depth.Shape);
        Assert.All(depth.Data, v => Assert.True(v > 0));
        return depth.Data;
    }

    private string WriteScene(string name, bool mirror)
    {
        byte[] rgb = new byte[Width * Height * 3];
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                int sx = mirror ? Width - 1 - x : x, p = (y * Width + x) * 3;
                bool floor = y > Height / 2, box = sx > 30 && sx < 55 && y > 25 && y < 50;
                rgb[p] = (byte)(box ? 200 : floor ? 90 + (sx * 7 + y * 3) % 40 : 150 + sx / 2);
                rgb[p + 1] = (byte)(box ? 60 : floor ? 70 + y : 170);
                rgb[p + 2] = (byte)(box ? 50 : floor ? 40 : 210 - y);
            }

        string path = Path.Combine(_folder, name);
        File.WriteAllBytes(path, PngEncoder.Encode(rgb, Width, Height));
        return path;
    }
}
