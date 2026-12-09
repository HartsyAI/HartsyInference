using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>hartsy vision</c> with a Depth Anything 3 id: the mode the id implies, a model file found by its tensors, and (with <c>HARTSY_DA3_WEIGHTS</c> set) a single image and a
/// folder of views through the CLI dispatch on CPU.</summary>
public sealed class Da3CliTests : IDisposable
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
    private const int Width = 100, Height = 70;

    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-da3-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    [Theory]
    [InlineData("da3-s", "depth")]
    [InlineData("DA3-B", "depth")]
    [InlineData("depth-anything", "depth")]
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

    private async Task<string> RunAsync(InferenceEngine engine, string input)
    {
        ModelSpec spec = ModelResolver.Resolve("da3-s", Environment.GetEnvironmentVariable(WeightsVariable), Modality.Vision);
        ParamState parameters = new(Modality.Vision);
        parameters.Put("mode", VisionCommand.InferMode("da3-s"));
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
