using System.Text.Json;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Core.Imaging;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Tests;
using HartsyInference.Vision.Codec;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>hartsy vision</c> with a BiRefNet id: the mode the id implies and, with <c>BIREFNET_GENERAL_PATH</c> or <c>BIREFNET_V2LITE_PATH</c> set,
/// both cutout modes through the CLI dispatch on CPU.</summary>
public sealed class BiRefNetCliTests : IDisposable
{
    private const int Width = 96, Height = 64;

    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-birefnet-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    [Theory]
    [InlineData("birefnet")]
    [InlineData("BiRefNet-Lucida")]
    [InlineData("birefnet-matting")]
    [InlineData("birefnet-v2-dis5k")]
    public void TheModelIdImpliesMatting(string model) => Assert.Equal("matting", VisionCommand.InferMode(model));

    [RealWeightsFact("BIREFNET_GENERAL_PATH")]
    public Task V1_BothCutoutModesWriteAPngWithTheMatteAsAlpha() => BothCutoutModes("birefnet", "BIREFNET_GENERAL_PATH");

    [RealWeightsFact("BIREFNET_V2LITE_PATH")]
    public Task V2_BothCutoutModesWriteAPngWithTheMatteAsAlpha() => BothCutoutModes("birefnet-v2-lite-dis5k", "BIREFNET_V2LITE_PATH");

    private async Task BothCutoutModes(string model, string weightsVariable)
    {
        byte[] rgb = new byte[Width * Height * 3];
        for (int i = 0; i < rgb.Length; i++)
        {
            int x = i / 3 % Width, y = i / 3 / Width;
            rgb[i] = (byte)(x is > 30 and < 66 && y is > 12 and < 52 ? 220 - i % 3 * 80 : 70 + y / 2);
        }
        string image = Path.Combine(_folder, "scene.png");
        File.WriteAllBytes(image, PngEncoder.Encode(rgb, Width, Height));
        using InferenceEngine engine = new("cpu");

        DecodedPng matted = await RunAsync("matting"), cutout = await RunAsync("removebg");

        Assert.Equal((Width, Height), (matted.Width, matted.Height));
        Assert.Equal(rgb, matted.Rgb);   // matting keeps the source pixels
        Assert.Equal(matted.Alpha, cutout.Alpha);
        Assert.True(matted.Alpha![32 * Width + 48] > 200 && matted.Alpha[0] < 50);
        Assert.Equal(128, cutout.Rgb[0], 1.5);   // removebg composites the background onto grey

        async Task<DecodedPng> RunAsync(string mode)
        {
            ModelSpec spec = ModelResolver.Resolve(model, Environment.GetEnvironmentVariable(weightsVariable), Modality.Vision);
            ParamState parameters = new(Modality.Vision);
            parameters.Put("mode", mode);
            string output = Directory.CreateDirectory(Path.Combine(_folder, mode)).FullName;
            GeneratedArtifact artifact = await GenerationDispatch.RunAsync(engine, spec, image, parameters, output, quiet: true, CancellationToken.None);
            // matting writes its own files (image.png, the matte arrays, result.json); removebg hands the PNG back for the command to save.
            return PngDecoder.DecodeWithAlpha(artifact.FileBytes ?? File.ReadAllBytes(Directory.GetFiles(output, "image.png", SearchOption.AllDirectories).Single()));
        }
    }
}
