using System.Text.Json;
using HartsyInference.Cuda;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Tests;
using HartsyInference.Tests.Shared;
using HartsyInference.Vision.Codec;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The released FLUX.3 prompt upsampler writing captions on the card, for three of the requests in BFL's <c>examples/distilled</c>:
/// text-to-image, an edit and boxes. The captions are printed beside BFL's for reading; they are not expected to be equal, since BFL decodes
/// the BF16 model with vLLM and this run quantizes it to fit.</summary>
public sealed class Flux3PromptUpsamplerRealTests(ITestOutputHelper output)
{
    /// <summary>The upsampler folder, a checkout of <c>black-forest-labs/flux-3-image-klein</c>, and the projections' precision (q4_k).</summary>
    private const string FolderVariable = "HARTSY_FLUX3_UPSAMPLER_DIR", CheckoutVariable = "HARTSY_FLUX3_BFL_DIR", PrecisionVariable = "HARTSY_FLUX3_UPSAMPLER_PRECISION";

    private readonly ITestOutputHelper _output = output;

    [UpsamplerFact]
    [Trait("Category", "GpuIntegration")]
    [Trait("Category", "RealWeights")]
    public void WritesCaptionsForBflsExamples()
    {
        string examples = Path.Combine(Environment.GetEnvironmentVariable(CheckoutVariable)!, "examples");
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Flux3PromptUpsampler upsampler = Flux3PromptUpsampler.Load(Environment.GetEnvironmentVariable(FolderVariable)!, backend,
            Environment.GetEnvironmentVariable(PrecisionVariable) ?? "q4_k");
        DecodedPng dog = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(Path.Combine(examples, "inputs", "3.png")));

        string walk = Write("man_dog", prompt => prompt, []);
        Assert.Contains("dog", walk, StringComparison.OrdinalIgnoreCase);
        string bandana = Write("3_bandana", prompt => prompt, [new ImageData { Rgb = dog.Rgb, Width = dog.Width, Height = dog.Height }]);
        Assert.Contains("bandana", bandana, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("retriever", bandana, StringComparison.OrdinalIgnoreCase);
        const string boxes = " [{\"id\": \"obj_1\", \"bbox\": [80, 60, 480, 380], \"desc\": \"a red and yellow striped hot-air balloon\"}, "
            + "{\"id\": \"obj_2\", \"bbox\": [200, 620, 420, 800], \"desc\": \"a small blue hot-air balloon\"}]";
        string balloons = Write("balloons", prompt => prompt + boxes, []);
        Assert.Contains("{\"id\": \"obj_1\", \"bbox\": [80, 60, 480, 380], ", balloons, StringComparison.Ordinal);
        Assert.Contains("{\"id\": \"obj_2\", \"bbox\": [200, 620, 420, 800], ", balloons, StringComparison.Ordinal);

        string Write(string example, Func<string, string> request, IReadOnlyList<ImageData> references)
        {
            using JsonDocument record = JsonDocument.Parse(File.ReadAllText(Path.Combine(examples, "distilled", example + ".json")));
            string typed = record.RootElement.GetProperty("input_prompt").GetString()!;
            long started = Environment.TickCount64;
            string caption = upsampler.Upsample(backend, request(typed), references);
            _output.WriteLine($"=== {example}: {typed}\n--- engine ({Environment.TickCount64 - started} ms):\n{caption}\n--- BFL:\n{record.RootElement.GetProperty("prompt").GetString()}\n");
            Assert.True(caption.Split(' ').Length > 60, "a caption is a full scene description");
            return caption;
        }
    }

    private sealed class UpsamplerFactAttribute : FactAttribute
    {
        public UpsamplerFactAttribute()
        {
            if (!Directory.Exists(Environment.GetEnvironmentVariable(FolderVariable)) || !Directory.Exists(Environment.GetEnvironmentVariable(CheckoutVariable)))
                Skip = $"SKIPPED: {FolderVariable} and {CheckoutVariable} do not name the upsampler folder and a BFL checkout; the real-weight run did not happen.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
        }
    }
}
