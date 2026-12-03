using System.Diagnostics;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Vision.Codec;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests;

/// <summary>What an RMBG 3.0 cutout costs the next one. The matte frees the denoiser before its one-pass VAE decode when the VRAM policy kept it resident
/// (PR #1538), so a second cutout in the same process uploads it again. This runs two cutouts through the real engine on the CUDA device and prints each wall time, for a
/// before/after comparison across builds. It asserts only that both mattes come back, because a timing is a measurement, not a pass line. Skipped unless
/// <c>RMBG3_MODELS_ROOT</c> (a models root holding the RMBG 3.0 files) and <c>RMBG3_PHOTO</c> (a JPEG or PNG) are set; <c>RMBG3_MODEL</c> picks the catalog id (default
/// <c>rmbg3-int8</c>).</summary>
public sealed class Rmbg3ConsecutiveCutoutsGpuTests(ITestOutputHelper output)
{
    [AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
    public sealed class CutoutFactAttribute : FactAttribute
    {
        public CutoutFactAttribute()
        {
            string? root = Environment.GetEnvironmentVariable("RMBG3_MODELS_ROOT");
            string? photo = Environment.GetEnvironmentVariable("RMBG3_PHOTO");
            if (string.IsNullOrWhiteSpace(root) || !Directory.Exists(root) || string.IsNullOrWhiteSpace(photo) || !File.Exists(photo))
                Skip = "SKIPPED: RMBG3_MODELS_ROOT or RMBG3_PHOTO is not set; the two-cutout timing did not run.";
        }
    }

    [CutoutFact]
    [Trait("Category", "GpuIntegration")]
    public async Task TwoCutoutsInOneProcess_PrintTheirWallTimes()
    {
        KnobStore.Set(EngineKnobs.ModelsRoot, Environment.GetEnvironmentVariable("RMBG3_MODELS_ROOT"));
        KnobStore.Set(EngineKnobs.SideModelAutofetch, false);
        byte[] bytes = File.ReadAllBytes(Environment.GetEnvironmentVariable("RMBG3_PHOTO")!);
        (byte[] rgb, int width, int height) = JpegDecoder.IsJpeg(bytes) ? JpegDecoder.Decode(bytes) : PngDecoder.Decode(bytes);
        ImageData image = new() { Rgb = rgb, Width = width, Height = height };
        string id = Environment.GetEnvironmentVariable("RMBG3_MODEL") ?? "rmbg3-int8";

        using InferenceEngine engine = new("cuda");
        ModelSpec spec = ModelResolver.Resolve(id, null, Modality.Vision);
        for (int run = 1; run <= 3; run++)
        {
            Stopwatch clock = Stopwatch.StartNew();
            VisionResult result = await engine.Vision.RunAsync(spec, new VisionRequest { Image = image, Mode = VisionMode.BackgroundRemoval });
            clock.Stop();
            output.WriteLine($"cutout {run}: {clock.Elapsed.TotalSeconds:F1} s");
            Assert.NotNull(result.Image?.Alpha);
        }
    }
}
