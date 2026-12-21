using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.Dexter;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>A fact that is reported as skipped, not passed, unless the checkpoint, the picture and the reference file are named.</summary>
internal sealed class QwenVlResampleFactAttribute : FactAttribute
{
    public QwenVlResampleFactAttribute()
    {
        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWENVL_CHECKPOINT"))
            || string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWENVL_PICTURE"))
            || string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWENVL_REFERENCE")))
        {
            Skip = "SKIPPED: QWENVL_CHECKPOINT, QWENVL_PICTURE and QWENVL_REFERENCE are not set; " +
                "the run needs the weights, a picture and the reference.";
        }
    }
}

/// <summary>What each resize filter of <see cref="Qwen3VlImageProcessor"/> does to a large picture, against the Hugging Face image processor and
/// vision tower on the same picture and weights (<c>tools/parity/dump_qwen_vl_processor_reference.py</c>, float32, CPU, transformers unchanged).
/// For every filter it reports the pixel values against the fast and the slow Hugging Face processor, and the tower's merged rows over the
/// engine's pixel values against the Hugging Face rows; the engine's tower over the Hugging Face pixel values is the baseline that shows how
/// much of a difference is the tower and how much is the resize. It measures and reports; the only assertions are the grid and the baseline.
///
/// Environment (skipped unless all three are set): QWENVL_CHECKPOINT (a Qwen3.5 folder with <c>config.json</c> and shards), QWENVL_PICTURE (the
/// picture the script read), QWENVL_REFERENCE (the safetensors file it wrote); optional QWENVL_MAX_PIXELS (default 262144, as the script's) and
/// QWENVL_DUMP (a folder to write each filter's pixel values to as raw float32, for a model run on them).</summary>
public sealed class QwenVlResampleRealWeightsTests(ITestOutputHelper output)
{
    private const string TowerPrefix = "model.visual.";

    [QwenVlResampleFact]
    [Trait("Category", "RealWeights")]
    public void EveryFilterAgainstTheHuggingFaceProcessorAndTower()
    {
        string folder = Environment.GetEnvironmentVariable("QWENVL_CHECKPOINT")!;
        DexterReferenceFile reference = new(Environment.GetEnvironmentVariable("QWENVL_REFERENCE")!);
        int maxPixels = int.Parse(Environment.GetEnvironmentVariable("QWENVL_MAX_PIXELS") ?? "262144",
            System.Globalization.CultureInfo.InvariantCulture);
        ImageData picture = ImageDataCodec.DecodeUpright(File.ReadAllBytes(Environment.GetEnvironmentVariable("QWENVL_PICTURE")!));
        int[] grid = JsonSerializer.Deserialize<Dictionary<string, int[][]>>(reference.Meta("grid"))!["fast"][0];
        output.WriteLine($"picture {picture.Width}x{picture.Height}, pixel budget {maxPixels}, reference grid {string.Join("x", grid)}");

        string[] shards = Directory.GetFiles(folder, "*.safetensors").Where(f => !f.EndsWith(".done", StringComparison.Ordinal)).Order().ToArray();
        using CheckpointSource source = CheckpointSource.OpenShards(shards);
        using Qwen35VisionTower tower = Qwen35VisionTower.FromWeights(
            source.Weights, TowerPrefix, File.ReadAllText(Path.Combine(folder, "config.json")));
        using CpuBackend backend = new();
        using Tensor rgb = Planar(picture);

        float[] fastPixels = reference.Floats("pixels_fast");
        float[] fastRows = reference.Floats("rows_fast");
        float[] slowPixels = ReadOptional(reference, "pixels_slow"), slowRows = ReadOptional(reference, "rows_slow");
        Report("pixels fast vs slow (Hugging Face against itself)", fastPixels, slowPixels, pixelLevels: true);
        Report("rows fast vs slow", fastRows, slowRows);

        float[] towerOnFast = Tower(tower, backend, fastPixels, grid);
        Report("baseline: engine tower over the fast processor's pixels vs Hugging Face rows", fastRows, towerOnFast);
        Assert.True(Relative(fastRows, towerOnFast) < 1e-3, "the engine tower does not match the Hugging Face tower on the same pixels");

        foreach (VisionResample resample in new[] { VisionResample.Bilinear, VisionResample.BilinearAntialias, VisionResample.BicubicPil8 })
        {
            Qwen3VlImageProcessor processor = new(tower.Config, 65_536, maxPixels, imageMean: [0.5f, 0.5f, 0.5f], imageStd: [0.5f, 0.5f, 0.5f],
                resample: resample);
            (Tensor pixels, int t, int h, int w) = processor.Preprocess(rgb);
            double fastest = double.MaxValue;
            for (int repeat = 0; repeat < 3; repeat++)
            {
                long start = System.Diagnostics.Stopwatch.GetTimestamp();
                processor.Preprocess(rgb).pixelValues.Dispose();
                fastest = Math.Min(fastest, System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            }
            output.WriteLine($"{resample}: Preprocess of the {picture.Width}x{picture.Height} picture on the CPU, fastest of 3: {fastest:F0} ms");
            using (pixels)
            {
                Assert.Equal((grid[0], grid[1], grid[2]), (t, h, w));
                float[] ours = pixels.AsReadOnlySpan<float>().ToArray();
                string? dump = Environment.GetEnvironmentVariable("QWENVL_DUMP");
                if (!string.IsNullOrWhiteSpace(dump))
                {
                    Directory.CreateDirectory(dump);
                    byte[] raw = System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>(ours).ToArray();
                    File.WriteAllBytes(Path.Combine(dump, $"pixels_{resample}.f32"), raw);
                }
                Report($"{resample}: pixels vs fast", fastPixels, ours, pixelLevels: true);
                if (slowPixels.Length > 0)
                {
                    Report($"{resample}: pixels vs slow", slowPixels, ours, pixelLevels: true);
                }
                float[] rows = Tower(tower, backend, ours, grid);
                Report($"{resample}: tower rows vs Hugging Face rows over its fast pixels", fastRows, rows);
                if (slowRows.Length > 0)
                {
                    Report($"{resample}: tower rows vs Hugging Face rows over its slow pixels", slowRows, rows);
                }
            }
        }
    }

    private static float[] ReadOptional(DexterReferenceFile reference, string name)
    {
        try
        {
            return reference.Floats(name);
        }
        catch (KeyNotFoundException)
        {
            return [];
        }
    }

    private static Tensor Planar(ImageData picture)
    {
        Tensor rgb = new(new TensorShape(3, picture.Height, picture.Width), DType.F32);
        Span<float> values = rgb.AsSpan<float>();
        int plane = picture.Height * picture.Width;
        for (int i = 0; i < plane; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                values[(c * plane) + i] = picture.Rgb[(i * 3) + c] / 255f;
            }
        }
        return rgb;
    }

    private static float[] Tower(Qwen35VisionTower tower, IBackend backend, float[] pixelValues, int[] grid)
    {
        using Tensor pixels = new(new TensorShape(pixelValues.Length / 1536, 1536), DType.F32);
        pixelValues.CopyTo(pixels.AsSpan<float>());
        backend.PreloadWeights(tower.Encoder.EnumerateWeights());
        Qwen3VlVisionEncoder.VisionOutput result = tower.Encoder.Forward(backend, pixels, grid[0], grid[1], grid[2]);
        foreach (Tensor tap in result.DeepstackFeatures)
        {
            tap?.Dispose();
        }
        using Tensor merged = result.MergedTokens;
        backend.Sync();
        return merged.AsReadOnlySpan<float>().ToArray();
    }

    private static double Relative(float[] expected, float[] actual)
    {
        double difference = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            difference += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(difference / norm);
    }

    private void Report(string name, float[] expected, float[] actual, bool pixelLevels = false)
    {
        if (expected.Length == 0 || expected.Length != actual.Length)
        {
            output.WriteLine($"{name}: not comparable ({expected.Length} against {actual.Length} values)");
            return;
        }
        double worst = 0;
        int over = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = Math.Abs(actual[i] - expected[i]);
            worst = Math.Max(worst, d);
            if (pixelLevels && d > 4.0 / 255.0)
            {
                over++;
            }
        }
        string levels = pixelLevels ? $", {100.0 * over / expected.Length:F2} % of values off by more than 2 levels of 8 bits" : "";
        output.WriteLine($"{name}: relative L2 {Relative(expected, actual):E3}, max |difference| {worst:E3}{levels}");
    }
}
