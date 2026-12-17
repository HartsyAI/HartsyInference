using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.Dexter;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>A fact that is reported as skipped, not passed, unless the picture and the reference file are named.</summary>
internal sealed class Qwen25VlPictureFactAttribute : FactAttribute
{
    public Qwen25VlPictureFactAttribute()
    {
        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWEN25_PICTURE"))
            || string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWEN25_REFERENCE")))
        {
            Skip = "SKIPPED: QWEN25_PICTURE and QWEN25_REFERENCE are not set; the run needs a picture and the reference.";
        }
    }
}

/// <summary>What <see cref="Qwen25VlImageProcessor"/> (ComfyUI's plain bilinear, kept on purpose for LongCat-Image and Qwen-Image) gives on a large
/// picture, against transformers' own Qwen2-VL image processor on the same picture (<c>tools/parity/dump_qwen25_processor_reference.py</c>).
/// Pixel values only: the Qwen2.5-VL tower weights are not part of the check. It reports and asserts only the grid.
///
/// Environment (skipped unless both are set): QWEN25_PICTURE, QWEN25_REFERENCE; optional QWEN25_MAX_PIXELS (default 262144).</summary>
public sealed class Qwen25VlProcessorRealPictureTests(ITestOutputHelper output)
{
    [Qwen25VlPictureFact]
    [Trait("Category", "RealWeights")]
    public void ComfyBilinearAgainstTheHuggingFaceProcessor()
    {
        DexterReferenceFile reference = new(Environment.GetEnvironmentVariable("QWEN25_REFERENCE")!);
        int maxPixels = int.Parse(Environment.GetEnvironmentVariable("QWEN25_MAX_PIXELS") ?? "262144",
            System.Globalization.CultureInfo.InvariantCulture);
        ImageData picture = ImageDataCodec.DecodeUpright(File.ReadAllBytes(Environment.GetEnvironmentVariable("QWEN25_PICTURE")!));
        using Tensor rgb = new(new TensorShape(3, picture.Height, picture.Width), DType.F32);
        Span<float> values = rgb.AsSpan<float>();
        int plane = picture.Height * picture.Width;
        for (int i = 0; i < plane; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                values[(c * plane) + i] = picture.Rgb[(i * 3) + c] / 255f;
            }
        }

        Qwen25VlImageProcessor processor = new(Qwen25VlVisionConfig.Qwen2_5_VL_7B, 3136, maxPixels);
        (Tensor pixels, int gridH, int gridW) = processor.Preprocess(rgb);
        using (pixels)
        {
            float[] ours = pixels.AsReadOnlySpan<float>().ToArray();
            output.WriteLine($"picture {picture.Width}x{picture.Height}, budget {maxPixels}, grid {gridH}x{gridW}");
            foreach (string name in new[] { "pixels_fast", "pixels_slow" })
            {
                float[] expected = reference.Floats(name);
                Assert.Equal(expected.Length, ours.Length);
                double difference = 0, norm = 0, worst = 0;
                for (int i = 0; i < expected.Length; i++)
                {
                    double d = ours[i] - expected[i];
                    difference += d * d;
                    norm += (double)expected[i] * expected[i];
                    worst = Math.Max(worst, Math.Abs(d));
                }
                output.WriteLine($"{name}: relative L2 {Math.Sqrt(difference / norm):E3}, max |difference| {worst:E3}");
            }
        }
    }
}
