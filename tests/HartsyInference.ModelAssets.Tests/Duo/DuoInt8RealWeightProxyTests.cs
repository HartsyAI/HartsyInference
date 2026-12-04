using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ModelAssets.Tests.Duo;

/// <summary>The int8 ConvRot decode error of <see cref="DuoQuantizer"/> on trained MiniMax-H3 weights: the block linears of the H3 image DiT
/// (<c>minimax_h3_image_pruned_bf16.safetensors</c>, the same four block shapes as the Duo backbone; not the Duo weights, which are not on this PC).
/// <c>HARTSY_H3_IMAGE_BF16_DIR</c> names the folder holding the file; without it the tests are reported as skipped. The decode-error bound was
/// written before its first run; the comparison with the published build is a characterisation, its threshold set after the first reading.</summary>
public sealed class DuoInt8RealWeightProxyTests(ITestOutputHelper output)
{
    private const string FileName = "minimax_h3_image_pruned_bf16.safetensors";
    private const double Bound = 0.02;

    [DuoRealWeightsFact("HARTSY_H3_IMAGE_BF16_DIR")]
    [Trait("Category", "Integration")]
    public void TheBlockLinearsOfTrainedH3WeightsDecodeWithinTwoPercent()
    {
        string path = Path.Combine(Environment.GetEnvironmentVariable("HARTSY_H3_IMAGE_BF16_DIR")!, FileName);
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        double worst = 0;
        foreach (int block in new[] { 0, 16, 33, 49 })
        {
            foreach (string layer in DuoQuantizer.BlockLinears)
            {
                string key = $"blocks.{block}.{layer}.weight";
                Tensor source = loader.GetTensor(key);
                using Tensor reference = source.CastTo(DType.F32);
                (Tensor weight, Tensor scale) = DuoQuantizer.Quantize(source, 256);
                using (weight)
                using (scale)
                using (Tensor decoded = Int8ConvRotCodec.DequantToBf16(weight, scale, 256))
                using (Tensor wide = decoded.CastTo(DType.F32))
                {
                    (double weightError, double productError) = Errors(wide.AsReadOnlySpan<float>(), reference.AsReadOnlySpan<float>(),
                        (int)reference.Shape[0], (int)reference.Shape[1]);
                    output.WriteLine($"{key} {reference.Shape}: weight relative L2 {weightError:E3}, product relative L2 on Gaussian inputs {productError:E3}");
                    worst = Math.Max(worst, Math.Max(weightError, productError));
                }
            }
        }
        Assert.InRange(worst, 1e-6, Bound);
    }

    /// <summary>The published H3 image int8 ConvRot build (<c>minimax_h3_image_pruned_int8_convrot.safetensors</c>, beside the BF16 file) holds the
    /// scales this codec makes from the BF16 file, and levels equal to its levels or one step apart for all but about one in ten million (two
    /// steps). The difference is the published quantizer dividing in BF16 (see the next test); this codec rounds the exact F32 quotient.</summary>
    [DuoRealWeightsFact("HARTSY_H3_IMAGE_BF16_DIR")]
    [Trait("Category", "Integration")]
    public void ThePublishedH3Int8BuildHoldsTheScalesAndNearlyAllLevelsWithinOneStepOfThisCodec()
    {
        string folder = Environment.GetEnvironmentVariable("HARTSY_H3_IMAGE_BF16_DIR")!;
        using SafeTensorsLoader bf16 = new(), int8 = new();
        bf16.Load(Path.Combine(folder, FileName));
        int8.Load(Path.Combine(folder, "minimax_h3_image_pruned_int8_convrot.safetensors"));
        foreach (string layer in DuoQuantizer.BlockLinears)
        {
            string key = $"blocks.0.{layer}";
            (Tensor weight, Tensor scale) = DuoQuantizer.Quantize(bf16.GetTensor(key + ".weight"), 256);
            using (weight)
            using (scale)
            {
                Tensor published = int8.GetTensor(key + ".weight"), publishedScale = int8.GetTensor(key + ".weight_scale");
                ReadOnlySpan<sbyte> ours = weight.AsReadOnlySpan<sbyte>(), theirs = published.AsReadOnlySpan<sbyte>();
                long equal = 0, offByOne = 0;
                int largest = 0;
                for (int i = 0; i < ours.Length; i++)
                {
                    int d = Math.Abs(ours[i] - theirs[i]);
                    equal += d == 0 ? 1 : 0;
                    offByOne += d == 1 ? 1 : 0;
                    largest = Math.Max(largest, d);
                }
                double scaleDiff = 0;
                ReadOnlySpan<float> a = scale.AsReadOnlySpan<float>(), b = publishedScale.AsReadOnlySpan<float>();
                for (int r = 0; r < a.Length; r++)
                {
                    scaleDiff = Math.Max(scaleDiff, Math.Abs(a[r] - b[r]) / b[r]);
                }
                output.WriteLine($"{key}: levels equal {equal / (double)ours.Length:P4}, off by one {offByOne / (double)ours.Length:P4}, "
                    + $"further apart {ours.Length - equal - offByOne} (largest {largest} steps), largest relative scale difference {scaleDiff:E2}");
                Assert.True(equal + offByOne >= 0.9999 * ours.Length, $"{key}: {ours.Length - equal - offByOne} levels are more than one step apart.");
                Assert.True(scaleDiff < 1e-5, $"{key}: the scales differ by {scaleDiff:E2}.");
            }
        }
    }

    /// <summary>The published levels are <c>round(bf16(bf16(v) / bf16(s)))</c> of the rotated row <c>v</c> and the stored F32 scale <c>s</c>,
    /// rounding half to even: the published quantizer divides in BF16, where this codec rounds the exact F32 quotient (BF16's spacing is 0.5 for
    /// quotients from 64 to 127, which gives the two-step cases). Checked on 32 rows of each block-0 linear; the bound of one in ten thousand was
    /// set after a first reading of 4e-6 to 3.5e-5.</summary>
    [DuoRealWeightsFact("HARTSY_H3_IMAGE_BF16_DIR")]
    [Trait("Category", "Integration")]
    public void ThePublishedLevelsAreTheBf16QuotientOfTheRotatedRowsAndTheirScale()
    {
        string folder = Environment.GetEnvironmentVariable("HARTSY_H3_IMAGE_BF16_DIR")!;
        using SafeTensorsLoader bf16 = new(), int8 = new();
        bf16.Load(Path.Combine(folder, FileName));
        int8.Load(Path.Combine(folder, "minimax_h3_image_pruned_int8_convrot.safetensors"));
        static float Bf16(float value) => BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(value));
        foreach (string layer in DuoQuantizer.BlockLinears)
        {
            string key = $"blocks.0.{layer}";
            Tensor source = bf16.GetTensor(key + ".weight"), published = int8.GetTensor(key + ".weight");
            ReadOnlySpan<float> scales = int8.GetTensor(key + ".weight_scale").AsReadOnlySpan<float>();
            int columns = (int)source.Shape[1];
            long mismatched = 0, compared = 0;
            for (int row = 0; row < 32; row++)
            {
                int r = row * ((int)source.Shape[0] / 32);
                float[] values = new float[columns];
                ReadOnlySpan<ushort> stored = source.AsReadOnlySpan<ushort>().Slice(r * columns, columns);
                for (int c = 0; c < columns; c++)
                {
                    values[c] = BFloat16Bits.ToFloat(stored[c]);
                }
                Int8ConvRotCodec.ApplyRotationInPlace(values, 256);
                float scale = Bf16(scales[r]);
                ReadOnlySpan<sbyte> levels = published.AsReadOnlySpan<sbyte>().Slice(r * columns, columns);
                for (int c = 0; c < columns; c++)
                {
                    int level = (int)Math.Clamp(MathF.Round(Bf16(Bf16(values[c]) / scale), MidpointRounding.ToEven), -127, 127);
                    mismatched += level == levels[c] ? 0 : 1;
                    compared++;
                }
            }
            output.WriteLine($"{key}: {mismatched} of {compared} levels differ from round(bf16(bf16(v) / bf16(s)))");
            Assert.True(mismatched <= compared / 10_000, $"{key}: {mismatched} of {compared} levels differ.");
        }
    }

    /// <summary>The relative L2 of the decoded weight, and of its product with eight standard Gaussian input rows.</summary>
    private static (double Weight, double Product) Errors(ReadOnlySpan<float> decoded, ReadOnlySpan<float> reference, int rows, int columns)
    {
        double error = 0, norm = 0;
        for (int i = 0; i < decoded.Length; i++)
        {
            double d = decoded[i] - reference[i];
            error += d * d;
            norm += (double)reference[i] * reference[i];
        }
        Random random = new(1);
        double productError = 0, productNorm = 0;
        double[] x = new double[columns];
        for (int sample = 0; sample < 8; sample++)
        {
            for (int c = 0; c < columns; c++)
            {
                x[c] = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            }
            for (int r = 0; r < rows; r++)
            {
                double a = 0, b = 0;
                for (int c = 0; c < columns; c++)
                {
                    a += decoded[(r * columns) + c] * x[c];
                    b += reference[(r * columns) + c] * x[c];
                }
                productError += (a - b) * (a - b);
                productNorm += b * b;
            }
        }
        return (Math.Sqrt(error / norm), Math.Sqrt(productError / productNorm));
    }
}
