using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Codec;
using HartsyInference.Vision.DeepseekOcr;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.DeepseekOcr;

/// <summary>The DeepSeek-OCR tower on the real Unlimited-SVG checkpoint against <c>tools/parity/dump_unlimited_svg_reference.py</c> (the upstream
/// <c>deepencoder.py</c> in float32 on the CPU, torch 2.6). Skipped unless <c>HARTSY_USVG_CHECKPOINT</c> (the safetensors file),
/// <c>HARTSY_USVG_REF</c> (the reference file) and <c>HARTSY_USVG_IMAGE</c> (the PNG the reference ran on) exist. Runs on the CPU backend.</summary>
public sealed class DeepEncoderRealWeightsTests(ITestOutputHelper output)
{
    /// <summary>Per-row relative error bound of the tower (fp32 against fp32; set after the measured values in the test output).</summary>
    private const double RowBound = 2e-3;

    /// <summary>The median row is two orders closer (measured 4e-6 against a worst row of 4.5e-4 at 1024 px); a drift in every row shows here first.</summary>
    private const double MedianBound = 1e-4;

    /// <summary>The worst row's relative error: for each row of <paramref name="width"/> values, the L2 norm of the difference over the L2 norm of
    /// the reference row. A bound on the largest value would be set by the outlier the first token carries (a hidden value of 200 where the median is
    /// 0.04), and a small error in every ordinary token would pass under it.</summary>
    private static double WorstRowError(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, int width, out double median)
    {
        Assert.Equal(expected.Length, actual.Length);
        int rows = expected.Length / width;
        double[] errors = new double[rows];
        for (int r = 0; r < rows; r++)
        {
            double diff = 0, norm = 0;
            for (int c = 0; c < width; c++)
            {
                float a = actual[r * width + c];
                Assert.True(float.IsFinite(a), $"row {r} column {c} is not finite");
                double e = expected[r * width + c];
                diff += (e - a) * (e - a);
                norm += e * e;
            }

            errors[r] = norm == 0 ? Math.Sqrt(diff) : Math.Sqrt(diff / norm);
        }

        median = errors.OrderBy(x => x).ElementAt(rows / 2);
        return errors.Max();
    }

    [RealWeightsFact("HARTSY_USVG_CHECKPOINT", "HARTSY_USVG_REF", "HARTSY_USVG_IMAGE")]
    public void Tower_MatchesUpstreamOnTheRealCheckpoint()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable("HARTSY_USVG_REF")!);
        int size = int.Parse(reference.Metadata!["image_size"]);
        (byte[] rgb, int width, int height) = PngDecoder.DecodeFromFile(Environment.GetEnvironmentVariable("HARTSY_USVG_IMAGE")!);

        // The padded picture is byte-identical to PIL's.
        string sha = Convert.ToHexString(SHA256.HashData(DeepseekOcrImagePreprocessor.Pad(rgb, width, height, size))).ToLowerInvariant();
        Assert.Equal(reference.Metadata["padded_sha256"], sha);

        using CheckpointSource source = CheckpointSource.OpenShards(HfCheckpointDirectory.WeightFiles(
            Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_USVG_CHECKPOINT")!)!));
        using IBackend backend = new CpuBackend();
        using DeepEncoder encoder = new(source.Weights);
        using Tensor image = DeepseekOcrImagePreprocessor.Preprocess(rgb, width, height, size);
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        using Tensor tower = encoder.Encode(backend, image);
        output.WriteLine($"tower at {size}px on the CPU: {System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalSeconds:0.0} s, {tower.Shape} rows");

        Tensor expected = reference.GetTensor("tower_output");
        Assert.Equal(encoder.PlaceholderCount(size), (int)expected.Shape[0]);
        double worst = WorstRowError(expected.AsReadOnlySpan<float>(), tower.AsReadOnlySpan<float>(), encoder.OutputDim, out double median);
        output.WriteLine($"tower_output: per-row relative error, median {median:E2}, worst {worst:E2} over {expected.Shape[0]} rows");
        Assert.True(median < MedianBound, $"the median tower row differs from upstream by {median:E2} of its norm (bound {MedianBound:E1})");
        Assert.True(worst < RowBound, $"a tower row differs from upstream by {worst:E2} of its norm (bound {RowBound:E1})");
    }
}
