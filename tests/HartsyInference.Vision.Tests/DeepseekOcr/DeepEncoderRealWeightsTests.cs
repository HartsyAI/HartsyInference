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
    private static float MaxAbsDiff(Tensor expected, Tensor actual, out float scale)
    {
        Assert.Equal(expected.ElementCount, actual.ElementCount);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        float max = 0;
        scale = 0;
        for (int i = 0; i < e.Length; i++)
        {
            Assert.True(float.IsFinite(a[i]), $"element {i} is not finite");
            max = MathF.Max(max, MathF.Abs(e[i] - a[i]));
            scale = MathF.Max(scale, MathF.Abs(e[i]));
        }

        return max;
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
        float diff = MaxAbsDiff(expected, tower, out float scale);
        output.WriteLine($"tower_output: max abs diff {diff:G4} (largest reference value {scale:G4})");
        Assert.True(diff < 2e-3f * Math.Max(1f, scale), $"tower differs from upstream by {diff} (scale {scale})");
    }
}
