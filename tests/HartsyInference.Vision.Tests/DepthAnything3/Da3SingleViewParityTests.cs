using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthAnything3;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>
/// Depth Anything 3 single-view models (DA3MONO-LARGE and DA3METRIC-LARGE) against <c>tests/python-reference/dump_depth_anything3_single.py</c> (official Depth-Anything-3 at
/// 3d835ec1, torch fp32 CPU, each image alone, 252×336 so the upstream sky fill is deterministic). Every stage the dump holds is compared on the CPU F32 lane by relative RMS: the
/// four final-normed taps, the head's reassemble, fusion and output features, the raw depth and sky (before the fill), the filled depth, and the metric scaling. Needs
/// <c>HARTSY_DA3_MONO_WEIGHTS</c> / <c>HARTSY_DA3_METRIC_WEIGHTS</c> (the checkpoint) and the matching <c>*_REFERENCE</c> (any file in the dump folder); otherwise reported as skipped.
/// </summary>
[Trait("Category", "Integration")]
public sealed class Da3SingleViewParityTests(ITestOutputHelper output)
{
    private const string MonoWeights = "HARTSY_DA3_MONO_WEIGHTS", MonoReference = "HARTSY_DA3_MONO_REFERENCE";
    private const string MetricWeights = "HARTSY_DA3_METRIC_WEIGHTS", MetricReference = "HARTSY_DA3_METRIC_REFERENCE";
    private const string ComfyMonoWeights = "HARTSY_DA3_COMFY_MONO_WEIGHTS";

    [RealWeightsFact(MonoWeights, MonoReference)]
    public void Mono_ImageA_MatchesTheOfficialModel() => Run("A", MonoWeights, MonoReference);

    [RealWeightsFact(MonoWeights, MonoReference)]
    public void Mono_ImageB_MatchesTheOfficialModel() => Run("B", MonoWeights, MonoReference);

    /// <summary>The Comfy-Org repack of DA3MONO-LARGE (split q/k/v, Hugging Face DINOv2 names) holds the same weights under other names and gives the same answers.</summary>
    [RealWeightsFact(ComfyMonoWeights, MonoReference)]
    public void ComfyRepack_Mono_ImageA_MatchesTheOfficialModel() => Run("A", ComfyMonoWeights, MonoReference);

    [RealWeightsFact(MetricWeights, MetricReference)]
    public void Metric_ImageA_MatchesTheOfficialModel() => Run("A", MetricWeights, MetricReference);

    [RealWeightsFact(MetricWeights, MetricReference)]
    public void Metric_ImageB_MatchesTheOfficialModel() => Run("B", MetricWeights, MetricReference);

    private void Run(string name, string weightsVariable, string referenceVariable)
    {
        Da3ReferenceDump reference = new(Environment.GetEnvironmentVariable(referenceVariable)!);
        using SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(weightsVariable)!);
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        Da3Preset preset = Da3Preset.FromWeights(weights);
        Assert.True(preset.IsSingleView);
        Da3SingleViewModel model = new(preset);
        model.LoadWeights(weights);

        using CpuBackend backend = new();
        using Tensor pixels = reference.ReadTensor($"{name}_input");
        Dictionary<string, float[]> taps = [];
        Da3SingleViewPrediction prediction = model.Forward(backend, pixels, tap: (key, tensor) => taps[key] = tensor.AsReadOnlySpan<float>().ToArray());

        List<string> failures = [];
        void Check(string label, float[] actual, string key, double tolerance)
        {
            double rel = RelRms(actual, reference.Read($"{name}_{key}"));
            output.WriteLine($"{name} {label,-22} relRMS {rel:E2}");
            if (!(rel <= tolerance)) failures.Add($"{label}: {rel:E2}");
        }

        for (int i = 0; i < 4; i++) Check($"tap{i}", taps[$"feat_{i}"], $"tap{i}_feat", 1e-4);
        for (int i = 1; i <= 4; i++)
        {
            Check($"layer_{i}_rn", taps[$"layer_{i}_rn"], $"head_layer{i}_rn", 1e-4);
            Check($"path_{i}", taps[$"path_{i}"], $"head_path_{i}", 1e-4);
        }
        Check("output_conv1", taps["output_conv1"], "head_out_conv1", 1e-4);
        Check("depth_logits", taps["depth_logits"], "head_main_logits", 1e-4);
        Check("sky_logits", taps["sky_logits"], "head_sky_logits", 1e-4);
        Check("depth (raw)", prediction.Depth, "depth_raw", 1e-4);
        Check("sky", prediction.Sky, "sky", 1e-4);

        // The sky fill: the same pixels are sky in both lanes, so the filled depth matches the official net's.
        float[] filled = Da3SkyFill.Fill(prediction.DepthOf(0), prediction.SkyOf(0));
        Check("depth (filled)", filled, "depth_filled", 1e-4);

        // Metric scaling: depth * focal / 300 (the focal length in pixels at the processed size).
        float focal = reference.Read("meta_focal_px")[0];
        Check("metric depth", [.. prediction.Depth.Select(d => d * focal / 300f)], "metric_depth_raw", 1e-4);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    private static double RelRms(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - (double)expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(diff / expected.Length) / Math.Max(Math.Sqrt(norm / expected.Length), 1e-12);
    }
}
