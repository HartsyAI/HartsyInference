using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Codec;
using HartsyInference.Vision.DepthAnything3;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>
/// Depth Anything 3 mono and metric large on CUDA against the CPU F32 lane, which matches the official model (<c>Da3SingleViewParityTests</c>): every tap the model reports, then the raw
/// depth, the sky logit and the depth after the sky fill. Two CUDA lanes: both TF32 knobs pinned off (F32) and the engine's default knobs (TF32 GEMMs and attention). The input is the
/// 336x252 PNG the reference dump saved beside its arrays. Needs <c>HARTSY_DA3_MONO_WEIGHTS</c> or <c>HARTSY_DA3_METRIC_WEIGHTS</c>, <c>HARTSY_DA3_SINGLE_INPUTS</c> (a folder holding
/// <c>input_A.png</c>) and a CUDA device; otherwise each test is reported as skipped.
/// </summary>
[Trait("Category", "GpuIntegration")]
[Collection(Da3GpuKnobsCollection.Name)]
public sealed class Da3SingleViewGpuParityTests(ITestOutputHelper output)
{
    private const string MonoVariable = "HARTSY_DA3_MONO_WEIGHTS", MetricVariable = "HARTSY_DA3_METRIC_WEIGHTS", InputsVariable = "HARTSY_DA3_SINGLE_INPUTS";
    private const double Fp32Tolerance = 1e-4;

    // TF32 rounds every GEMM and the attention to 10 mantissa bits; the bound is a ceiling the run must stay under, and the measured numbers are in the status document.
    private const double Tf32Tolerance = 5e-2;

    [Da3SingleViewGpuFact(MonoVariable)]
    public void Mono_CudaFp32_MatchesCpu() => Run(MonoVariable, fp32: true, Fp32Tolerance);

    [Da3SingleViewGpuFact(MonoVariable)]
    public void Mono_CudaDefault_NearCpu() => Run(MonoVariable, fp32: false, Tf32Tolerance);

    [Da3SingleViewGpuFact(MetricVariable)]
    public void Metric_CudaFp32_MatchesCpu() => Run(MetricVariable, fp32: true, Fp32Tolerance);

    [Da3SingleViewGpuFact(MetricVariable)]
    public void Metric_CudaDefault_NearCpu() => Run(MetricVariable, fp32: false, Tf32Tolerance);

    private void Run(string weightsVariable, bool fp32, double tolerance)
    {
        string lane = (weightsVariable == MonoVariable ? "Mono " : "Metric ") + (fp32 ? "CudaFp32" : "CudaDefault");
        using SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(weightsVariable)!);
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        Da3SingleViewModel model = new(Da3Preset.FromWeights(weights));
        model.LoadWeights(weights);

        (byte[] rgb, int width, int height) = PngDecoder.DecodeFromFile(Path.Combine(Environment.GetEnvironmentVariable(InputsVariable)!, "input_A.png"));
        // The PNG is already 336x252, a multiple of 14 on both sides, so a 336 px long side resizes nothing and only normalises.
        using Tensor pixels = new Da3Preprocessor(processRes: 336).Preprocess([(rgb, width, height)]);
        using CpuBackend cpu = new();
        using IBackend device = Da3GpuParityTests.Open(fp32);
        Dictionary<string, float[]> cpuTaps = [], deviceTaps = [];
        Da3SingleViewPrediction expected = model.Forward(cpu, pixels, tap: (key, tensor) => cpuTaps[key] = tensor.AsReadOnlySpan<float>().ToArray());
        Da3SingleViewPrediction actual = model.Forward(device, pixels, tap: (key, tensor) => deviceTaps[key] = tensor.AsReadOnlySpan<float>().ToArray());

        List<string> failures = [];
        void Check(string label, ReadOnlySpan<float> a, ReadOnlySpan<float> e)
        {
            double error = Da3GpuParityTests.RelRms(a, e);
            output.WriteLine($"{lane} {label,-16} relRMS {error:E2}");
            if (!(error <= tolerance)) failures.Add($"{label}: {error:E2}");
        }

        foreach ((string key, float[] values) in cpuTaps.OrderBy(t => t.Key, StringComparer.Ordinal))
            Check(key, deviceTaps[key], values);
        Check("depth (raw)", actual.Depth, expected.Depth);
        Check("sky", actual.Sky, expected.Sky);
        Check("depth (filled)", Da3SkyFill.Fill(actual.DepthOf(0), actual.SkyOf(0)), Da3SkyFill.Fill(expected.DepthOf(0), expected.SkyOf(0)));
        int flipped = 0;
        for (int i = 0; i < expected.Sky.Length; i++)
            if ((expected.Sky[i] >= Da3SkyFill.NonSkyBelow) != (actual.Sky[i] >= Da3SkyFill.NonSkyBelow)) flipped++;
        output.WriteLine($"{lane} sky pixels that change side of the 0.3 threshold: {flipped} of {expected.Sky.Length}");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>A fact reported as skipped (never passed) when the weights, the input or the device are missing.</summary>
    private sealed class Da3SingleViewGpuFactAttribute : FactAttribute
    {
        public Da3SingleViewGpuFactAttribute(string weightsVariable)
        {
            string? weights = Environment.GetEnvironmentVariable(weightsVariable), inputs = Environment.GetEnvironmentVariable(InputsVariable);
            if (string.IsNullOrWhiteSpace(weights) || !File.Exists(weights))
            {
                Skip = $"SKIPPED: {weightsVariable} is unset or not an existing file; the GPU comparison did not run.";
                return;
            }
            if (string.IsNullOrWhiteSpace(inputs) || !File.Exists(Path.Combine(inputs, "input_A.png")))
            {
                Skip = $"SKIPPED: {InputsVariable} is unset or has no input_A.png; the GPU comparison did not run.";
                return;
            }
            if (Da3GpuParityTests.CudaUnavailable is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}); the GPU comparison did not run.";
        }
    }
}
