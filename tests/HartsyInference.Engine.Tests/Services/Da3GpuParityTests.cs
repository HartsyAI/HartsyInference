using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Codec;
using HartsyInference.Vision.DepthAnything3;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>
/// Depth Anything 3 (any-view SMALL or BASE) on CUDA against the CPU F32 lane, which matches the official model (<c>Da3ParityTests</c>): one view and three views with a chosen
/// reference view, every tap the model reports, then depth, ray, pose, extrinsics and intrinsics. Two CUDA lanes: both TF32 knobs pinned off (F32) and the engine's default knobs
/// (TF32 GEMMs and attention). The inputs are the three 378x280 PNGs the reference dump saved beside its arrays. The reference view the device chooses must equal the CPU's before any
/// tensor is compared. Needs <c>HARTSY_DA3_WEIGHTS</c>, <c>HARTSY_DA3_INPUTS</c> (a folder holding <c>input_v1.png</c> to <c>input_v3.png</c>) and a CUDA device; otherwise each test is
/// reported as skipped.
/// </summary>
[Trait("Category", "GpuIntegration")]
[Collection(Da3GpuKnobsCollection.Name)]
public sealed class Da3GpuParityTests(ITestOutputHelper output)
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
    private const string InputsVariable = "HARTSY_DA3_INPUTS";
    private const double Fp32Tolerance = 1e-4;

    // TF32 rounds every GEMM and the attention to 10 mantissa bits; the bound is a ceiling the run must stay under, and the measured numbers are in the status document.
    private const double Tf32Tolerance = 5e-2;

    private static readonly Lazy<string?> CudaFailure = new(() => Probe(fp32: true));

    /// <summary>Why no CUDA device can be used (null when one can); shared by the single-view GPU tests.</summary>
    internal static string? CudaUnavailable => CudaFailure.Value;

    [Da3GpuFact]
    public void CudaFp32_OneView_MatchesCpu() => Run(views: 1, fp32: true, Fp32Tolerance);

    [Da3GpuFact]
    public void CudaFp32_ThreeViews_MatchCpu() => Run(views: 3, fp32: true, Fp32Tolerance);

    [Da3GpuFact]
    public void CudaDefault_OneView_NearCpu() => Run(views: 1, fp32: false, Tf32Tolerance);

    [Da3GpuFact]
    public void CudaDefault_ThreeViews_NearCpu() => Run(views: 3, fp32: false, Tf32Tolerance);

    private void Run(int views, bool fp32, double tolerance)
    {
        string lane = fp32 ? "CudaFp32" : "CudaDefault";
        using SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(WeightsVariable)!);
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using Da3Model model = new(Da3Preset.FromWeights(weights));
        model.LoadWeights(weights);

        using Tensor pixels = Inputs(views);
        using CpuBackend cpu = new();
        using IBackend device = Open(fp32);
        Dictionary<string, float[]> cpuTaps = [], deviceTaps = [];
        Da3Prediction expected = model.Forward(cpu, pixels, tap: (key, tensor) => cpuTaps[key] = tensor.AsReadOnlySpan<float>().ToArray());
        Da3Prediction actual = model.Forward(device, pixels, tap: (key, tensor) => deviceTaps[key] = tensor.AsReadOnlySpan<float>().ToArray());

        // A near tie in the reference-view choice must not read as a numerical failure.
        Assert.Equal(expected.ReferenceView, actual.ReferenceView);

        List<string> failures = [];
        void Check(string label, ReadOnlySpan<float> a, ReadOnlySpan<float> e)
        {
            double error = RelRms(a, e);
            output.WriteLine($"{lane} {views} view(s) {label,-16} relRMS {error:E2}");
            if (!(error <= tolerance)) failures.Add($"{label}: {error:E2}");
        }

        foreach ((string key, float[] values) in cpuTaps.OrderBy(t => t.Key, StringComparer.Ordinal))
            Check(key, deviceTaps[key], values);
        Check("depth", actual.Depth, expected.Depth);
        Check("depth_conf", actual.DepthConfidence, expected.DepthConfidence);
        Check("ray", actual.Head.Ray, expected.Head.Ray);
        Check("ray_conf", actual.Head.RayConfidence, expected.Head.RayConfidence);
        Check("pose_enc", actual.PoseEncoding, expected.PoseEncoding);
        Check("extrinsics", [.. actual.Cameras.SelectMany(c => c.WorldToCamera.Select(v => (float)v))], [.. expected.Cameras.SelectMany(c => c.WorldToCamera.Select(v => (float)v))]);
        Check("intrinsics", [.. actual.Cameras.SelectMany(c => new[] { (float)c.Fx, (float)c.Fy })], [.. expected.Cameras.SelectMany(c => new[] { (float)c.Fx, (float)c.Fy })]);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    private static Tensor Inputs(int views)
    {
        string folder = Environment.GetEnvironmentVariable(InputsVariable)!;
        List<(byte[] Rgb, int Width, int Height)> images = [.. Enumerable.Range(1, views).Select(i => PngDecoder.DecodeFromFile(Path.Combine(folder, $"input_v{i}.png")))];
        // The PNGs are already 378x280, a multiple of 14 on both sides, so a 378 px long side resizes nothing and only normalises.
        return new Da3Preprocessor(processRes: 378).Preprocess(images);
    }

    // Both CUDA lanes pin numerics.noTf32 and numerics.sdpaNoTf32 (read at construction) and put back whatever override was there before.
    internal static IBackend Open(bool fp32)
    {
        bool? noTf32 = KnobStore.HasOverride(EngineKnobs.NoTf32) ? EngineKnobs.NoTf32.Value : null;
        bool? sdpaNoTf32 = KnobStore.HasOverride(EngineKnobs.SdpaNoTf32) ? EngineKnobs.SdpaNoTf32.Value : null;
        KnobStore.Set(EngineKnobs.NoTf32, fp32);
        KnobStore.Set(EngineKnobs.SdpaNoTf32, fp32);
        try
        {
            return new CudaBackend(0, Ernie5ModelGpuParityTests.PtxDirectory());
        }
        finally
        {
            Restore(EngineKnobs.NoTf32, noTf32);
            Restore(EngineKnobs.SdpaNoTf32, sdpaNoTf32);
        }
    }

    private static void Restore(Knob<bool> knob, bool? previous)
    {
        if (previous is { } value) KnobStore.Set(knob, value);
        else KnobStore.Clear(knob);
    }

    private static string? Probe(bool fp32)
    {
        try
        {
            using IBackend backend = Open(fp32);
            return null;
        }
        catch (Exception ex)
        {
            return $"{ex.GetType().Name}: {ex.Message}";
        }
    }

    internal static double RelRms(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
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

    /// <summary>A fact reported as skipped (never passed) when the weights, the inputs or the device are missing.</summary>
    private sealed class Da3GpuFactAttribute : FactAttribute
    {
        public Da3GpuFactAttribute()
        {
            string? weights = Environment.GetEnvironmentVariable(WeightsVariable), inputs = Environment.GetEnvironmentVariable(InputsVariable);
            if (string.IsNullOrWhiteSpace(weights) || !File.Exists(weights))
            {
                Skip = $"SKIPPED: {WeightsVariable} is unset or not an existing file; the GPU comparison did not run.";
                return;
            }
            if (string.IsNullOrWhiteSpace(inputs) || !File.Exists(Path.Combine(inputs, "input_v1.png")))
            {
                Skip = $"SKIPPED: {InputsVariable} is unset or has no input_v1.png; the GPU comparison did not run.";
                return;
            }
            if (CudaFailure.Value is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}); the GPU comparison did not run.";
        }
    }
}

/// <summary>Runs the Depth Anything 3 GPU tests alone: the CUDA lanes set process-wide numerics knobs while they build their backend.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class Da3GpuKnobsCollection
{
    public const string Name = "Da3GpuKnobs";
}
