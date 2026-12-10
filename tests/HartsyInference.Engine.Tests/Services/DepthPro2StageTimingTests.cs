using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthPro2;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>
/// Where one warm Depth Pro 2 image goes on the CUDA device: the device time of each stage (<c>diagnostics.stageProfile</c>: normalize on the host, the encoder, the head, the
/// read-back, the focal estimator, the metric conversion) over <c>HARTSY_DEPTHPRO2_RUNS</c> warm runs (default 5) of a 1024x576 synthetic image, plus the same runs without the stage syncs.
/// It asserts only that the runs happen and prints <c>STAGE</c> and <c>WARM</c> lines. Needs <c>HARTSY_DEPTHPRO2_WEIGHTS</c>, <c>HARTSY_DEPTHPRO2_FOCAL_WEIGHTS</c> and a CUDA device;
/// otherwise it is reported as skipped (a skip is not a measurement).
/// </summary>
[Trait("Category", "GpuIntegration")]
[Collection(DepthPro2GpuKnobsCollection.Name)]
public sealed class DepthPro2StageTimingTests(ITestOutputHelper output)
{
    private const string WeightsVariable = "HARTSY_DEPTHPRO2_WEIGHTS";
    private const string FocalVariable = "HARTSY_DEPTHPRO2_FOCAL_WEIGHTS";
    private const string RunsVariable = "HARTSY_DEPTHPRO2_RUNS";
    private static readonly Lazy<string?> CudaFailure = new(Probe);

    [StageTimingFact]
    public void WarmImageStages()
    {
        using SafeTensorsLoader depthLoader = Load(WeightsVariable);
        using SafeTensorsLoader focalLoader = Load(FocalVariable);
        DepthPro2Preset preset = Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_SIZE")?.ToLowerInvariant() switch
        {
            "b" => DepthPro2Preset.Base,
            "l" => DepthPro2Preset.Large,
            "h" => DepthPro2Preset.HugePlus,
            _ => DepthPro2Preset.Small,
        };
        // HARTSY_DEPTHPRO2_ATTENTION=f32 (or f16, bf16) sets numerics.depthPro2Attention for this run; unset takes the default.
        if (Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_ATTENTION") is { Length: > 0 } attentionMode) KnobStore.Set(EngineKnobs.DepthPro2Attention, attentionMode);
        DepthPro2Model model = new(new DepthPro2Network(preset, depthLoader.GetAllTensors()));
        DepthPro2FocalEstimator estimator = new(focalLoader.GetAllTensors());
        KnobStore.Clear(EngineKnobs.DepthPro2Attention);
        // HARTSY_DEPTHPRO2_NOCONVF32=1 runs the F32 convolutions on im2col + cuBLAS (numerics.convCudnnF32 off), for an interleaved A/B of the cuDNN route.
        bool convF32Off = Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_NOCONVF32") == "1";
        bool? convF32Previous = KnobStore.HasOverride(EngineKnobs.ConvCudnnF32) ? EngineKnobs.ConvCudnnF32.Value : null;
        if (convF32Off) KnobStore.Set(EngineKnobs.ConvCudnnF32, false);
        using CudaBackend device = new(0, Ernie5ModelGpuParityTests.PtxDirectory());
        if (convF32Previous is { } previousValue) KnobStore.Set(EngineKnobs.ConvCudnnF32, previousValue);
        else KnobStore.Clear(EngineKnobs.ConvCudnnF32);
        int runs = int.TryParse(Environment.GetEnvironmentVariable(RunsVariable), out int n) && n > 0 ? n : 5;
        const int width = 1024, height = 576;
        byte[] image = Frame(width, height);

        model.Predict(device, [image], width, height, null, estimator);
        model.Predict(device, [image], width, height, null, estimator);
        List<double> warm = [];
        DepthPro2Prediction last = null!;
        device.ResetD2hSyncCount();
        long missesBefore = device.GetGpuCacheStats().misses;
        for (int i = 0; i < runs; i++)
        {
            device.Sync();
            Stopwatch clock = Stopwatch.StartNew();
            last = model.Predict(device, [image], width, height, null, estimator);
            device.Sync();
            warm.Add(clock.Elapsed.TotalMilliseconds);
        }

        output.WriteLine($"UPLOADS {preset.Name}: {(device.GetGpuCacheStats().misses - missesBefore) / (double)runs:F1} host-to-device uploads per warm call");
        if (Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_DUMP") is { Length: > 0 } dump)
        {
            // The last warm call's inverse depth and focal length, for comparing two builds on the same input.
            byte[] bytes = new byte[last.Maps[0].InverseDepth!.Length * sizeof(float)];
            Buffer.BlockCopy(last.Maps[0].InverseDepth!, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes($"{dump}-{preset.Name}.f32", bytes);
            File.WriteAllText($"{dump}-{preset.Name}.focal.txt", last.FocalLengthPx.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        }

        output.WriteLine($"WARM {preset.Name}{(convF32Off ? " (im2col convs)" : "")} {width}x{height} without stage syncs: min {warm.Min():F1} ms, median {Median(warm):F1} ms over {runs} runs [{string.Join(", ", warm.Select(ms => ms.ToString("F1")))}]");

        KnobStore.Set(EngineKnobs.StageProfile, true);
        try
        {
            StageProfiler.Reset();
            for (int i = 0; i < runs; i++) model.Predict(device, [image], width, height, null, estimator);
            foreach ((string label, long calls, double totalMs) in StageProfiler.Snapshot())
                output.WriteLine($"STAGE {label}: {totalMs / calls:F1} ms per call over {calls} calls");
        }
        finally
        {
            KnobStore.Set(EngineKnobs.StageProfile, false);
        }

        if (Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_OPS") == "1")
        {
            // The per-op table (CPU wall per backend call) over the warm calls: with the device busy behind the launches, a total near the stage time means the call is launch-bound.
            KnobStore.Set(EngineKnobs.Profile, true);
            try
            {
                HartsyInference.Cuda.Profiling.NvtxRange.ResetProfile();
                for (int i = 0; i < runs; i++) model.Predict(device, [image], width, height, null, estimator);
                device.Sync();
                string path = Path.Combine(Path.GetTempPath(), $"depthpro2-ops-{Guid.NewGuid():N}.txt");
                HartsyInference.Cuda.Profiling.NvtxRange.DumpProfile(path);
                foreach (string line in File.ReadAllLines(path).Take(25)) output.WriteLine($"OPS {line}  (totals over {runs} calls)");
                File.Delete(path);
            }
            finally
            {
                KnobStore.Set(EngineKnobs.Profile, false);
            }
        }

        Assert.True(warm.Count == runs);
    }

    private static double Median(List<double> values)
    {
        List<double> sorted = [.. values.Order()];
        return sorted[sorted.Count / 2];
    }

    // A smooth gradient with a few sinusoids and mild noise.
    private static byte[] Frame(int width, int height)
    {
        Random rng = new(1000);
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                double u = x / (double)width, v = y / (double)height;
                double r = 0.4 + 0.4 * Math.Sin(6 * u) * Math.Cos(4 * v), g = 0.5 - 0.3 * u + 0.2 * v, b = 0.3 + 0.5 * Math.Sin(5 * v);
                int o = (y * width + x) * 3;
                rgb[o] = Clamp(r + rng.NextDouble() * 0.04);
                rgb[o + 1] = Clamp(g + rng.NextDouble() * 0.04);
                rgb[o + 2] = Clamp(b + rng.NextDouble() * 0.04);
            }

        return rgb;
    }

    private static byte Clamp(double value) => (byte)Math.Round(Math.Clamp(value, 0, 1) * 255);

    private static SafeTensorsLoader Load(string variable)
    {
        SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(variable)!);
        return loader;
    }

    private static string? Probe()
    {
        try
        {
            using IBackend backend = new CudaBackend(0, Ernie5ModelGpuParityTests.PtxDirectory());
            return null;
        }
        catch (Exception ex)
        {
            return $"{ex.GetType().Name}: {ex.Message}";
        }
    }

    /// <summary>A fact reported as skipped when the weights or a CUDA device are missing.</summary>
    private sealed class StageTimingFactAttribute : FactAttribute
    {
        public StageTimingFactAttribute()
        {
            foreach (string name in new[] { WeightsVariable, FocalVariable })
            {
                string? path = Environment.GetEnvironmentVariable(name);
                if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                {
                    Skip = $"SKIPPED: {name} is unset or not an existing file; nothing was measured.";
                    return;
                }
            }

            if (CudaFailure.Value is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}); nothing was measured.";
        }
    }
}
