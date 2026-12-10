using System.Diagnostics;
using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthPro2;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>
/// What Depth Pro 2's attention precision and TF32 cost in accuracy and buy in speed, on CUDA, on real photographs: for each arm (exact F32; F16 or BF16 fused
/// attention; TF32 GEMMs; both) it times one warm image and writes the metric depth in metres and the focal length, so a script can compare the arms with the exact
/// arm and with the official Python. Needs <c>HARTSY_DEPTHPRO2_WEIGHTS</c>, <c>HARTSY_DEPTHPRO2_FOCAL_WEIGHTS</c>, <c>HARTSY_DEPTHPRO2_SIZE</c> (s, b, l, h),
/// <c>HARTSY_DEPTHPRO2_RAWS</c> (semicolon-separated interleaved RGB24 files of 1024x576) and <c>HARTSY_DEPTHPRO2_DUMPDIR</c>; otherwise it is reported as skipped.
/// </summary>
[Trait("Category", "GpuIntegration")]
[Collection(DepthPro2GpuKnobsCollection.Name)]
public sealed class DepthPro2PrecisionExperimentTests(ITestOutputHelper output)
{
    private const int Width = 1024, Height = 576;
    private static readonly Lazy<string?> CudaFailure = new(Probe);

    private static readonly (string Name, string? Attention, bool Tf32)[] Arms =
    [
        ("exact", null, false), ("f16", "f16", false), ("bf16", "bf16", false), ("tf32", null, true), ("f16tf32", "f16", true), ("bf16tf32", "bf16", true),
    ];

    [PrecisionFact]
    public void Arms_TimeAndDumpMetricDepth()
    {
        using SafeTensorsLoader depthLoader = Load("HARTSY_DEPTHPRO2_WEIGHTS");
        using SafeTensorsLoader focalLoader = Load("HARTSY_DEPTHPRO2_FOCAL_WEIGHTS");
        string size = Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_SIZE")!.ToLowerInvariant();
        DepthPro2Preset preset = size switch { "b" => DepthPro2Preset.Base, "l" => DepthPro2Preset.Large, "h" => DepthPro2Preset.HugePlus, _ => DepthPro2Preset.Small };
        string dumpDir = Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_DUMPDIR")!;
        Directory.CreateDirectory(dumpDir);
        string[] raws = Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_RAWS")!.Split(';', StringSplitOptions.RemoveEmptyEntries);
        int runs = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_DEPTHPRO2_RUNS"), out int n) && n > 0 ? n : 15;
        using CudaBackend device = new(0, Ernie5ModelGpuParityTests.PtxDirectory());

        foreach ((string arm, string? attention, bool tf32) in Arms)
        {
            KnobStore.Set(EngineKnobs.DepthPro2Attention, attention);
            KnobStore.Set(EngineKnobs.DepthPro2Tf32, tf32);
            try
            {
                DepthPro2Model model = new(new DepthPro2Network(preset, depthLoader.GetAllTensors()));
                DepthPro2FocalEstimator estimator = new(focalLoader.GetAllTensors());
                for (int photo = 0; photo < raws.Length; photo++)
                {
                    byte[] image = File.ReadAllBytes(raws[photo]);
                    Assert.Equal(Width * Height * 3, image.Length);
                    for (int i = 0; i < 3; i++) model.Predict(device, [image], Width, Height, null, estimator, keepInverseDepth: false);
                    List<double> times = [];
                    DepthPro2Prediction last = null!;
                    for (int i = 0; i < runs; i++)
                    {
                        device.Sync();
                        Stopwatch clock = Stopwatch.StartNew();
                        last = model.Predict(device, [image], Width, Height, null, estimator, keepInverseDepth: false);
                        device.Sync();
                        times.Add(clock.Elapsed.TotalMilliseconds);
                    }

                    times.Sort();
                    output.WriteLine($"TIME {preset.Name} photo{photo} {arm}: min {times[0]:F1} ms, median {times[times.Count / 2]:F1} ms over {runs} runs");
                    byte[] bytes = new byte[last.Maps[0].DepthMeters.Length * sizeof(float)];
                    Buffer.BlockCopy(last.Maps[0].DepthMeters, 0, bytes, 0, bytes.Length);
                    File.WriteAllBytes(Path.Combine(dumpDir, $"{size}-photo{photo}-{arm}.f32"), bytes);
                    File.WriteAllText(Path.Combine(dumpDir, $"{size}-photo{photo}-{arm}.focal.txt"), last.FocalLengthPx.ToString("R", CultureInfo.InvariantCulture));
                }
            }
            finally
            {
                KnobStore.Set(EngineKnobs.DepthPro2Attention, null);
                KnobStore.Set(EngineKnobs.DepthPro2Tf32, false);
            }
        }
    }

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

    /// <summary>A fact reported as skipped when its inputs or a CUDA device are missing.</summary>
    private sealed class PrecisionFactAttribute : FactAttribute
    {
        public PrecisionFactAttribute()
        {
            foreach (string name in new[] { "HARTSY_DEPTHPRO2_WEIGHTS", "HARTSY_DEPTHPRO2_FOCAL_WEIGHTS", "HARTSY_DEPTHPRO2_SIZE", "HARTSY_DEPTHPRO2_RAWS", "HARTSY_DEPTHPRO2_DUMPDIR" })
            {
                if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(name)))
                {
                    Skip = $"SKIPPED: {name} is unset; nothing was measured.";
                    return;
                }
            }

            if (CudaFailure.Value is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}); nothing was measured.";
        }
    }
}
