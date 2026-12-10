using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Every BiRefNet v1 checkpoint on CUDA against the upstream PyTorch CPU F32 reference, stage by stage: once with both TF32 knobs
/// pinned off (F32) and once with the engine's default knobs. Needs <c>BIREFNET_&lt;NAME&gt;_PATH</c> and <c>BIREFNET_&lt;NAME&gt;_REF</c>
/// (see <c>BiRefNetMattingParityTests</c>) and a CUDA device; otherwise each test is reported as skipped.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Da3GpuKnobsCollection.Name)]
public sealed class BiRefNetGpuParityTests(ITestOutputHelper output)
{
    private const double Fp32Tolerance = 1e-4;

    // TF32 rounds every GEMM and the attention to 10 mantissa bits; the bound is a ceiling, and the measured numbers are in the status document.
    private const double Tf32Tolerance = 5e-3;

    private static readonly Lazy<string?> CudaFailure = new(Probe);

    [BiRefNetGpuFact("MATTING")]
    public void Matting_Fp32_MatchesUpstream() => Run("MATTING", fp32: true);

    [BiRefNetGpuFact("GENERAL")]
    public void General_Fp32_MatchesUpstream() => Run("GENERAL", fp32: true);

    [BiRefNetGpuFact("LUCIDA")]
    public void Lucida_Fp32_MatchesUpstream() => Run("LUCIDA", fp32: true);

    [BiRefNetGpuFact("MATTING")]
    public void Matting_DefaultKnobs_NearUpstream() => Run("MATTING", fp32: false);

    [BiRefNetGpuFact("GENERAL")]
    public void General_DefaultKnobs_NearUpstream() => Run("GENERAL", fp32: false);

    [BiRefNetGpuFact("LUCIDA")]
    public void Lucida_DefaultKnobs_NearUpstream() => Run("LUCIDA", fp32: false);

    [BiRefNetGpuFact("LITE")]
    public void Lite_Fp32_MatchesUpstream() => Run("LITE", fp32: true);

    [BiRefNetGpuFact("LITE2K")]
    public void Lite2K_Fp32_MatchesUpstream() => Run("LITE2K", fp32: true);

    [BiRefNetGpuFact("512")]
    public void Size512_Fp32_MatchesUpstream() => Run("512", fp32: true);

    [BiRefNetGpuFact("HR")]
    public void HighResolution2048_Fp32_MatchesUpstream() => Run("HR", fp32: true);

    [BiRefNetGpuFact("DYNAMIC")]
    public void Dynamic_Fp32_MatchesUpstream() => Run("DYNAMIC", fp32: true);

    [BiRefNetGpuFact("V2")]
    public void V2_Fp32_MatchesUpstream() => Run("V2", fp32: true, stages: 18);

    [BiRefNetGpuFact("V2LITE")]
    public void V2Lite_Fp32_MatchesUpstream() => Run("V2LITE", fp32: true, stages: 18);

    [BiRefNetGpuFact("V2")]
    public void V2_DefaultKnobs_NearUpstream() => Run("V2", fp32: false, stages: 18);

    [BiRefNetGpuFact("V2LITE")]
    public void V2Lite_DefaultKnobs_NearUpstream() => Run("V2LITE", fp32: false, stages: 18);

    private void Run(string name, bool fp32, int stages = 14)
    {
        using IBackend device = Open(fp32);
        BiRefNetStageParity.Report report = BiRefNetStageParity.Run(device,
            Environment.GetEnvironmentVariable($"BIREFNET_{name}_PATH")!, Environment.GetEnvironmentVariable($"BIREFNET_{name}_REF")!, matteRuns: 2);

        string lane = fp32 ? "CudaFp32" : "CudaDefault";
        foreach (BiRefNetStageParity.StageError stage in report.Stages)
            output.WriteLine($"{lane} {name} {stage.Stage,-18} relRMS {stage.RelativeRms:E2} maxAbs {stage.MaxAbs:E2} at {stage.Seconds:0.00} s");
        output.WriteLine($"{lane} {name} matte max {report.MatteMaxLevels} levels, {report.PixelsOffByMoreThanOneLevel}/{report.Pixels} pixels off by more than one; "
            + $"whole-image seconds {string.Join(", ", report.MatteSeconds.Select(s => s.ToString("0.00")))}");

        double tolerance = fp32 ? Fp32Tolerance : Tf32Tolerance;
        Assert.Equal(stages, report.Stages.Count);
        Assert.All(report.Stages, stage => Assert.True(stage.RelativeRms < tolerance, $"{stage.Stage}: relRMS {stage.RelativeRms:E2}"));
        Assert.True(report.PixelsOffByMoreThanOneLevel <= report.Pixels / 1000, $"{report.PixelsOffByMoreThanOneLevel} pixels off by more than one level");
    }

    // Both knobs are read when the backend is built; whatever override was there before is put back.
    private static IBackend Open(bool fp32)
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

    private static string? Probe()
    {
        try
        {
            using IBackend backend = Open(fp32: true);
            return null;
        }
        catch (Exception ex)
        {
            return $"{ex.GetType().Name}: {ex.Message}";
        }
    }

    /// <summary>A fact reported as skipped (never passed) when the checkpoint, its reference or the device is missing.</summary>
    private sealed class BiRefNetGpuFactAttribute : FactAttribute
    {
        public BiRefNetGpuFactAttribute(string name)
        {
            foreach (string variable in new[] { $"BIREFNET_{name}_PATH", $"BIREFNET_{name}_REF" })
            {
                if (File.Exists(Environment.GetEnvironmentVariable(variable))) continue;
                Skip = $"SKIPPED: {variable} is unset or not an existing file; the GPU comparison did not run.";
                return;
            }
            if (CudaFailure.Value is { } failure) Skip = $"SKIPPED: no usable CUDA device ({failure}); the GPU comparison did not run.";
        }
    }
}
