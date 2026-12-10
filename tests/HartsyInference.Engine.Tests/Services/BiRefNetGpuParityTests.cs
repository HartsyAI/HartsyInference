using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The BiRefNet checkpoints on the GPU against the upstream PyTorch CPU F32 reference, stage by stage: on CUDA once with both TF32 knobs
/// pinned off (F32) and once with the engine's default knobs, and one checkpoint of each network on Vulkan. Needs <c>BIREFNET_&lt;NAME&gt;_PATH</c> and <c>BIREFNET_&lt;NAME&gt;_REF</c>
/// (see <c>BiRefNetMattingParityTests</c>) and the device; otherwise each test is reported as skipped.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Da3GpuKnobsCollection.Name)]
public sealed class BiRefNetGpuParityTests(ITestOutputHelper output)
{
    private const double Fp32Tolerance = 1e-4;

    // TF32 rounds every GEMM and the attention to 10 mantissa bits; the bound is a ceiling, and the measured numbers are in the status document.
    private const double Tf32Tolerance = 5e-3;

    // BiRefNet-v2's default also runs the backbone attention in F16. The worst stage is bb_2, the backbone's output after its third tapped block: 5.4e-3 for lite
    // (block 8 of 12; bb_0 and bb_1 reach 5.2e-3 and 5.3e-3) and 1.4e-3 for dis5k (block 18 of 24). The decoder stages stay below 4.4e-3. Upstream's own bf16
    // autocast is up to 1.9e-2 (dis5k, bb_2) and 3.4e-2 (lite, bb_0) off its F32 path (tests/python-reference/dump_birefnet_v2.py --device cuda).
    private const double V2DefaultTolerance = 8e-3;

    private static readonly Lazy<string?> CudaFailure = new(() => Probe(() => Open(fp32: true))), VulkanFailure = new(() => Probe(() => new VulkanBackend()));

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

    [BiRefNetGpuFact("GENERAL", vulkan: true)]
    public void General_Vulkan_MatchesUpstream() => Run("GENERAL", fp32: true, vulkan: true);

    [BiRefNetGpuFact("V2", vulkan: true)]
    public void V2_Vulkan_MatchesUpstream() => Run("V2", fp32: true, stages: 18, vulkan: true);

    [BiRefNetGpuFact("V2LITE", vulkan: true)]
    public void V2Lite_Vulkan_MatchesUpstream() => Run("V2LITE", fp32: true, stages: 18, vulkan: true);

    private void Run(string name, bool fp32, int stages = 14, bool vulkan = false)
    {
        using ExactKnobs knobs = new(fp32);   // held while the model loads: BiRefNet-v2 reads one of them there
        using IBackend device = vulkan ? new VulkanBackend() : Open(fp32);
        BiRefNetStageParity.Report report = BiRefNetStageParity.Run(device,
            Environment.GetEnvironmentVariable($"BIREFNET_{name}_PATH")!, Environment.GetEnvironmentVariable($"BIREFNET_{name}_REF")!, matteRuns: 2);

        string lane = vulkan ? "Vulkan" : fp32 ? "CudaFp32" : "CudaDefault";
        foreach (BiRefNetStageParity.StageError stage in report.Stages)
            output.WriteLine($"{lane} {name} {stage.Stage,-18} relRMS {stage.RelativeRms:E2} maxAbs {stage.MaxAbs:E2} at {stage.Seconds:0.00} s");
        output.WriteLine($"{lane} {name} matte max {report.MatteMaxLevels} levels, {report.PixelsOffByMoreThanOneLevel}/{report.Pixels} pixels off by more than one; "
            + $"whole-image seconds {string.Join(", ", report.MatteSeconds.Select(s => s.ToString("0.00")))}");

        double tolerance = fp32 ? Fp32Tolerance : name.StartsWith("V2", StringComparison.Ordinal) ? V2DefaultTolerance : Tf32Tolerance;
        Assert.Equal(stages, report.Stages.Count);
        Assert.All(report.Stages, stage => Assert.True(stage.RelativeRms < tolerance, $"{stage.Stage}: relRMS {stage.RelativeRms:E2}"));
        Assert.True(report.PixelsOffByMoreThanOneLevel <= report.Pixels / 1000, $"{report.PixelsOffByMoreThanOneLevel} pixels off by more than one level");
    }

    // Both knobs are read when the backend is built.
    internal static CudaBackend Open(bool fp32)
    {
        using ExactKnobs knobs = new(fp32);
        return new CudaBackend(0, Ernie5ModelGpuParityTests.PtxDirectory());
    }

    /// <summary>Holds the two TF32 knobs at exact F32 or at the engine's default, and puts back whatever override was there before.</summary>
    internal sealed class ExactKnobs : IDisposable
    {
        private readonly (Knob<bool> Knob, bool? Previous)[] _held;

        public ExactKnobs(bool fp32)
        {
            _held = [.. new[] { EngineKnobs.NoTf32, EngineKnobs.SdpaNoTf32 }.Select(knob => (knob, KnobStore.HasOverride(knob) ? knob.Value : (bool?)null))];
            foreach ((Knob<bool> knob, _) in _held) KnobStore.Set(knob, fp32);
        }

        public void Dispose()
        {
            foreach ((Knob<bool> knob, bool? previous) in _held)
            {
                if (previous is { } value) KnobStore.Set(knob, value);
                else KnobStore.Clear(knob);
            }
        }
    }

    private static string? Probe(Func<IBackend> open)
    {
        try
        {
            using IBackend backend = open();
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
        public BiRefNetGpuFactAttribute(string name, bool vulkan = false)
        {
            foreach (string variable in new[] { $"BIREFNET_{name}_PATH", $"BIREFNET_{name}_REF" })
            {
                if (File.Exists(Environment.GetEnvironmentVariable(variable))) continue;
                Skip = $"SKIPPED: {variable} is unset or not an existing file; the GPU comparison did not run.";
                return;
            }
            if ((vulkan ? VulkanFailure : CudaFailure).Value is { } failure) Skip = $"SKIPPED: no usable {(vulkan ? "Vulkan" : "CUDA")} device ({failure}); the GPU comparison did not run.";
        }
    }
}
