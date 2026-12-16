using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.Matting;

/// <summary>Real-weight parity of the BiRefNet checkpoints against the upstream PyTorch models on CPU F32, stage by stage (v1: both encoder passes,
/// the squeeze block and each decoder block; v2: the backbone maps, the squeeze block, each image reference, decoder block and edge gate), then the
/// logits and the 8-bit matte. A checkpoint needs <c>BIREFNET_&lt;NAME&gt;_PATH</c> (its
/// verified safetensors) and <c>BIREFNET_&lt;NAME&gt;_REF</c> (the <c>reference.safetensors</c> written by
/// <c>tests/python-reference/dump_birefnet_matting.py</c> or <c>dump_birefnet_v2.py</c>); reported as skipped when either is absent.</summary>
[Trait("Category", "Integration")]
public sealed class BiRefNetMattingParityTests(ITestOutputHelper output)
{
    private const int V1Stages = 14, V2Stages = 18;
    private const double StageTolerance = 1e-4;

    [RealWeightsFact("BIREFNET_MATTING_PATH", "BIREFNET_MATTING_REF")]
    public void Matting_MatchesUpstream() => Run("MATTING");

    [RealWeightsFact("BIREFNET_GENERAL_PATH", "BIREFNET_GENERAL_REF")]
    public void General_MatchesUpstream() => Run("GENERAL");

    [RealWeightsFact("BIREFNET_LUCIDA_PATH", "BIREFNET_LUCIDA_REF")]
    public void Lucida_MatchesUpstream() => Run("LUCIDA");

    // One checkpoint per distinct shape and input size of the other rows.
    [RealWeightsFact("BIREFNET_LITE_PATH", "BIREFNET_LITE_REF")]
    public void Lite_SwinTiny_MatchesUpstream() => Run("LITE");

    [RealWeightsFact("BIREFNET_LITE2K_PATH", "BIREFNET_LITE2K_REF")]
    public void Lite2K_SwinTinyWideInput_MatchesUpstream() => Run("LITE2K");

    [RealWeightsFact("BIREFNET_512_PATH", "BIREFNET_512_REF")]
    public void Size512_MatchesUpstream() => Run("512");

    [RealWeightsFact("BIREFNET_HR_PATH", "BIREFNET_HR_REF")]
    public void HighResolution2048_MatchesUpstream() => Run("HR");

    [RealWeightsFact("BIREFNET_DYNAMIC_PATH", "BIREFNET_DYNAMIC_REF")]
    public void Dynamic_AtTheImagesSize_MatchesUpstream() => Run("DYNAMIC");

    [RealWeightsFact("BIREFNET_V2_PATH", "BIREFNET_V2_REF")]
    public void V2_MatchesUpstream() => Run("V2", V2Stages);

    [RealWeightsFact("BIREFNET_V2LITE_PATH", "BIREFNET_V2LITE_REF")]
    public void V2Lite_MatchesUpstream() => Run("V2LITE", V2Stages);

    /// <summary>The lite checkpoint at 1120×800: no decoder map is a multiple of the 16-cell attention window there, so every window gate pads.</summary>
    [RealWeightsFact("BIREFNET_V2LITE_PATH", "BIREFNET_V2LITE_PADDED_REF")]
    public void V2Lite_WithPaddedWindows_MatchesUpstream() => Run("V2LITE", V2Stages, "V2LITE_PADDED");

    private void Run(string name, int stages = V1Stages, string? reference = null)
    {
        using CpuBackend backend = new();
        BiRefNetStageParity.Report report = BiRefNetStageParity.Run(backend,
            Environment.GetEnvironmentVariable($"BIREFNET_{name}_PATH")!, Environment.GetEnvironmentVariable($"BIREFNET_{reference ?? name}_REF")!);

        foreach (BiRefNetStageParity.StageError stage in report.Stages)
            output.WriteLine($"{name} {stage.Stage,-18} relRMS {stage.RelativeRms:E2} maxAbs {stage.MaxAbs:E2}");
        output.WriteLine($"{name} preprocess maxAbs {report.PreprocessMaxAbs:E2}; matte max {report.MatteMaxLevels} levels, "
            + $"{report.PixelsOffByMoreThanOneLevel}/{report.Pixels} pixels off by more than one; {report.MatteSeconds[0]:0.0} s");

        Assert.Equal(stages, report.Stages.Count);
        Assert.All(report.Stages, stage => Assert.True(stage.RelativeRms < StageTolerance, $"{stage.Stage}: relRMS {stage.RelativeRms:E2}"));
        Assert.True(report.Stages[^1].MaxAbs < 0.05, $"logits maxAbs {report.Stages[^1].MaxAbs:E2}");
        Assert.True(report.PreprocessMaxAbs < 1e-5, $"preprocess maxAbs {report.PreprocessMaxAbs:E2}");
        Assert.True(report.MatteMaxLevels <= 2 && report.PixelsOffByMoreThanOneLevel <= report.Pixels / 1000,
            $"matte max {report.MatteMaxLevels} levels, {report.PixelsOffByMoreThanOneLevel} pixels off by more than one");
    }
}
