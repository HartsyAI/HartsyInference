using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Vision;

/// <summary>Tells a Depth Anything 3 checkpoint from its own tensors, so a file named by <c>--model-path</c> alone routes to it: the dual head's ray-branch fusion block and
/// the head's input LayerNorm, whose width (twice the backbone's, since a tap concatenates two outputs) names the size (768 for SMALL, 1536 for BASE); or, for the single-view large
/// models, the sky decoder with no ray branch.</summary>
public static class Da3Checkpoints
{
    private const string RayBlockKey = "model.head.scratch.refinenet1_aux.out_conv.weight";
    private const string HeadNormKey = "model.head.norm.weight";

    /// <summary>True when the probe's tensors are a SMALL or BASE any-view Depth Anything 3 (official names; the Comfy-Org repack names its backbone differently but its head the same).</summary>
    public static bool IsAnyViewDepthAnything3(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasAllKeys([RayBlockKey, HeadNormKey])
            && probe.Shapes.TryGetValue(HeadNormKey, out Core.Tensors.TensorShape shape) && shape.Rank == 1 && shape[0] is 768 or 1536;
    }

    private const string SkyKey = "model.head.scratch.sky_output_conv2.0.weight";
    private const string ProjectKey = "model.head.projects.0.weight";

    /// <summary>True when the probe's tensors are a single-view large Depth Anything 3 (mono or metric, official or Comfy-Org names): the sky decoder, no ray branch, and a head that
    /// reads 1024-wide tokens. The two models share every tensor name and shape, so a file alone cannot say which it is: it runs as the mono model (relative depth) and a metric
    /// request for it is refused (use the <c>da3-metric-l</c> row).</summary>
    public static bool IsSingleViewDepthAnything3(CheckpointProbe probe)
    {
        ArgumentNullException.ThrowIfNull(probe);
        return probe.HasAllKeys([SkyKey, ProjectKey]) && !probe.Keys.Contains(RayBlockKey)
            && probe.Shapes.TryGetValue(ProjectKey, out Core.Tensors.TensorShape shape) && shape.Rank == 4 && shape[1] == 1024;
    }
}
