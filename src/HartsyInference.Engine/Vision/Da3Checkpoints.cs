using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Vision;

/// <summary>Tells a Depth Anything 3 any-view checkpoint from its own tensors, so a file named by <c>--model-path</c> alone routes to it: the dual head's ray-branch fusion block and
/// the head's input LayerNorm, whose width (twice the backbone's, since a tap concatenates two outputs) names the size (768 for SMALL, 1536 for BASE).</summary>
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
}
