using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.TrellisV2;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The weight memory of a Grog3D run when one stage is resident at a time (upstream keeps every network on the device at once and asks for 48 GB): the stages in the
/// order they run, with their parameter counts, and the device size the largest of them needs. The two flows are counted exactly from their architecture; VGGT-Omega, the
/// DINOv3 encoder and the decoders from the size of their files and the type they are stored in (F32, F32, F16).
/// <para>Weights only. The activations of the aggregator grow with the views times the tokens per view and attention with its square; those, the sparse flow's tokens and the
/// shape decoder's feature volume are measured in a run, not planned here.</para>
/// <para>Non-commercial: Grog3D and VGGT-Omega are released under research-only licences; not for a hosted service.</para></summary>
public static class Grog3DMemoryPlan
{
    /// <summary>Stage names in run order.</summary>
    public const string Vggt = "vggt-omega", Dino = "dinov3", StructureFlow = "structure-flow", StructureDecoder = "structure-decoder", GeometryFlow = "geometry-flow",
        ShapeDecoder = "shape-decoder";

    /// <summary>The stages of the geometry path in run order, sized from the files of <paramref name="files"/>.</summary>
    public static IReadOnlyList<Grog3DStageMemory> Stages(Grog3DModelFiles files)
    {
        ArgumentNullException.ThrowIfNull(files);
        return
        [
            new(Vggt, FileParameters(files.Vggt, 4)),
            new(Dino, FileParameters(files.Dino, 4)),
            new(StructureFlow, FlowParameters(Grog3DRelease.StructureFlow)),
            new(StructureDecoder, FileParameters(files.StructureDecoder, 2)),
            new(GeometryFlow, FlowParameters(Grog3DRelease.GeometryFlow)),
            new(ShapeDecoder, FileParameters(files.ShapeDecoder, 2)),
        ];
    }

    /// <summary>The weights of the largest stage when each parameter is held as <paramref name="type"/>: what a device needs for weights if one stage is resident at a time.</summary>
    public static long PeakWeightBytes(IReadOnlyList<Grog3DStageMemory> stages, DType type) => stages.Max(s => s.Bytes(type));

    /// <summary>The weights of every stage together: what the device needs if all stay resident (upstream's way).</summary>
    public static long TotalWeightBytes(IReadOnlyList<Grog3DStageMemory> stages, DType type) => stages.Sum(s => s.Bytes(type));

    /// <summary>Whether the largest stage's weights at <paramref name="type"/> plus <paramref name="activationBytes"/> fit in <paramref name="deviceBytes"/>.</summary>
    public static bool Fits(IReadOnlyList<Grog3DStageMemory> stages, DType type, long activationBytes, long deviceBytes)
        => PeakWeightBytes(stages, type) + activationBytes <= deviceBytes;

    /// <summary>A table of the stages (parameters, bytes as F32 and as 16-bit) with the resident-at-once and one-at-a-time totals, for logs and docs.</summary>
    public static string Describe(IReadOnlyList<Grog3DStageMemory> stages)
    {
        StringBuilder text = new();
        text.AppendLine("stage              parameters   F32 GB   16-bit GB");
        foreach (Grog3DStageMemory stage in stages)
        {
            text.AppendLine($"{stage.Stage,-18} {stage.Parameters / 1e9,8:F3} B {Gb(stage.Bytes(DType.F32)),8:F2} {Gb(stage.Bytes(DType.BF16)),10:F2}");
        }

        text.AppendLine($"all resident       {stages.Sum(s => s.Parameters) / 1e9,8:F3} B {Gb(TotalWeightBytes(stages, DType.F32)),8:F2} {Gb(TotalWeightBytes(stages, DType.BF16)),10:F2}");
        text.Append($"one at a time      {"",10}   {Gb(PeakWeightBytes(stages, DType.F32)),8:F2} {Gb(PeakWeightBytes(stages, DType.BF16)),10:F2}");
        return text.ToString();
    }

    /// <summary>The parameters of a flow of architecture <paramref name="config"/>: every tensor its key map expects.</summary>
    public static long FlowParameters(Trellis2FlowConfig config)
    {
        long total = 0;
        foreach (ShapeVaeKeyMap.TensorSpec spec in Trellis2FlowKeyMap.Specs(config))
        {
            long elements = 1;
            foreach (long dimension in spec.Shape)
            {
                elements *= dimension;
            }

            total += elements;
        }

        return total;
    }

    private static long FileParameters(string path, int bytesPerParameter) => new FileInfo(path).Length / bytesPerParameter;

    private static double Gb(long bytes) => bytes / (1024.0 * 1024.0 * 1024.0);
}
