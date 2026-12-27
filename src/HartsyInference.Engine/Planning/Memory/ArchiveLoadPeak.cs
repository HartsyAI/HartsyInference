using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One materialized tensor at a time, in the same order as the lazy archive loader.</summary>
internal readonly record struct ArchiveLoadPeak(long Retained, long Peak)
{
    /// <summary>Reordering and widening overlap the source in separate phases. Each read produces a new
    /// output even for aliased storage. Previous outputs survive both phases of the next read.</summary>
    internal static ArchiveLoadPeak Calculate(IReadOnlyList<PytorchTensorDescriptor> tensors, DType target)
    {
        long retained = 0;
        long peak = 0;
        checked
        {
            foreach (PytorchTensorDescriptor tensor in tensors)
            {
                long source = tensor.DType.ComputeByteCount(tensor.Shape.ElementCount);
                long output = target.ComputeByteCount(tensor.Shape.ElementCount);
                long temporary = tensor.RequiresReorder ? source : 0;
                if (tensor.DType != target) temporary = Math.Max(temporary, output);
                peak = Math.Max(peak, retained + source + temporary);
                retained += output;
            }
            return new ArchiveLoadPeak(retained, peak);
        }
    }
}
