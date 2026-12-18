using HartsyInference.Core.Tensors;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>What one stage of the Grog3D pipeline keeps resident for its weights: the parameter count and the bytes that makes at a storage type. Activations are not
/// included; they grow with the number of views and the lattice and are measured per run.</summary>
/// <param name="Stage">The stage name, as the pipeline reports it.</param>
/// <param name="Parameters">Parameters held while the stage runs.</param>
public sealed record Grog3DStageMemory(string Stage, long Parameters)
{
    /// <summary>The weights' size when each parameter is held as <paramref name="type"/>.</summary>
    public long Bytes(DType type)
    {
        if (type.IsQuantized || type.SizeInBytes <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(type), type, "Only plain floating-point weight storage is planned.");
        }

        return Parameters * type.SizeInBytes;
    }
}
