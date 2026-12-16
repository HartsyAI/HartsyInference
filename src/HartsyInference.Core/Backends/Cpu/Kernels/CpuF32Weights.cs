using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Cpu.Kernels;

/// <summary>F32 copies of the F16 and BF16 weights the host kernels have met, one per stored weight. A model that binds a checkpoint's
/// 16-bit tensors as they are runs on kernels that read <c>float*</c>, and pays for the conversion on the first call only.</summary>
/// <remarks>A copy lives as long as the weight it came from: <see cref="Tensor.Dispose"/> releases it, or the collector does. Like a
/// weight uploaded to a GPU, a stored weight must not be rewritten after its first use.</remarks>
internal static class CpuF32Weights
{
    private static readonly ConditionalWeakTable<Tensor, Tensor> Copies = [];

    /// <summary>The weight itself when it is F32, its F32 copy when it is F16 or BF16. Any other type comes back unchanged, for the
    /// kernel's own check to refuse.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Tensor Of(Tensor weight) => weight.DType == DType.F32 ? weight : Widened(weight);

    /// <summary><see cref="Of(Tensor)"/> for an optional bias.</summary>
    [return: NotNullIfNotNull(nameof(weight))]
    internal static Tensor? OfOptional(Tensor? weight) => weight is null ? null : Of(weight);

    private static Tensor Widened(Tensor weight)
    {
        if (weight.DType != DType.F16 && weight.DType != DType.BF16) return weight;
        if (Copies.TryGetValue(weight, out Tensor? copy)) return copy;
        Tensor converted = weight.CastTo(DType.F32);
        if (Copies.TryAdd(weight, converted)) return converted;
        converted.Dispose();   // another thread converted it first
        return Copies.TryGetValue(weight, out copy) ? copy : throw new ObjectDisposedException(nameof(Tensor));
    }

    /// <summary>Frees the copy of a 16-bit weight that is being disposed.</summary>
    internal static void Release(Tensor weight)
    {
        if (Copies.TryGetValue(weight, out Tensor? copy) && Copies.Remove(weight)) copy.Dispose();
    }
}
