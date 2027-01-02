using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.ThreeD.Models.ActionMeshV2;

/// <summary>Shared projection and normalization for the pinned F32 ActionMeshV2 checkpoints.</summary>
internal sealed class ActionMeshLayers(IBackend backend, HfQuantCheckpoint checkpoint)
{
    /// <summary>Applies a checkpoint projection to row-major token storage.</summary>
    internal void Linear(Tensor output, Tensor input, string name, bool bias = true)
    {
        int width = (int)output.Shape[1];
        using Tensor weight = Borrow(name + ".weight", new TensorShape(width, input.Shape[1]));
        using Tensor? offset = bias ? Borrow(name + ".bias", new TensorShape(width)) : null;
        backend.Linear(output, input, weight, offset);
    }

    /// <summary>Applies the trained affine layer normalization.</summary>
    internal void Normalize(Tensor output, Tensor input, string name)
    {
        TensorShape vector = new(input.Shape[1]);
        using Tensor weight = Borrow(name + ".weight", vector);
        using Tensor offset = Borrow(name + ".bias", vector);
        backend.LayerNorm(output, input, weight, offset, 1e-5f);
    }

    /// <summary>Applies an in-place RMS normalization shared across the attention heads.</summary>
    internal void HeadNorm(Tensor data, string name, int headWidth, float epsilon)
    {
        using Tensor weight = Borrow(name + ".weight", new TensorShape(headWidth));
        using Tensor rows = data.Reshape(new TensorShape(data.ElementCount / headWidth, headWidth));
        using Tensor normalized = new(rows.Shape, DType.F32);
        backend.RmsNorm(normalized, rows, weight, epsilon);
        backend.CopyInto(rows, normalized);
    }

    private Tensor Borrow(string key, TensorShape shape)
    {
        if (!checkpoint.Weights.TryGetValue(key, out HfQuantWeight? weight) || weight.Shape != shape || weight.StoredDType != DType.F32)
            throw new InvalidDataException($"Expected {key} {shape} in F32.");
        return checkpoint.Borrow(key);
    }
}
