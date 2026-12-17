using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Vit;

/// <summary>Activations that vision towers share and the backend has no single op for.</summary>
public static class VitActivations
{
    /// <summary>OpenAI CLIP's <c>x·sigmoid(1.702·x)</c>, in place.</summary>
    /// <param name="backend">Backend that runs the ops.</param>
    /// <param name="x">F32 tensor, overwritten.</param>
    public static void QuickGelu(IBackend backend, Tensor x)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(x);
        using Tensor gate = new(x.Shape, DType.F32);
        backend.Scale(gate, x, 1.702f);
        backend.Sigmoid(gate, gate);
        backend.Mul(x, x, gate);
    }
}
