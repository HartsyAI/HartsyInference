using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer.Quant;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>The F32 host reference for a selected Mistral 5 routed expert.</summary>
public static class Mistral5Expert
{
    /// <summary>Applies the packed ungated expert with a caller-owned intermediate tensor.</summary>
    public static void Forward(IBackend backend, Tensor output, Tensor input, Tensor hidden, PackedMxfp4Expert expert, float clamp)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(expert);
        if (backend.Device != DeviceKind.Cpu || output.Device != backend.Device
            || input.Device != backend.Device || hidden.Device != backend.Device)
        {
            throw new NotSupportedException("The Mistral 5 packed expert reference takes host tensors.");
        }
        if (expert.Gate is not null)
            throw new ArgumentException("Mistral 5 routed experts are ungated.", nameof(expert));
        if (clamp <= 0f || !float.IsFinite(clamp))
            throw new ArgumentOutOfRangeException(nameof(clamp));

        PackedMxfp4Linear.Apply(hidden, input, expert.Up.Packed, expert.Up.Recipe);
        Activate(backend, hidden, clamp);
        PackedMxfp4Linear.Apply(output, hidden, expert.Down.Packed, expert.Down.Recipe);
    }

    /// <summary>Applies the shared tanh-clamped squared-ReLU activation in place.</summary>
    internal static void Activate(IBackend backend, Tensor hidden, float clamp)
    {
        backend.Scale(hidden, hidden, 1f / clamp);
        backend.Tanh(hidden, hidden);
        backend.Scale(hidden, hidden, clamp);
        backend.Clamp(hidden, hidden, 0f, float.PositiveInfinity);
        backend.Mul(hidden, hidden, hidden);
    }
}
