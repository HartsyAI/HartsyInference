using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>A PLE layer's key and value projection weights on its stage's device backend (borrowed, owned by the trunk), so the two large
/// matrix products run there and only their small outputs come back to the host.</summary>
/// <param name="Backend">The stage's backend.</param>
/// <param name="Key">The <c>[D, E]</c> F32 key projection.</param>
/// <param name="Value">The <c>[d, E]</c> F32 value projection.</param>
internal sealed record Qwen4PleDevice(IBackend Backend, Tensor Key, Tensor Value)
{
    /// <summary>Both projections of <paramref name="emb"/> (<c>[T, E]</c>) on the device, as host rows <c>[T, D]</c> and <c>[T, d]</c>.</summary>
    public (float[] Key, float[] Value) Project(float[] emb, int T, int E, int D, int d)
    {
        using Tensor input = Transformer.HostMath.Tensor(emb, T, E);
        using Tensor key = new(new TensorShape(T, D), DType.F32);
        using Tensor value = new(new TensorShape(T, d), DType.F32);
        Backend.Linear(key, input, Key, null);
        Backend.Linear(value, input, Value, null);
        return (key.AsReadOnlySpan<float>().ToArray(), value.AsReadOnlySpan<float>().ToArray());
    }
}
