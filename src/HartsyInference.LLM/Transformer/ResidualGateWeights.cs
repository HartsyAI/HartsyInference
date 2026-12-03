using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>Resolves a learned per-channel residual-gate parameter into the <c>alpha</c> and <c>beta</c> vectors <see cref="GenericTransformer"/> joins a sublayer with:
/// <c>alpha ⊙ residual + beta ⊙ sublayer</c>. Muse Spark and Ergo share the form and differ in the temperature and the floor.</summary>
public static class ResidualGateWeights
{
    /// <summary><c>beta = σ(g/T)</c> and <c>alpha = sqrt(max(σ(−g/T)·(1 + beta), floor))</c>, evaluated in double and stored F32.
    /// Muse Spark uses its checkpoint's temperature and a floor of 1e-3 on <c>alpha²</c>; Ergo uses temperature 1 and no floor, so its residual weight is
    /// <c>sqrt(1 + σ(g))·exp(−softplus(g)/2)</c> as its reference computes it.</summary>
    /// <param name="gate">The checkpoint's gate parameter, any dtype <see cref="GenericTransformer.EnsureF32"/> widens; not disposed.</param>
    /// <param name="temperature">Divides each parameter before the sigmoid; positive.</param>
    /// <param name="alphaSquaredFloor">Lower bound on <c>alpha²</c>; 0 for none.</param>
    /// <returns>New F32 tensors the caller owns, each as long as <paramref name="gate"/>.</returns>
    public static (Tensor Alpha, Tensor Beta) Resolve(Tensor gate, float temperature, float alphaSquaredFloor)
    {
        ArgumentNullException.ThrowIfNull(gate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(temperature);
        ArgumentOutOfRangeException.ThrowIfNegative(alphaSquaredFloor);
        Tensor g = GenericTransformer.EnsureF32(gate);
        ReadOnlySpan<float> src = g.AsReadOnlySpan<float>();
        Tensor alpha = new(new TensorShape(src.Length), DType.F32);
        Tensor beta = new(new TensorShape(src.Length), DType.F32);
        Span<float> a = alpha.AsSpan<float>(), b = beta.AsSpan<float>();
        for (int i = 0; i < src.Length; i++)
        {
            double x = (double)(src[i] / temperature);
            double bi = 1.0 / (1.0 + Math.Exp(-x));
            double alphaSq = 1.0 / (1.0 + Math.Exp(x)) * (1.0 + bi);
            b[i] = (float)bi;
            a[i] = (float)Math.Sqrt(Math.Max(alphaSq, alphaSquaredFloor));
        }
        if (!ReferenceEquals(g, gate)) g.Dispose();
        return (alpha, beta);
    }
}
