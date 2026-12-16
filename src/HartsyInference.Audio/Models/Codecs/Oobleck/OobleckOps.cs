using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs.Oobleck;

/// <summary>Shared load-time transforms for the Oobleck VAE: weight-norm fusion (reusing the codec-wide <see cref="WeightNormFusion"/> helpers) and the logscale snake parameter exponentiation that distinguishes Oobleck's Snake1d from DAC's (parameters are stored as logs; the runtime value is <c>exp(param)</c>, computed once here so the hot path uses <see cref="HartsyInference.Core.Backends.IBackend.Snake"/> directly).</summary>
internal static unsafe class OobleckOps
{
    /// <summary>Loads a snake's <c>{prefix}.alpha</c> / <c>{prefix}.beta</c> (stored <c>[1, dim, 1]</c>, logscale) as exponentiated <c>[dim]</c> tensors ready for the snake-beta kernel.</summary>
    public static (Tensor Alpha, Tensor Beta) LoadSnake(IReadOnlyDictionary<string, Tensor> w, string prefix, int dim,
        ICollection<IDisposable> owned)
    {
        Tensor alpha = ExpReshaped(w[$"{prefix}.alpha"], dim, owned);
        Tensor beta = ExpReshaped(w[$"{prefix}.beta"], dim, owned);
        return (alpha, beta);
    }

    /// <summary>Fuses a weight-normed conv at <paramref name="prefix"/> into a new tensor registered in <paramref name="owned"/>.</summary>
    public static Tensor LoadFused(IReadOnlyDictionary<string, Tensor> w, string prefix, ICollection<IDisposable> owned)
    {
        Tensor fused = WeightNormFusion.LoadFused(w, prefix);
        owned.Add(fused);
        return fused;
    }

    /// <summary>Fuses a weight-normed ConvTranspose1d's <c>{prefix}.weight_g</c> / <c>.weight_v</c>.</summary>
    /// <remarks>diffusers wraps transpose convs with torch's DEFAULT dim-0 weight_norm, so the norm is per
    /// INPUT channel (g shape <c>[C_in, 1, 1]</c>, verified against the ACE-Step 1.5 vae safetensors
    /// header) — the axis-0-keyed <see cref="WeightNormFusion.Fuse"/> applies verbatim. This differs
    /// from EnCodec's per-output-channel <c>WeightNormFusionT</c> convention.</remarks>
    public static Tensor LoadFusedTransposeWeight(IReadOnlyDictionary<string, Tensor> w, string prefix,
        ICollection<IDisposable> owned)
    {
        Tensor fused = WeightNormFusion.Fuse(w[$"{prefix}.weight_g"], w[$"{prefix}.weight_v"]);
        owned.Add(fused);
        return fused;
    }

    /// <summary>The exponentiated table is a new owned tensor, registered the moment it exists; a widened copy of <paramref name="raw"/> is freed here.</summary>
    private static Tensor ExpReshaped(Tensor raw, int dim, ICollection<IDisposable> owned)
    {
        Tensor f32 = TensorCasts.EnsureF32(raw);
        try
        {
            if (f32.Shape.ElementCount != dim)
                throw new ArgumentException($"Snake parameter has {f32.Shape.ElementCount} elements; expected {dim}.");
            Tensor result = new(new TensorShape(dim), DType.F32);
            owned.Add(result);
            float* src = (float*)f32.DataPointer;
            float* dst = (float*)result.DataPointer;
            for (int i = 0; i < dim; i++) dst[i] = MathF.Exp(src[i]);
            return result;
        }
        finally
        {
            if (!ReferenceEquals(f32, raw)) f32.Dispose();
        }
    }
}
