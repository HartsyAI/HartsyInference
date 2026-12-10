using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;

namespace HartsyInference.Engine.Recipes;

/// <summary>Backend-flag propagation for recipes: any per-generation backend flag must be applied to EVERY member of
/// <see cref="RecipeContext.AllBackends"/>, not just <see cref="RecipeContext.Backend"/> — with a text encoder or VAE
/// placed on its own GPU, that device's backend needs the same flag or the protection silently doesn't apply there
/// (e.g. an fp8 encoder re-inflating its cast cache on the TE GPU). Callers keep their own trigger conditions; this
/// helper owns only the apply-to-all loop.</summary>
internal static class RecipeBackendFlags
{
    /// <summary>Sets <c>CacheWeightCasts = false</c> (weights stay checkpoint-dtype resident, transient per-GEMM
    /// dequant) on every placement backend. <paramref name="onlyWithoutNativeFp8Gemm"/> restricts the change to
    /// backends lacking a native FP8 GEMM — the Flux rule, where SM 8.9+ hardware wants the cache kept on. A weight marked
    /// <see cref="Core.Tensors.Tensor.SkipNativeFp8Gemm"/> casts on those backends too, and its casts are cached there.</summary>
    /// <remarks>Asks each backend what it is rather than testing its type. The type test named CUDA and Vulkan
    /// explicitly, so a third backend would have been skipped silently — the flag would appear to apply and the VRAM
    /// saving would not happen. A backend that does not cache casts takes the no-op default and is unaffected.</remarks>
    /// <param name="onlyWithNativeFp8Gemm">The opposite restriction: only backends that HAVE a native FP8 GEMM, for a DiT whose
    /// weights marked <see cref="Core.Tensors.Tensor.SkipNativeFp8Gemm"/> cast there although the rest do not.</param>
    public static void DisableCacheWeightCasts(RecipeContext context, string logTag, bool onlyWithoutNativeFp8Gemm = false,
        bool onlyWithNativeFp8Gemm = false)
    {
        foreach (IBackend backend in context.AllBackends)
        {
            if (!backend.Device.IsGpu || (onlyWithoutNativeFp8Gemm && backend.NativeFp8Gemm)
                || (onlyWithNativeFp8Gemm && !backend.NativeFp8Gemm))
            {
                continue;
            }
            backend.CacheWeightCasts = false;
            Logs.Info($"[{logTag}] CacheWeightCasts disabled on {backend.GetType().Name} (checkpoint-dtype resident, transient per-GEMM dequant).");
        }
    }

    /// <summary>Turns the cast cache off on the native-FP8 backends when <paramref name="weights"/> holds an fp8 weight kept off the
    /// native GEMM (a <c>full_precision_matrix_mult</c> layer). The recipes that keep the cache on there do so because the DiT casts
    /// nothing on such a card; a marked layer does cast, and caching its 16-bit copy would grow until only the cache's headroom floor
    /// is left, below what a large DiT's per-block transients need. Returns how many marked fp8 weights it found.</summary>
    public static int DisableCacheWeightCastsForMarkedFp8(RecipeContext context, IEnumerable<Core.Tensors.Tensor> weights, string logTag)
    {
        int marked = weights.Count(static weight => weight.DType.IsFp8 && weight.SkipNativeFp8Gemm);
        if (marked > 0)
        {
            Logs.Info($"[{logTag}] {marked} fp8 weights are kept off the native fp8 GEMM (full_precision_matrix_mult); "
                + "their casts are not cached on native-fp8 cards.");
            DisableCacheWeightCasts(context, logTag, onlyWithNativeFp8Gemm: true);
        }
        return marked;
    }
}
