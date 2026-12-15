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
    public static void DisableCacheWeightCasts(RecipeContext context, string logTag, bool onlyWithoutNativeFp8Gemm = false)
    {
        foreach (IBackend backend in context.AllBackends)
        {
            if (!backend.Device.IsGpu || (onlyWithoutNativeFp8Gemm && backend.NativeFp8Gemm))
            {
                continue;
            }
            backend.CacheWeightCasts = false;
            Logs.Info($"[{logTag}] CacheWeightCasts disabled on {backend.GetType().Name} (checkpoint-dtype resident, transient per-GEMM dequant).");
        }
    }

    /// <summary>Turns the cast cache off, for as long as the returned handle lives, on every GPU backend that routes fp8 Linears natively
    /// (<see cref="RoutesFp8Natively"/>) when <paramref name="weights"/> holds an fp8 weight kept off that route (a
    /// <c>full_precision_matrix_mult</c> layer). The recipes that keep the cache on there do so because the DiT casts nothing on such a
    /// device; a marked layer does cast, and caching its 16-bit copy would grow until only the cache's headroom floor is left, below what
    /// a large DiT's per-block transients need.</summary>
    /// <remarks>The backends outlive the model, so disposing the handle (the recipe hands it to its pipeline with the weights) puts back
    /// each setting it changed, and a model loaded later gets the cache it would have had. A backend whose cache was already off is left
    /// alone and stays off.</remarks>
    public static IDisposable DisableCacheWeightCastsForMarkedFp8(RecipeContext context, IEnumerable<Core.Tensors.Tensor> weights, string logTag)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(weights);
        int marked = weights.Count(static weight => weight.DType.IsFp8 && weight.SkipNativeFp8Gemm);
        List<IBackend> changed = [];
        if (marked > 0)
        {
            foreach (IBackend backend in context.AllBackends)
            {
                if (!backend.Device.IsGpu || !RoutesFp8Natively(backend) || !backend.CacheWeightCasts)
                {
                    continue;
                }
                backend.CacheWeightCasts = false;
                changed.Add(backend);
            }
            if (changed.Count > 0)
            {
                Logs.Info($"[{logTag}] {marked} fp8 weights are kept off the native fp8 route (full_precision_matrix_mult); their casts "
                    + $"are not cached on {changed.Count} native-fp8 backend(s) while this model is loaded.");
            }
        }
        return new CacheWeightCastsRestore(changed);
    }

    /// <summary>Whether <paramref name="backend"/> runs an unmarked fp8 Linear on a native fp8 route, so that a marked one casts there
    /// although the rest do not: CUDA's native fp8 GEMM (SM 8.9+), or Vulkan's fp8 cooperative-matrix Linear. Vulkan does not report
    /// <see cref="IBackend.NativeFp8Gemm"/>, which every <c>onlyWithoutNativeFp8Gemm</c> caller reads, so it is asked here directly.</summary>
    internal static bool RoutesFp8Natively(IBackend backend) =>
        backend.NativeFp8Gemm || backend is HartsyInference.Vulkan.VulkanBackend { EnableFp8Linear: true };

    /// <summary>Puts <c>CacheWeightCasts</c> back on the backends <see cref="DisableCacheWeightCastsForMarkedFp8"/> turned it off on.</summary>
    private sealed class CacheWeightCastsRestore(List<IBackend> backends) : IDisposable
    {
        private List<IBackend>? _backends = backends;

        public void Dispose()
        {
            List<IBackend>? backends = Interlocked.Exchange(ref _backends, null);
            if (backends is null) return;
            foreach (IBackend backend in backends)
            {
                backend.CacheWeightCasts = true;
            }
        }
    }
}
