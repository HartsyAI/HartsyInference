using System.Diagnostics.CodeAnalysis;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>The key a retained prefix is stored under: the tenant, the model that holds it, the image it was built with (none for text), and the caller's prefix key. Each
/// part before the last is length-prefixed, so two different scopes can never produce the same key, whatever characters the names contain.</summary>
public static class PrefixCacheScope
{
    /// <summary>The store key for <paramref name="prefixKey"/> under <paramref name="tenant"/>'s copy of <paramref name="model"/>.</summary>
    public static string Key(string tenant, string model, string prefixKey, string? imageHash = null) =>
        $"{Part(tenant)}|{Part(model)}|{Part(imageHash ?? "")}|{prefixKey}";

    /// <summary>The store key for <paramref name="request"/>'s prefix on <paramref name="slot"/>, or false when the request takes no prefix-cache hit there: it names no
    /// prefix key, or the slot holds an SSM model or the V4.1 host, which keep their own sequence state and take no prefix hits in this version. Checkout and check-in both
    /// use this one answer.</summary>
    internal static bool TryKey(TextDeviceSlot slot, TextRequest request, [NotNullWhen(true)] out string? key)
    {
        if (request.PrefixCacheKey is not { Length: > 0 } prefixKey || slot.SsmPipeline is not null
            || slot.HostReference is not null || slot.Inkling2 is not null)
        {
            key = null;
            return false;
        }
        // The model part is the loaded path as a raw string: a path differing only in case is another scope, which costs an extra miss but never gives a wrong hit.
        key = Key(request.TenantId ?? TenantContext.Local, slot.LoadedPath ?? "", prefixKey);
        return true;
    }

    /// <summary>The scope a recurrent model that keeps its last conversation (<see cref="LLM.Ssm.ISsmPrefixReuse"/>, Qwen4) reuses its state
    /// under, or false when it may not: the slot holds no such model, the request frees the model after it, or
    /// <c>vram.textPrefixReuse</c> is off. The model keeps one state, so
    /// the scope only decides whether a request may start from it: the same tenant, the same model and the same prefix key. A request with no
    /// key takes its tenant's conversation on that model, so one tenant's state never serves another's; the prompt must still start with the
    /// state's tokens.</summary>
    internal static bool TrySsmKey(TextDeviceSlot slot, TextRequest request, [NotNullWhen(true)] out string? key)
    {
        if (slot.SsmModel?.Model is not LLM.Ssm.ISsmPrefixReuse || request.AlwaysFreeMemory == true ||
            !Core.Configuration.EngineKnobs.TextPrefixReuse.Value)
        {
            key = null;
            return false;
        }
        key = Key(request.TenantId ?? TenantContext.Local, slot.LoadedPath ?? "", request.PrefixCacheKey ?? "");
        return true;
    }

    private static string Part(string text) => $"{text.Length}:{text}";
}
