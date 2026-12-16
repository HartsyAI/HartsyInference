using HartsyInference.Core.Backends;

namespace HartsyInference.LLM.Transformer;

/// <summary>What a one-pass read of <c>n</c> tokens needs from device memory beyond the weights, and the refusal that names the limit before the read starts instead of an out-of-memory
/// error (or a silent spill into shared memory) some minutes in. The estimate follows the F32 activations a <see cref="GenericTransformer"/> prefill holds per token: the residual
/// stream and its normed and attention copies, the query/key/value projections, and the gate, up and activated rows of the MLP; plus, when the cache keeps them, K and V of every layer.</summary>
public static class PrefillMemory
{
    /// <summary>Hidden-width F32 buffers alive at the widest point of a layer.</summary>
    internal const int HiddenBuffers = 6;

    /// <summary>Query-plus-key-plus-value projection buffers (each the width of the projections).</summary>
    internal const int ProjectionBuffers = 2;

    /// <summary>MLP-width F32 buffers alive at once (the gate and up rows; the activation is formed in place). Calibrated on the 3060 with Nemotron Decision (2026-12-16): the card peak grew by 0.24 to 0.26 MB per token of read between 254 and 8,035 tokens; this estimate is 0.26 MB.</summary>
    internal const int MlpBuffers = 2;

    /// <summary>Headroom kept free on top of the estimate for the allocator, the attention workspace and the cast copies.</summary>
    internal const double Headroom = 1.15;

    /// <summary>Device bytes one more token adds to a prefill.</summary>
    public static long BytesPerToken(TransformerConfig config, bool retainsKv)
    {
        ArgumentNullException.ThrowIfNull(config);
        long activations = (long)sizeof(float) * (HiddenBuffers * (long)config.HiddenSize
            + ProjectionBuffers * ((long)config.QDim + 2L * config.KvDim)
            + MlpBuffers * (long)config.IntermediateSize);
        long cache = retainsKv ? (long)sizeof(float) * config.NumLayers * 2L * config.KvDim : 0;
        return activations + cache;
    }

    /// <summary>Bytes a new allocation can take: the driver's free bytes plus what the backend's pool holds idle (a warm service keeps its last read's buffers there, and they are reused).</summary>
    public static long Available(DeviceMemoryUsage usage) => usage.FreeBytes + usage.PoolIdleBytes;

    /// <summary>The longest read that fits in <paramref name="freeBytes"/>, or <see cref="int.MaxValue"/> when the size of the device is unknown (<paramref name="freeBytes"/> is 0 or less).</summary>
    public static int MaxTokens(TransformerConfig config, bool retainsKv, long freeBytes)
    {
        if (freeBytes <= 0) return int.MaxValue;
        long perToken = BytesPerToken(config, retainsKv);
        return (int)Math.Min(int.MaxValue, (long)(freeBytes / (Headroom * perToken)));
    }

    /// <summary>Throws <see cref="NotSupportedException"/> naming the longest read that fits the device's free memory when <paramref name="tokens"/> does not. A backend that does not
    /// report its memory (the CPU) is never refused.</summary>
    public static void Require(IBackend backend, TransformerConfig config, int tokens, bool retainsKv, string what)
    {
        ArgumentNullException.ThrowIfNull(backend);
        Require(backend.GetDeviceMemoryUsage(), config, tokens, retainsKv, what);
    }

    /// <summary><see cref="Require(IBackend, TransformerConfig, int, bool, string)"/> for a memory reading already taken.</summary>
    public static void Require(DeviceMemoryUsage usage, TransformerConfig config, int tokens, bool retainsKv, string what)
    {
        if (usage.TotalBytes <= 0) return;
        long free = Available(usage);
        int fits = MaxTokens(config, retainsKv, free);
        if (tokens > fits)
            throw new NotSupportedException($"{what}: a read of {tokens} tokens needs about {tokens * BytesPerToken(config, retainsKv) / (1024 * 1024)} MiB of device memory for its activations, and {free / (1024 * 1024)} MiB are free; "
                + $"about {fits} tokens fit. Shorten the input or free device memory.");
    }
}
