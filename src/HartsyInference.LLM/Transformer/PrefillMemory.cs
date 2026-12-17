using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;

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

    /// <summary>The longest read that fits in <paramref name="availableBytes"/> (0 when nothing fits). A device whose size is unknown never gets here: <see cref="Require(DeviceMemoryUsage, TransformerConfig, int, bool, string, long)"/> skips it.</summary>
    public static int MaxTokens(TransformerConfig config, bool retainsKv, long availableBytes)
    {
        if (availableBytes <= 0) return 0;
        long perToken = BytesPerToken(config, retainsKv);
        return (int)Math.Min(int.MaxValue, (long)(availableBytes / (Headroom * perToken)));
    }

    /// <summary>Bytes of <paramref name="weights"/> the device does not hold yet: the first forward of a cold model uploads them, so they come out of the room a read has. A backend that keeps no
    /// weights on a device (the CPU) reports every weight as resident.</summary>
    public static long NotResidentBytes(IBackend backend, IEnumerable<Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(weights);
        DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
        if (usage.TotalBytes <= 0 || usage.WeightBytes < 0) return 0;
        long bytes = 0;
        foreach (Tensor weight in weights)
            if (!backend.IsWeightResident(weight)) bytes += Tensor.ComputeByteSize(weight.Shape, weight.DType);
        return bytes;
    }

    /// <summary>Throws <see cref="ArgumentException"/> (the request's fault, a 400) when <paramref name="tokens"/> would not fit this device even with nothing else on it: the device's total
    /// less <paramref name="weightBytes"/> (the model's own weights) is all a read could ever have. Nothing is uploaded, swept or retried for such a read; a device that does not report its
    /// size is never refused here.</summary>
    public static void RequireEverFits(DeviceMemoryUsage usage, TransformerConfig config, int tokens, bool retainsKv, string what, long weightBytes)
    {
        if (usage.TotalBytes <= 0) return;
        int ceiling = MaxTokens(config, retainsKv, usage.TotalBytes - Math.Max(0, weightBytes));
        if (tokens <= ceiling) return;
        throw new ArgumentException($"{what}: a read of {tokens} tokens needs about {tokens * BytesPerToken(config, retainsKv) / (1024 * 1024)} MiB of device memory for its activations, and this "
            + $"{usage.TotalBytes / (1024 * 1024)} MiB device holds about {ceiling} tokens beside the model's {weightBytes / (1024 * 1024)} MiB of weights even with nothing else on it. Shorten the input.");
    }

    /// <summary><see cref="RequireEverFits(DeviceMemoryUsage, TransformerConfig, int, bool, string, long)"/> for a backend.</summary>
    public static void RequireEverFits(IBackend backend, TransformerConfig config, int tokens, bool retainsKv, string what, IEnumerable<Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(weights);
        DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
        if (usage.TotalBytes <= 0) return;
        long weightBytes = 0;
        foreach (Tensor weight in weights) weightBytes += Tensor.ComputeByteSize(weight.Shape, weight.DType);
        RequireEverFits(usage, config, tokens, retainsKv, what, weightBytes);
    }

    /// <summary>Throws <see cref="OutOfVramException"/> naming the longest read that fits when <paramref name="tokens"/> does not fit what the device has free once the weights that are still to
    /// be uploaded (<paramref name="pendingWeightBytes"/>) have taken their share. A backend that does not report its memory (total of 0 or less) is never refused; a device that reports
    /// no free memory is refused for every read.</summary>
    public static void Require(IBackend backend, TransformerConfig config, int tokens, bool retainsKv, string what, long pendingWeightBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(backend);
        Require(backend.GetDeviceMemoryUsage(), config, tokens, retainsKv, what, pendingWeightBytes);
    }

    /// <summary><see cref="Require(IBackend, TransformerConfig, int, bool, string, long)"/> for a memory reading already taken.</summary>
    public static void Require(DeviceMemoryUsage usage, TransformerConfig config, int tokens, bool retainsKv, string what, long pendingWeightBytes = 0)
    {
        if (usage.TotalBytes <= 0) return;
        long free = usage.AvailableBytes;
        // AvailableBytes is the driver's free bytes plus the pool's idle bytes: the pool's reserved bytes are already out of the driver's free figure, so nothing is counted twice.
        long room = free - Math.Max(0, pendingWeightBytes);
        int fits = MaxTokens(config, retainsKv, room);
        if (tokens <= fits) return;
        string weights = pendingWeightBytes > 0 ? $" ({pendingWeightBytes / (1024 * 1024)} MiB of it still goes to weights not on the device yet)" : "";
        throw new OutOfVramException($"{what}: a read of {tokens} tokens needs about {tokens * BytesPerToken(config, retainsKv) / (1024 * 1024)} MiB of device memory for its activations, and "
            + $"{free / (1024 * 1024)} MiB are free{weights}; about {fits} tokens fit. Shorten the input or free device memory.");
    }
}
