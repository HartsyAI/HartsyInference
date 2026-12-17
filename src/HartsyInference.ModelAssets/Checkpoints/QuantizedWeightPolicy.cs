using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Checkpoints;

/// <summary>Reconciles a checkpoint's quantized weights with what the backend that will run them can actually hold.</summary>
/// <remarks><para>A backend's packed-weight kernels cover some dtypes and not others. Handing it one it has no kernel
/// for does not fail at load — it fails in the middle of the first GEMM, several minutes and one confusing stack trace
/// later. This pass moves that decision to load time: anything the backend cannot consume packed is widened on the
/// host, which costs memory and is correct, and the log says which weights and why.</para>
/// <para>The LLM loader has carried this rule privately since GGUF text models were wired; no diffusion recipe applied
/// it, which is why a Q2_K or IQ4_NL diffusion GGUF — formats the community publishes routinely — died inside
/// <c>Linear</c> rather than loading slowly. This gives every other model the same behaviour, asked of the backend
/// rather than hardcoded. <c>GgufLanguageModel.PrepareWeights</c> still keeps its own copy of the set, because it
/// widens weights before any backend is chosen and takes a CPU/GPU flag instead; folding it in means giving that load
/// path the backend, which is a change to the text-generation surface rather than to this one.</para></remarks>
public static class QuantizedWeightPolicy
{
    /// <summary>Widens, in place, every weight whose dtype <paramref name="backend"/> cannot hold packed.</summary>
    /// <param name="weights">The converted weight dictionary; entries this replaces are disposed by the returned handle.</param>
    /// <param name="backend">The backend that will consume the weights.</param>
    /// <param name="wideDType">What a widened weight becomes. F16 halves the cost of F32 and is what every dequant kernel targets anyway.</param>
    /// <returns>A handle owning the tensors this created. Disposing it frees them, so it belongs to whatever owns the weight dictionary.</returns>
    public static PreparedWeights PrepareForBackend(IDictionary<string, Tensor> weights, IBackend backend,
        DType wideDType = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return PrepareFor(weights, backend.SupportsResidentQuant, backend.Capabilities.Name, wideDType);
    }

    /// <summary>Widens every weight that ANY of <paramref name="backends"/> cannot hold packed.</summary>
    /// <remarks>A transformer's weights are one set of bytes shared by every device that executes its blocks, so the
    /// question is not what the primary backend can read but what all of them can. Asking the primary alone is how a
    /// CUDA host keeps an int8 weight packed and then hands it to a CPU or F16-less Vulkan shard that has no kernel for
    /// it. The alternative — a differently-packed copy per device — costs a second full weight set to save a decode
    /// that only the weaker device pays for.</remarks>
    public static PreparedWeights PrepareForBackends(IDictionary<string, Tensor> weights,
        IEnumerable<IBackend> backends, DType wideDType = default)
    {
        ArgumentNullException.ThrowIfNull(backends);
        List<IBackend> resolved = backends.ToList();
        if (resolved.Count == 0)
            throw new ArgumentException("At least one backend must execute the weights.", nameof(backends));
        if (resolved.Count == 1)
            return PrepareForBackend(weights, resolved[0], wideDType);

        string name = string.Join(" + ", resolved.Select(backend => backend.Capabilities.Name));
        return PrepareFor(weights, weight => resolved.TrueForAll(backend => backend.SupportsResidentQuant(weight)),
            name, wideDType);
    }

    /// <summary>The same widening against an explicit capability predicate, for a consumer that is not a backend.</summary>
    /// <remarks>Offline tooling reads a checkpoint to re-quantize or inspect it with no device attached, and wants the
    /// same rule stated against whatever it can decode. Naming the consumer keeps the log line meaningful.</remarks>
    public static PreparedWeights PrepareFor(IDictionary<string, Tensor> weights,
        Func<Tensor, bool> supportsResidentQuant, string consumerName, DType wideDType = default)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(supportsResidentQuant);
        if (wideDType == default) wideDType = DType.F16;

        List<Tensor> created = new();
        List<string>? widenedKeys = null;
        Dictionary<string, int> countByDtype = new(StringComparer.Ordinal);
        try
        {
            foreach (string key in weights.Keys.ToList())
            {
                Tensor weight = weights[key];
                // A ComfyUI-format weight is packed too, but its dtype does not say so — int8_tensorwise arrives as
                // plain I8 with its scales on QuantInfo — so the dtype alone cannot answer whether the backend can
                // consume it, and asking only IsQuantized would leave those untouched on a backend with no int8 path.
                bool packed = weight.DType.IsQuantized || weight.QuantInfo is not null;
                if (!packed)
                    continue;
                // Only a GEMM reads a packed weight. A rank-4 convolution kernel, or anything else that is not a
                // matrix, reaches an op with no dequant path at all — so a quantized SD1.5 UNet would load happily
                // and then die in Conv2D. Rank decides this, not the backend, which is why it is checked first.
                bool matrix = weight.Shape.Rank == 2;
                if (matrix && supportsResidentQuant(weight))
                    continue;
                Tensor wide = Widen(weight, key, wideDType);
                // The adjunct is indexed by the rows and columns the widened copy keeps, and a GEMM on it must still add the LoRA.
                wide.LowRankAdjunct = weight.LowRankAdjunct;
                created.Add(wide);
                weights[key] = wide;
                (widenedKeys ??= new List<string>()).Add(key);
                string reason = weight.QuantInfo?.Format ?? weight.DType.Name;
                if (!matrix) reason += $" rank-{weight.Shape.Rank}";
                countByDtype.TryGetValue(reason, out int seen);
                countByDtype[reason] = seen + 1;
            }
        }
        catch
        {
            foreach (Tensor tensor in created) tensor.Dispose();
            throw;
        }

        if (widenedKeys is not null)
        {
            string breakdown = string.Join(", ", countByDtype.Select(entry => $"{entry.Value}×{entry.Key}"));
            Logs.Info($"Quant policy: no packed-weight path on {consumerName} for {breakdown}; "
                + $"widened {widenedKeys.Count} weights to {wideDType.Name} on the host.");
        }
        return new PreparedWeights(created);
    }

    /// <summary>Decodes one packed weight to <paramref name="wideDType"/>, by whichever scheme it was packed under.</summary>
    /// <remarks>Four schemes reach here and they share nothing: GGUF's block quants carry their scales inside the
    /// blocks, <c>int8_tensorwise</c> carries a per-row scale beside the weight and may have been Hadamard-rotated
    /// along the input dimension, and NVFP4 and MXFP8 carry padded swizzled block scales. Picking by
    /// <see cref="Tensor.QuantInfo"/> rather than by dtype is what keeps an I8 ComfyUI weight out of the GGUF
    /// dequantizer, which would report a missing codec for a format that has one.</remarks>
    private static Tensor Widen(Tensor weight, string key, DType wideDType)
    {
        // A weight borrowed from a mapped safetensors file (a shard set or SafeTensorsLoader) is read once into owned memory in large
        // sequential reads, so the decode below does not fault the mapping page by page.
        using Tensor? staged = ShardedSafeTensorSet.ReadOwnedCopy(weight);
        return Widen(staged ?? weight, weight.QuantInfo, weight.ForceF32Gemm, key, wideDType);
    }

    private static Tensor Widen(Tensor weight, QuantWeightInfo? quantInfo, bool forceF32Gemm, string key, DType wideDType)
    {
        if (quantInfo is not QuantWeightInfo info)
            return GgufDequantizer.Dequantize(weight, wideDType);
        if (weight.DType == DType.I8 && info.RowScale is not null)
        {
            // A reference-rounded weight (LongCat's INT8 release) widens as its reference layer runs: a float32-input layer (ForceF32Gemm) keeps the exact
            // float32 product, a BF16-input one the BF16 nearest-even product. The CUDA unpack computes the same two values.
            if (info.ReferenceRounding && forceF32Gemm)
                return Int8ConvRotCodec.DequantToF32Exact(weight, info.RowScale);
            using Tensor bf16 = Int8ConvRotCodec.DequantToBf16(weight, info.RowScale, info.ConvRotGroupSize, info.ReferenceRounding);
            return wideDType == DType.BF16 ? bf16.To(bf16.Device) : bf16.CastTo(wideDType);
        }
        if (weight.DType == DType.F4E2M1 && info is { BlockScale: not null, GlobalScale: not null })
        {
            using Tensor bf16 = Nvfp4ResidentCodec.DequantToBf16(weight, info.BlockScale, info.GlobalScale);
            return wideDType == DType.BF16 ? bf16.To(bf16.Device) : bf16.CastTo(wideDType);
        }
        if (weight.DType == DType.F8E4M3 && info.Format == "mxfp8" && info.BlockScale is not null)
        {
            using Tensor bf16 = Mxfp8ResidentCodec.DequantToBf16(weight, info.BlockScale);
            return wideDType == DType.BF16 ? bf16.To(bf16.Device) : bf16.CastTo(wideDType);
        }
        throw new UnsupportedModelException(
            $"'{key}' is {info.Format}, which this backend cannot consume packed and which has no host decoder here. "
            + "Use a BF16, fp8_scaled or GGUF build of this model, or run it on a backend with native support.",
            null, info.Format);
    }

    /// <summary>Owns the widened copies <see cref="PrepareForBackend"/> put into a weight dictionary.</summary>
    /// <remarks>The originals borrow the checkpoint's memory map and are freed with it; these do not, so something has
    /// to hold them. Keeping them in one handle means a recipe disposes a single object rather than tracking which of
    /// its weights happen to be owned.</remarks>
    public sealed class PreparedWeights(IReadOnlyList<Tensor> owned) : IDisposable
    {
        private int _disposed;

        /// <summary>How many weights were widened; zero when the backend could hold everything packed.</summary>
        public int WidenedCount => owned.Count;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return;
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }
}
