using System.Globalization;
using System.Text.RegularExpressions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>A checkpoint's weight bytes grouped by component and dtype, built once from its header so that sizing it for
/// any device afterwards is a handful of additions.</summary>
/// <remarks><para>Grouped by dtype because the resident size is a property of the device, not the file: a quantized
/// matrix the backend has a kernel for stays packed, one it has not is widened to F16 at load
/// (<c>QuantizedWeightPolicy</c>). Walking every descriptor per question would cost a millisecond per device per
/// request; the buckets make it constant.</para>
/// <para>Components are separated by the key prefixes all-in-one checkpoints use for their bundled VAE and text
/// encoders, so a single-file SD/SDXL checkpoint is not charged as one giant denoiser. Anything unprefixed is the
/// denoiser.</para></remarks>
internal sealed class CheckpointWeightInventory
{
    /// <summary>What a widened quantized weight becomes, matching <c>QuantizedWeightPolicy</c>'s default.</summary>
    private const int WidenedBytesPerElement = 2;

    /// <summary>ComfyUI's all-in-one prefix for the denoiser, checked first so nothing under it is misattributed.</summary>
    private const string DiffusionPrefix = "model.diffusion_model.";

    private static readonly string[] VaePrefixes = ["first_stage_model.", "vae."];

    private static readonly string[] TextEncoderPrefixes =
        ["cond_stage_model.", "conditioner.", "text_encoders.", "text_encoder.", "text_encoder_2.", "text_model."];

    /// <summary>A repeated transformer block: the group name and its index. Group + index, not index alone, because
    /// Flux-style models number their double and single blocks independently.</summary>
    private static readonly Regex BlockKey = new(
        @"(?:^|\.)(blocks|transformer_blocks|double_blocks|single_blocks|single_transformer_blocks|joint_blocks|layers)\.(\d+)\.",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>Token-embedding tables the text-encoder loaders copy to F32, by the key suffixes their checkpoints use.</summary>
    private static readonly string[] EmbeddingSuffixes =
        ["embed_tokens.weight", "shared.weight", "token_embedding.weight", "wte.weight", "word_embeddings.weight"];

    private readonly Dictionary<MemoryComponent, Dictionary<DType, DTypeBucket>> _buckets = [];

    /// <summary>Packed U8 <c>.weight</c> tensors and the <c>.weight_scale</c> names seen, to tell NVFP4 groups from plain U8.</summary>
    private readonly Dictionary<MemoryComponent, Dictionary<string, long>> _packedCandidates = [];

    private readonly HashSet<string> _blockScaleNames = new(StringComparer.Ordinal);

    private readonly Dictionary<MemoryComponent, long> _embeddingElements = [];

    /// <summary>Bytes of weights the load decodes into owned host memory at open (ComfyUI grouped INT8, at their decoded N·K),
    /// which are therefore not file pages.</summary>
    private readonly Dictionary<(MemoryComponent Component, DType DType), long> _decodedBytes = [];

    private CheckpointWeightInventory()
    {
    }

    /// <summary>Distinct denoiser blocks found by key pattern; zero when the model names its blocks some other way.</summary>
    public int DenoiserBlockCount { get; private set; }

    /// <summary>On-disk bytes of the denoiser's repeated blocks.</summary>
    public long DenoiserBlockBytes { get; private set; }

    /// <summary>On-disk bytes of the largest of those blocks; zero when none was recognised.</summary>
    public long DenoiserWidestBlockBytes { get; private set; }

    /// <summary>Whether any weight was attributed to <paramref name="component"/>.</summary>
    public bool Has(MemoryComponent component) => _buckets.ContainsKey(component);

    /// <summary>Builds an inventory from one file's descriptors.</summary>
    /// <param name="defaultComponent">The component unprefixed keys belong to: the denoiser for a checkpoint, or the
    /// component a side-model file is being read as.</param>
    public static CheckpointWeightInventory FromDescriptors(IEnumerable<SafeTensorDescriptor> descriptors,
        MemoryComponent defaultComponent = MemoryComponent.Denoiser) =>
        FromFiles([(descriptors, defaultComponent)]);

    /// <summary>Builds one inventory from several files of one model (shards, or a diffusers folder's components),
    /// each with the component its unprefixed keys belong to.</summary>
    public static CheckpointWeightInventory FromFiles(
        IEnumerable<(IEnumerable<SafeTensorDescriptor> Descriptors, MemoryComponent DefaultComponent)> files) =>
        FromFiles(files.Select(file => (file.Descriptors, file.DefaultComponent, (IReadOnlySet<string>?)null)));

    /// <summary><see cref="FromFiles(IEnumerable{ValueTuple{IEnumerable{SafeTensorDescriptor}, MemoryComponent}})"/>, with each
    /// file's weights the load decodes into owned memory at open (<c>GroupedInt8HeaderView</c>'s decoded weights, whose
    /// descriptors already carry their decoded size).</summary>
    public static CheckpointWeightInventory FromFiles(
        IEnumerable<(IEnumerable<SafeTensorDescriptor> Descriptors, MemoryComponent DefaultComponent, IReadOnlySet<string>? DecodedAtLoad)> files)
    {
        ArgumentNullException.ThrowIfNull(files);
        CheckpointWeightInventory inventory = new();
        Dictionary<(string Group, int Index), long> blocks = [];
        foreach ((IEnumerable<SafeTensorDescriptor> descriptors, MemoryComponent defaultComponent, IReadOnlySet<string>? decodedAtLoad) in files)
        {
            foreach (SafeTensorDescriptor descriptor in descriptors)
            {
                MemoryComponent component = Classify(descriptor.Name, defaultComponent);
                inventory.Add(component, descriptor);
                if (decodedAtLoad?.Contains(descriptor.Name) == true)
                {
                    (MemoryComponent, DType) key = (component, descriptor.DType);
                    inventory._decodedBytes[key] = inventory._decodedBytes.GetValueOrDefault(key) + descriptor.ByteLength;
                }
                if (component != MemoryComponent.Denoiser)
                {
                    continue;
                }
                Match block = BlockKey.Match(descriptor.Name);
                if (block.Success)
                {
                    (string, int) id = (block.Groups[1].Value, int.Parse(block.Groups[2].ValueSpan, CultureInfo.InvariantCulture));
                    blocks[id] = blocks.GetValueOrDefault(id) + descriptor.ByteLength;
                    inventory.DenoiserBlockBytes += descriptor.ByteLength;
                }
            }
        }
        inventory.DenoiserBlockCount = blocks.Count;
        inventory.DenoiserWidestBlockBytes = blocks.Count == 0 ? 0 : blocks.Values.Max();
        return inventory;
    }

    /// <summary>Bytes <paramref name="component"/> occupies on the checkpoint's own storage.</summary>
    public long StoredBytes(MemoryComponent component) =>
        _buckets.TryGetValue(component, out Dictionary<DType, DTypeBucket>? byDtype)
            ? byDtype.Values.Sum(bucket => bucket.StoredBytes)
            : 0;

    /// <summary>A full copy into a new tensor for each descriptor, even when the original dtype matches.</summary>
    internal long StagedBytes(MemoryComponent component, DType target)
    {
        if (!_buckets.TryGetValue(component, out Dictionary<DType, DTypeBucket>? byDtype)) return 0;
        return target.ComputeByteCount(byDtype.Values.Sum(static bucket => checked(bucket.MatrixElements + bucket.NonMatrixElements)));
    }

    /// <summary>Bytes <paramref name="component"/> occupies once loaded onto a device: quantized weights the device
    /// cannot hold packed — and every non-matrix quantized tensor, which no GEMM reads — are widened to F16.</summary>
    /// <param name="supportsResidentQuant">The target backend's <c>SupportsResidentQuant</c>; always-true sizes the
    /// weights as stored.</param>
    /// <param name="loadedAs">The dtype a stored float tensor is held in after load, when the recipe narrows on load; null
    /// sizes it as stored.</param>
    public long ResidentBytes(MemoryComponent component, Func<DType, bool> supportsResidentQuant, Func<DType, DType>? loadedAs = null)
    {
        ArgumentNullException.ThrowIfNull(supportsResidentQuant);
        if (!_buckets.TryGetValue(component, out Dictionary<DType, DTypeBucket>? byDtype))
        {
            return 0;
        }
        long total = 0;
        foreach ((DType dtype, DTypeBucket bucket) in byDtype)
        {
            if (!dtype.IsQuantized)
            {
                DType loaded = loadedAs?.Invoke(dtype) ?? dtype;
                total += loaded == dtype ? bucket.StoredBytes : loaded.ComputeByteCount(bucket.MatrixElements + bucket.NonMatrixElements);
                continue;
            }
            total += supportsResidentQuant(dtype)
                ? bucket.MatrixBytes + bucket.NonMatrixElements * WidenedBytesPerElement
                : (bucket.MatrixElements + bucket.NonMatrixElements) * WidenedBytesPerElement;
        }
        return total;
    }

    /// <summary>Bytes of NVFP4 groups (a U8 <c>.weight</c> with a <c>.weight_scale</c> companion) in <paramref name="component"/>, as stored.</summary>
    public long Nvfp4PackedBytes(MemoryComponent component) =>
        _packedCandidates.TryGetValue(component, out Dictionary<string, long>? packed)
            ? packed.Where(kv => _blockScaleNames.Contains(kv.Key + "_scale")).Sum(kv => kv.Value)
            : 0;

    /// <summary>The host memory <paramref name="component"/> takes once loaded: owned copies (process commit) and bytes left as views of
    /// the file (page cache).</summary>
    /// <param name="copiedAs">The dtype a stored float tensor is copied to at load; a tensor whose dtype it keeps stays mapped. Null copies nothing.</param>
    /// <param name="nvfp4As">The dtype NVFP4 groups are unpacked to (two values per stored byte); null keeps them packed and mapped.</param>
    /// <param name="embeddingToF32">Whether a non-F32 token-embedding table is copied to F32, as the text-encoder loaders do.</param>
    public (long Owned, long Mapped) HostBytes(MemoryComponent component, Func<DType, DType>? copiedAs, DType? nvfp4As, bool embeddingToF32)
    {
        if (!_buckets.TryGetValue(component, out Dictionary<DType, DTypeBucket>? byDtype))
        {
            return (0, 0);
        }
        long owned = 0, mapped = 0;
        foreach ((DType dtype, DTypeBucket bucket) in byDtype)
        {
            DType copied = dtype.IsQuantized ? dtype : copiedAs?.Invoke(dtype) ?? dtype;
            if (copied == dtype)
                mapped += bucket.StoredBytes;
            else
                owned += copied.ComputeByteCount(bucket.MatrixElements + bucket.NonMatrixElements);
        }
        if (nvfp4As is DType unpacked && Nvfp4PackedBytes(component) is > 0 and long packed)
        {
            mapped -= packed;
            owned += unpacked.ComputeByteCount(2 * packed);
        }
        if (embeddingToF32)
        {
            owned += 4 * _embeddingElements.GetValueOrDefault(component);
        }
        foreach (((MemoryComponent decodedComponent, DType dtype), long decoded) in _decodedBytes)
        {
            if (decodedComponent != component || (!dtype.IsQuantized && (copiedAs?.Invoke(dtype) ?? dtype) != dtype))
                continue;
            mapped -= decoded;
            owned += decoded;
        }
        return (owned, Math.Max(0, mapped));
    }

    /// <summary>Denoiser bytes that must stay resident while its blocks stream: the shared (non-block) weights plus
    /// <paramref name="windowBlocks"/> blocks at the widest block's size, scaled by the same stored-to-resident ratio as the whole
    /// denoiser. The widest block, not the average, because that is what the streaming window holds (<c>StreamingWindow.Bytes</c>): a
    /// Flux-style double block is about twice a single block. Never more than the full resident size, and equal to it when no repeated
    /// blocks were recognised.</summary>
    public long DenoiserStreamFloorBytes(Func<DType, bool> supportsResidentQuant, int windowBlocks, Func<DType, DType>? loadedAs = null)
    {
        long resident = ResidentBytes(MemoryComponent.Denoiser, supportsResidentQuant, loadedAs);
        long stored = StoredBytes(MemoryComponent.Denoiser);
        if (DenoiserBlockCount == 0 || stored == 0)
        {
            return resident;
        }
        long sharedStored = stored - DenoiserBlockBytes;
        long windowStored = DenoiserWidestBlockBytes * Math.Min(windowBlocks, DenoiserBlockCount);
        // Int128 keeps the scale exact: a double loses the low bits of a 20 GB byte count.
        return Math.Min(resident, (long)((Int128)(sharedStored + windowStored) * resident / stored));
    }

    private static MemoryComponent Classify(string key, MemoryComponent defaultComponent)
    {
        if (key.StartsWith(DiffusionPrefix, StringComparison.Ordinal))
        {
            return MemoryComponent.Denoiser;
        }
        foreach (string prefix in VaePrefixes)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal))
            {
                return MemoryComponent.Vae;
            }
        }
        foreach (string prefix in TextEncoderPrefixes)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal))
            {
                return MemoryComponent.TextEncoder;
            }
        }
        return defaultComponent;
    }

    private void Add(MemoryComponent component, SafeTensorDescriptor descriptor)
    {
        if (!_buckets.TryGetValue(component, out Dictionary<DType, DTypeBucket>? byDtype))
        {
            byDtype = [];
            _buckets[component] = byDtype;
        }
        if (!byDtype.TryGetValue(descriptor.DType, out DTypeBucket? bucket))
        {
            bucket = new DTypeBucket();
            byDtype[descriptor.DType] = bucket;
        }
        bucket.StoredBytes += descriptor.ByteLength;
        if (descriptor.DType == DType.U8 && descriptor.Name.EndsWith(".weight", StringComparison.Ordinal))
        {
            if (!_packedCandidates.TryGetValue(component, out Dictionary<string, long>? packed))
                _packedCandidates[component] = packed = new Dictionary<string, long>(StringComparer.Ordinal);
            packed[descriptor.Name] = descriptor.ByteLength;
        }
        else if (descriptor.Name.EndsWith(".weight_scale", StringComparison.Ordinal))
        {
            _blockScaleNames.Add(descriptor.Name);
        }
        if (descriptor.DType != DType.F32 && !descriptor.DType.IsQuantized
            && EmbeddingSuffixes.Any(suffix => descriptor.Name.EndsWith(suffix, StringComparison.Ordinal)))
        {
            _embeddingElements[component] = _embeddingElements.GetValueOrDefault(component) + descriptor.Shape.ElementCount;
        }
        if (descriptor.Shape.Rank == 2)
        {
            bucket.MatrixBytes += descriptor.ByteLength;
            bucket.MatrixElements += descriptor.Shape.ElementCount;
        }
        else
        {
            bucket.NonMatrixElements += descriptor.Shape.ElementCount;
        }
    }

    /// <summary>Running totals for one dtype within one component.</summary>
    private sealed class DTypeBucket
    {
        public long StoredBytes;
        public long MatrixBytes;
        public long MatrixElements;
        public long NonMatrixElements;
    }
}
