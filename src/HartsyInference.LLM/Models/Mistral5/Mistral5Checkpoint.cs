using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer.Quant;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Owns the local checkpoint mappings and returns borrowed views of the published MXFP4 experts.</summary>
public sealed class Mistral5Checkpoint : IDisposable
{
    private const string IndexFile = "consolidated.safetensors.index.json";
    internal const int ProjectionWindowRows = 256;
    private readonly ShardedSafeTensorSet _weights;
    private readonly JsonElement _vision;
    private readonly string _paramsPath;

    private Mistral5Checkpoint(Mistral5Config config, ShardedSafeTensorSet weights, JsonElement vision, string paramsPath)
    {
        Config = config;
        _weights = weights;
        _vision = vision;
        _paramsPath = paramsPath;
    }

    /// <summary>The architecture read from the params file beside the weights.</summary>
    public Mistral5Config Config { get; }

    /// <summary>Resolves the token embedding key, preferring the primary key when present.</summary>
    internal string EmbeddingKey => Contains("tok_embeddings.weight")
        ? "tok_embeddings.weight"
        : "mm_embeddings.tok_embeddings.weight";

    /// <summary>Keep eligible dense weights mapped instead of keeping widened copies resident.</summary>
    internal bool MapDenseProjections { get; set; }

    internal bool UseExpertWindow => MapDenseProjections && Config.Blocks.Any(static block => block.UsesExperts);

    internal static bool Recognizes(string path)
    {
        bool directory = Directory.Exists(path);
        if (!directory && (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || !File.Exists(path)))
            return false;
        string root = directory ? path : Path.GetDirectoryName(Path.GetFullPath(path))!;
        if (!File.Exists(Path.Combine(root, "params.json")) || !File.Exists(Path.Combine(root, "tekken.json"))
            || (directory && !File.Exists(Path.Combine(root, IndexFile))))
        {
            return false;
        }

        try
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "params.json")));
            JsonElement config = document.RootElement;
            return config.ValueKind == JsonValueKind.Object && config.TryGetProperty("hybrid_layer_pattern", out _)
                && config.TryGetProperty("gdp", out _) && config.TryGetProperty("dsa", out _);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
        {
            return false;
        }
    }

    /// <summary>Opens an original indexed checkpoint directory or an explicit consolidated safetensors file.</summary>
    public static Mistral5Checkpoint Open(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string fullPath = Path.GetFullPath(path);
        bool directory = Directory.Exists(fullPath);
        string root = directory ? fullPath : Path.GetDirectoryName(fullPath)!;
        string paramsPath = Path.Combine(root, "params.json");
        string parameters = File.ReadAllText(paramsPath);
        Mistral5Config config = Mistral5Config.Parse(parameters);
        using JsonDocument document = JsonDocument.Parse(parameters);
        JsonElement vision = document.RootElement.TryGetProperty("vision_encoder", out JsonElement media) ? media.Clone() : default;
        ShardedSafeTensorSet weights = directory
            ? ShardedSafeTensorSet.OpenIndex(root, options: null, indexFileName: IndexFile)
            : ShardedSafeTensorSet.OpenFiles([fullPath]);
        return new(config, weights, vision, paramsPath);
    }

    internal Mistral5VisionTower VisionTower() => FindVisionTower()
        ?? throw new NotSupportedException("This Mistral 5 checkpoint lacks a complete vision encoder and adapter.");

    internal bool HasVisionWeights() => FindVisionTower() is not null;

    /// <summary>Checks the complete vision inventory without mapping any shard or reading tensor data.</summary>
    private Mistral5VisionTower? FindVisionTower()
    {
        if (_vision.ValueKind != JsonValueKind.Object) return null;
        TensorShape vocabulary = new(Config.VocabularySize, Config.HiddenSize);
        if (!Has(EmbeddingKey, vocabulary) || !Has("output.weight", vocabulary)) return null;
        Mistral5VisionTower tower = new(_vision, Config.HiddenSize, GetTensor);
        return tower.HasWeights(Has) ? tower : null;

        bool Has(string name, TensorShape shape) => _weights.Inventory.TryGetValue(name, out TensorLocation? entry)
            && entry.Shape == shape && (entry.DType == DType.BF16 || entry.DType == DType.F32);
    }

    internal long EstimateVisionBytes(int width, int height) => checked(VisionTower().WorkspaceBytes(width, height)
        + _weights.Inventory.Where(static pair => pair.Key.StartsWith("vision_encoder.", StringComparison.Ordinal)
            || pair.Key.StartsWith("vision_language_adapter.", StringComparison.Ordinal)
            || pair.Key.StartsWith("pre_mm_projector_norm.", StringComparison.Ordinal)
            || pair.Key.StartsWith("patch_merger.", StringComparison.Ordinal)).Sum(static pair => pair.Value.ByteLength));

    /// <summary>Reads draft settings only for callers constructing a native MTP component.</summary>
    internal Mistral5Config ReadDraftConfig() => Mistral5Config.ParseDraft(File.ReadAllText(_paramsPath), Config);

    internal (long Dense, long Experts) EstimateMappedBytes()
    {
        long dense = 0, experts = 0;
        foreach ((string name, TensorLocation location) in _weights.Inventory)
        {
            if (name.StartsWith("layers.", StringComparison.Ordinal) && name.Contains(".experts.", StringComparison.Ordinal))
                experts = checked(experts + location.ByteLength);
            else
                dense = checked(dense + location.ByteLength);
        }
        return (dense, experts);
    }

    /// <summary>Estimates memory for widened non-expert weights, mapped vocabulary matrices, caches and peak decoder scratch.</summary>
    public long EstimateHostBytes(int capacity, int maxChunk)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(capacity, Config.ContextLength);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxChunk);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxChunk, capacity);
        checked
        {
            long weights = 0;
            foreach ((string name, TensorLocation location) in _weights.Inventory)
            {
                if (name.StartsWith("layers.", StringComparison.Ordinal) && !name.Contains(".experts.", StringComparison.Ordinal)
                    && !MapsProjection(name, location.Shape, location.DType))
                    weights += location.Shape.ElementCount * sizeof(float);
                else if (name is "tok_embeddings.weight" or "mm_embeddings.tok_embeddings.weight" or "output.weight")
                    weights += location.ByteLength;
            }

            if (UseExpertWindow)
                weights += Mistral5ExpertWindow.RequiredBytes(Config);
            return weights + EstimateSequenceBytes(capacity) + EstimateScratchBytes(capacity, maxChunk);
        }
    }

    internal long EstimateScratchBytes(int capacity, int maxChunk) => checked(
        ((long)Config.HiddenSize * Math.Max(Config.DenseIntermediateSize, 4096)
            + (long)maxChunk * (2L * Config.VocabularySize + Config.DenseIntermediateSize + 12L * Config.HiddenSize)
            + capacity * (2L * Config.KvHeads * Config.AttentionHeadSize + Config.IndexHeadSize + 1)) * sizeof(float)
        + EstimateProjectionWindowBytes(maxChunk));

    /// <summary>Checks if an unquantized projection can remain mapped in the selected loading mode.</summary>
    internal bool MapsProjection(string name, TensorShape shape, DType dtype)
    {
        if (!MapDenseProjections || shape.Rank != 2 || (dtype != DType.BF16 && dtype != DType.F32)
            || !name.StartsWith("layers.", StringComparison.Ordinal))
        {
            return false;
        }

        int suffix = name.IndexOf('.', "layers.".Length);
        if (suffix < 0)
            return false;
        bool eligible = name.AsSpan(suffix) is ".attention.wq.weight" or ".attention.wk.weight"
            or ".attention.wv.weight" or ".attention.wo.weight" or ".attention.wo_gate.weight"
            or ".attention.w_decay.weight" or ".attention.w_beta.weight"
            or ".shared_experts.w1.weight" or ".shared_experts.w2.weight";
        return eligible && !_weights.Inventory.ContainsKey(name[..^".weight".Length] + ".qscale_weight");
    }

    private long EstimateProjectionWindowBytes(int maxChunk)
    {
        if (!MapDenseProjections)
            return 0;
        long peak = 0;
        foreach ((string name, TensorLocation location) in _weights.Inventory)
        {
            if (location.DType == DType.BF16 && MapsProjection(name, location.Shape, location.DType))
            {
                long rows = Math.Min(ProjectionWindowRows, location.Shape[0]);
                peak = Math.Max(peak, checked(rows * (location.Shape[1] + maxChunk) * sizeof(float)));
            }
        }
        return peak;
    }

    /// <summary>Estimates recurrent and sparse attention state bytes for one sequence.</summary>
    internal long EstimateSequenceBytes(int capacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(capacity, Config.ContextLength);
        checked
        {
            long cache = 0;
            foreach (Mistral5Block block in Config.Blocks)
            {
                if (block.UsesDeltaProduct)
                {
                    long recurrence = (long)Config.DeltaValueHeads * Config.DeltaValueHeadSize * Config.DeltaQueryHeadSize;
                    long history = (Config.DeltaConvolutionSize - 1L)
                        * ((long)Config.DeltaQueryHeads * Config.DeltaQueryHeadSize * (1 + Config.DeltaUpdates)
                            + (long)Config.DeltaValueHeads * Config.DeltaValueHeadSize * Config.DeltaUpdates);
                    cache += (recurrence + history) * sizeof(float);
                }
                else
                {
                    long kvRowBytes = Config.KeyValueUsesFp8 ? Mistral5Fp8KvCache.RowBytes : 2L * Config.KvHeads * Config.AttentionHeadSize * sizeof(float);
                    cache += capacity * (kvRowBytes + (long)Config.IndexHeadSize * sizeof(float));
                }
            }

            return cache;
        }
    }

    /// <summary>Checks the local inventory without reading tensor data.</summary>
    internal bool Contains(string name) => _weights.Inventory.ContainsKey(name);

    /// <summary>Returns a borrowed local weight. The caller must keep this checkpoint alive.</summary>
    public Tensor GetTensor(string name) => _weights.GetTensor(name);

    /// <summary>Maps the two ungated projections of a selected expert without widening them or touching unselected experts.</summary>
    public PackedMxfp4Expert GetExpert(int blockIndex, int expertIndex)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(blockIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockIndex, Config.Blocks.Count);
        ArgumentOutOfRangeException.ThrowIfNegative(expertIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(expertIndex, Config.Experts);
        Mistral5Block block = Config.Blocks[blockIndex];
        if (!block.UsesExperts)
            throw new ArgumentException("The selected Mistral 5 block has no routed experts.", nameof(blockIndex));

        string prefix = string.Create(CultureInfo.InvariantCulture, $"layers.{block.MixerSlot}.");
        return GetExpert(prefix, Config, expertIndex);
    }

    /// <summary>Maps one packed expert under the target or draft layer namespace.</summary>
    internal PackedMxfp4Expert GetExpert(string layerPrefix, Mistral5Config config, int expertIndex)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(expertIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(expertIndex, config.Experts);
        string prefix = string.Create(CultureInfo.InvariantCulture, $"{layerPrefix}experts.{expertIndex}.");
        PackedMxfp4Projection up = Projection(prefix + "w1", config.ExpertIntermediateSize, config.ExpertLatentSize);
        try
        {
            PackedMxfp4Projection down = Projection(prefix + "w2", config.ExpertLatentSize, config.ExpertIntermediateSize);
            return new(null, up, down);
        }
        catch
        {
            up.Packed.Dispose();
            up.Recipe.Scale!.Dispose();
            throw;
        }
    }

    /// <summary>Packs a selected Nano BF16 projection from its native F32 scale companion into caller-owned tensors.</summary>
    public void PackFp8Projection(string prefix, Tensor packed, Tensor exponents)
    {
        if (!Config.UsesFp8Projections)
            throw new NotSupportedException("This Mistral 5 checkpoint has no MXFP8 projection weights.");
        using Tensor weight = GetTensor(prefix + ".weight");
        using Tensor scales = GetTensor(prefix + ".qscale_weight");
        Fp8BlockE8M0Codec.QuantizeBf16Rows(packed, exponents, weight, scales);
    }

    private PackedMxfp4Projection Projection(string key, int rows, int columns)
    {
        Tensor packed = GetTensor(key + ".weight");
        Tensor? scale = null;
        try
        {
            scale = GetTensor(key + ".weight_scale");
            return PackedMxfp4Projection.Create(packed, scale, rows, columns, key);
        }
        catch
        {
            scale?.Dispose();
            packed.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public void Dispose() => _weights.Dispose();
}
