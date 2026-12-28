using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Hy4Flash;

/// <summary>Host weights for the streamed Hy4 text route. All sizes are bytes. The working set includes one sequence,
/// one decoder layer, one routed expert and one tile of the output head. Mapped tables are read by row.</summary>
public sealed record Hy4FlashStreamingProfile
{
    internal const int HeadRows = 4096;
    internal const int PrefillRows = 64;

    /// <summary>Stored bytes read from dense weights including the embedding table and output head.</summary>
    public required long DenseBytes { get; init; }

    /// <summary>Stored expert stacks and their scales.</summary>
    public required long ExpertBytes { get; init; }

    /// <summary>Stored size of the mapped Engram tables.</summary>
    public required long EngramBytes { get; init; }

    /// <summary>Resident global tensors and Engram projections plus the largest live decoder layer.</summary>
    public required long DenseWorkingBytes { get; init; }

    /// <summary>Owned global and Engram copies present before the first forward. Excludes mapped rows,
    /// quantization companions read only during conversion, and the layer built for each step.</summary>
    internal long RetainedBytes { get; init; }

    /// <summary>Only token embeddings and Engram tables stay mapped. The head and experts use positional reads.</summary>
    internal long MappedBytes { get; init; }

    /// <summary>Fused gate/up and down for one expert, widened to F32.</summary>
    public required long ExpertWorkingBytes { get; init; }

    /// <summary>Transient read, dequantization and matrix conversion buffers.</summary>
    public required long ConversionBytes { get; init; }

    /// <summary>KV, indexer and rotary storage per sequence.</summary>
    public required long SequenceBytes { get; init; }

    /// <summary>Estimate for a bounded prefill chunk and output projection.</summary>
    public required long ActivationBytes { get; init; }

    /// <summary>Estimated working set, excluding OS page cache and the engine's separate free-RAM reserve.</summary>
    public long WorkingSetBytes => checked(DenseWorkingBytes + ExpertWorkingBytes + ConversionBytes + SequenceBytes + ActivationBytes);

    /// <summary>Inspects only configuration and shard headers. A malformed checkpoint is refused before the first weight read.</summary>
    public static Hy4FlashStreamingProfile Inspect(string directory, int maxTokens)
    {
        using Hy4FlashCheckpoint source = Hy4FlashCheckpoint.Open(directory);
        return Inspect(source, maxTokens);
    }

    internal static Hy4FlashStreamingProfile Inspect(Hy4FlashCheckpoint source, int maxTokens)
    {
        List<Hy4FlashTensorInfo> inventory = [];
        foreach ((string key, TensorLocation entry) in source.Set.Inventory)
        {
            long[] shape = new long[entry.Shape.Rank];
            entry.Shape.CopyDimsTo(shape);
            inventory.Add(new Hy4FlashTensorInfo(key, entry.DType.Name, shape, entry.ByteLength));
        }
        return Measure(source.Config, inventory, maxTokens);
    }

    internal static Hy4FlashStreamingProfile Measure(Hy4FlashConfig config, IReadOnlyList<Hy4FlashTensorInfo> inventory, int maxTokens)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxTokens, 1);
        Hy4FlashWeightMap.Check(config, inventory).RequireComplete();
        IReadOnlyDictionary<Hy4FlashWeightClass, long> totals = Hy4FlashWeightMap.Summarize(inventory);
        long[] layerBytes = new long[config.NumHiddenLayers];
        long resident = 0, retained = 0, mapped = 0, biggestRead = 0;
        checked
        {
            foreach (Hy4FlashTensorInfo item in inventory)
            {
                string name = item.Name;
                Hy4FlashWeightClass kind = Hy4FlashWeightMap.Classify(name);
                if (kind is Hy4FlashWeightClass.Vision or Hy4FlashWeightClass.Drafter) continue;
                bool packed = config.IsMixedInt4 && kind == Hy4FlashWeightClass.RoutedExperts
                    && name.EndsWith(Hy4FlashWeightMap.PackedSuffix, StringComparison.Ordinal);
                bool lookup = name.EndsWith(".engram_layer.lookup_table", StringComparison.Ordinal);
                bool table = name == "model.embed_tokens.weight" || name == "lm_head.weight" || kind == Hy4FlashWeightClass.EngramTable;
                bool valid = packed || lookup ? item.DType == "I32"
                    : item.DType is "F32" or "BF16" || (!table && item.DType == "F8_E4M3" && !Hy4FlashWeightMap.IsCompanion(config, name));
                if (!valid) throw new InvalidDataException($"Hy4 Flash cannot stream '{name}' as {item.DType}.");
                if (table && name != "lm_head.weight") mapped += item.Bytes;
                if (kind == Hy4FlashWeightClass.RoutedExperts || table) continue;
                long size = new TensorShape(item.Shape).ElementCount * sizeof(float);
                biggestRead = Math.Max(size, biggestRead);
                if (name.StartsWith("model.layers.", StringComparison.Ordinal) && !name.Contains(".engram_layer.", StringComparison.Ordinal))
                {
                    ReadOnlySpan<char> suffix = name.AsSpan("model.layers.".Length);
                    int index = int.Parse(suffix[..suffix.IndexOf('.')], System.Globalization.CultureInfo.InvariantCulture);
                    layerBytes[index] += size;
                    // DSA keeps the absorbed key and expanded value projections alongside kv_b_proj.
                    if (name.EndsWith(".kv_b_proj.weight", StringComparison.Ordinal)) layerBytes[index] += size;
                }
                else
                {
                    resident += size;
                    if (!Hy4FlashWeightMap.IsCompanion(config, name)) retained += size;
                }
            }
            long h = config.HiddenSize, rows = Math.Min(PrefillRows, maxTokens);
            long headTile = Math.Min(HeadRows, config.VocabSize) * h * sizeof(float);
            long expert = 3L * config.MoeIntermediateSize * config.MoeHiddenSize * sizeof(float);
            long cache = (long)maxTokens * sizeof(float) * (4L * config.QkRopeHeadDim
                + (long)config.NumHiddenLayers * (config.KvLoraRank + config.QkRopeHeadDim + Math.Max(config.IndexHeadDim, 1)));
            long width = Math.Max(h * config.HcMult, (long)Math.Max(config.NumAttentionHeads, config.SlidingAttentionHeads)
                * Math.Max(config.VHeadDim, config.QkHeadDim));
            return new Hy4FlashStreamingProfile
            {
                DenseBytes = totals.GetValueOrDefault(Hy4FlashWeightClass.PerToken),
                ExpertBytes = totals.GetValueOrDefault(Hy4FlashWeightClass.RoutedExperts),
                EngramBytes = totals.GetValueOrDefault(Hy4FlashWeightClass.EngramTable),
                DenseWorkingBytes = resident + layerBytes.Max(),
                RetainedBytes = retained,
                MappedBytes = mapped,
                ExpertWorkingBytes = expert,
                ConversionBytes = 2 * Math.Max(headTile, Math.Max(biggestRead, expert)),
                SequenceBytes = cache,
                ActivationBytes = sizeof(float) * (rows * (32 * width + 2L * config.VocabSize) + maxTokens * h * 2),
            };
        }
    }
}
