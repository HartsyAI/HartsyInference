using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Placement;

/// <summary>One tensor as the checkpoint header describes it.</summary>
/// <param name="Name">GGUF tensor name (<c>blk.3.ffn_gate_exps.weight</c>).</param>
/// <param name="DType">Stored type.</param>
/// <param name="Elements">Element count.</param>
/// <param name="Width">The first dimension of the tensor as the header lists it (the row width of the per-layer PLE table, 128 for the 35B-A3B); 0 when not known.</param>
public readonly record struct TextTensorInfo(string Name, DType DType, long Elements, long Width = 0);

/// <summary>Reads a <see cref="TextPlacementDemand"/> from a GGUF header, following what the CUDA load path keeps on the device.</summary>
/// <remarks>
/// The rules mirror <c>GgufLanguageModel.PrepareWeights</c> and <c>GenericTransformer.EnumerateWeights</c>: a quantized tensor the
/// device cannot read is widened to F32; a separate output head leaves the token embedding on the host; the routed experts
/// (<c>*_exps</c>) are counted apart from the dense weights; and when the load keeps its fused projection copies (q|k|v and the dense
/// FFN's gate|up) beside the originals, those tensors are counted twice. It is an estimate for a planning decision, so it rounds
/// toward needing more. Known overestimates: the KV cache is sized for full attention on every layer (qwen4exp counts only its
/// full-attention layers), so a sliding-window or other hybrid model needs less than it reads; and a per-layer array of KV head counts
/// falls back to the query head count. Either can refuse a forced <c>gpu</c> placement that would have fit.
/// </remarks>
public static class TextPlacementDemandReader
{
    /// <summary>The key <see cref="FromHeader"/> asks for the qwen4exp indexer group size, which the GGUF stores per layer: not a GGUF key,
    /// only the signal <see cref="FromGguf"/>'s lookup answers from <see cref="Qwen4Config.GgufIndexerCompressRatio"/>.</summary>
    internal const string Qwen4CompressRatioKey = "attention.indexer.compress_ratio";

    /// <summary>Reads the header of the GGUF at <paramref name="path"/>.</summary>
    /// <param name="path">The checkpoint.</param>
    /// <param name="contextTokens">Tokens the KV cache is sized for.</param>
    /// <param name="includeRedundantSplits">Whether the load keeps the split originals beside the fused copies.</param>
    /// <param name="kvF16">Whether the KV cache is stored in F16 rather than F32.</param>
    public static TextPlacementDemand FromGguf(string path, int contextTokens, bool includeRedundantSplits, bool kvF16)
    {
        using GgufLoader probe = new();
        probe.Load(path, reuseHeaders: true);
        return FromProbe(probe, contextTokens, includeRedundantSplits, kvF16);
    }

    /// <summary>Uses the same parsed shard set for host, device and layer accounting.</summary>
    internal static TextPlacementDemand FromProbe(GgufLoader probe, int contextTokens, bool includeRedundantSplits, bool kvF16)
    {
        GgufMetadata meta = probe.Metadata;
        string arch = meta.GetString("general.architecture") ?? "";
        bool qwen4 = arch == SsmLanguageModel.Qwen4GgufArchitecture;
        // The loader has merged every shard. Each trunk layer needs at least one tensor, so
        // bound the single and split planners' per-layer arrays before trusting block_count.
        if (qwen4 && Qwen4MtpLayout.TrunkLayers(meta) > probe.Descriptors.Count)
            throw new InvalidDataException("The qwen4exp GGUF declares more trunk layers than tensors across all shards. Check block_count and the shard set.");
        TextTensorInfo[] tensors = [.. probe.Descriptors.Values.Select(static d => new TextTensorInfo(d.Name, d.DType, d.Shape.ElementCount, d.Shape.Rank > 0 ? d.Shape[0] : 0))];
        TextPlacementDemand demand = ReadHeader(tensors,
            key => qwen4 && key == Qwen4CompressRatioKey ? Qwen4Config.GgufIndexerCompressRatio(meta) : ReadInteger(meta, $"{arch}.{key}"),
            contextTokens, includeRedundantSplits, kvF16, arch, out Dictionary<int, long> requiredCopies);
        bool generic = !SsmLanguageModel.IsSsmArchitecture(arch);
        if (generic && demand.LayerCount is > 0 and <= 65536)
        {
            long[] layers = new long[demand.LayerCount];
            long firstStage = 0, head = 0;
            bool validBlocks = true;
            bool separateHead = probe.Descriptors.ContainsKey("output.weight");
            foreach (TextTensorInfo tensor in tensors)
            {
                string name = tensor.Name;
                // GenericTransformer adds absolute position rows on the host before entering the first stage.
                if (name is "per_layer_token_embd.weight" or "position_embd.weight" || (separateHead && name == "token_embd.weight")) continue;
                long bytes = TransformerBytes(tensor, TransformerType(tensor));
                if (name is "token_embd_norm.weight" or "token_embd_norm.bias")
                    firstStage = checked(firstStage + bytes);
                else if (name.StartsWith("blk.", StringComparison.Ordinal))
                {
                    if (!WeightCastProfile.TryLayer(name, out int index, out _) || index >= layers.Length)
                    {
                        validBlocks = false;
                        break;
                    }
                    layers[index] = checked(layers[index] + bytes);
                }
                else head = checked(head + bytes);
            }
            // The embedding norm belongs to stage zero, but it cannot stand in for a missing block zero.
            if (validBlocks && layers.All(static bytes => bytes > 0))
            {
                foreach ((int layer, long copies) in requiredCopies)
                    layers[layer] = checked(layers[layer] + copies);
                layers[0] = checked(layers[0] + firstStage);
                demand = demand with { LayerBytes = layers, HeadBytes = head };
            }
        }
        if (generic && demand.LayerBytes is null) demand = demand with { MissingLayerMap = true };
        ActivationKind activation = GgufConfigFactory.MoeExpertActivation(arch);
        if (demand.ExpertBytes == 0 || !demand.ExpertsHostRunnable || MoeFeedForward.HostRunsExpertActivation(activation)) return demand;
        return demand with
        {
            ExpertsHostRunnable = false,
            ExpertsHostReason = $"the CPU expert kernels do not run its {activation} expert activation (SiLU or GELU-tanh only).",
        };
    }

    /// <summary>The same reading over parsed header facts; <paramref name="archValue"/> looks up an architecture key such as
    /// <c>block_count</c>. <paramref name="architecture"/> is the checkpoint's architecture name when the caller knows it; without it
    /// qwen4exp is recognized by its <c>hyper_connection.count</c> metadata key.</summary>
    public static TextPlacementDemand FromHeader(IReadOnlyCollection<TextTensorInfo> tensors, Func<string, long?> archValue,
        int contextTokens, bool includeRedundantSplits, bool kvF16, string? architecture = null) =>
        ReadHeader(tensors, archValue, contextTokens, includeRedundantSplits, kvF16, architecture, out _);

    private static TextPlacementDemand ReadHeader(IReadOnlyCollection<TextTensorInfo> tensors, Func<string, long?> archValue,
        int contextTokens, bool includeRedundantSplits, bool kvF16, string? architecture, out Dictionary<int, long> requiredCopies)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        ArgumentNullException.ThrowIfNull(archValue);
        bool separateHead = tensors.Any(static t => t.Name == "output.weight");
        // A qwen4exp file's draft (MTP) blocks are not run, uploaded or planned: llama.cpp's trunk is block_count - nextn_predict_layers.
        bool qwen4 = string.Equals(architecture, SsmLanguageModel.Qwen4GgufArchitecture, StringComparison.Ordinal)
            || archValue("hyper_connection.count") is not null;
        Qwen4TensorLayout qwen4Layout = qwen4 ? Qwen4TensorLayout.FromHeader(archValue) : default;
        bool generic = architecture is not null && !qwen4 && !SsmLanguageModel.IsSsmArchitecture(architecture);
        int draft = qwen4 ? (int)Math.Max(0, archValue("nextn_predict_layers") ?? 0) : 0;
        int trunkLayers = (int)(archValue("block_count") ?? 0) - draft;
        long expertCount = generic ? archValue("expert_count") ?? 0 : 0;
        WeightCastProfile.Builder? casts = generic && trunkLayers is > 0 and <= 65536
            ? new(trunkLayers, fuse: true, grouped: (archValue("expert_group_count") ?? 0) == 0
                && MoeFeedForward.HostRunsExpertActivation(GgufConfigFactory.MoeExpertActivation(architecture!))) : null;
        requiredCopies = [];
        Dictionary<string, TextTensorInfo> projections = new(StringComparer.Ordinal);
        long dense = 0, experts = 0;
        Dictionary<string, long>? expertLayers = null;
        long largestStack = 0;
        int attentionLayers = 0;
        foreach (TextTensorInfo t in tensors)
        {
            if (draft > 0 && Qwen4MtpLayout.IsDraftTensor(t.Name, trunkLayers)) continue;
            if (IsQwen4AttentionKey(t.Name)) attentionLayers++;
            // A separate head leaves the token embedding on the host. qwen4exp moves it to the first stage only from what that stage has
            // left after its planned weights (Qwen4Model.PlaceResidentStages), so it is not charged here: charging it shrank the expert cache.
            if (t.Name is "per_layer_token_embd.weight" || (separateHead && t.Name == "token_embd.weight")
                || (generic && t.Name == "position_embd.weight")) continue;
            DType type = generic ? TransformerType(t) : qwen4 ? t.DType : DeviceType(t);
            long bytes = qwen4 ? qwen4Layout.Measure(t).Device : TransformerBytes(t, type);
            bool expert = t.Name.Contains("_exps.", StringComparison.Ordinal);
            casts?.Add(t.Name, type, t.Elements, expert ? expertCount : 0);
            if (expert)
            {
                experts = checked(experts + bytes);
                if (generic)
                {
                    if (t.DType.IsQuantized && t.DType != DType.NVFP4) largestStack = Math.Max(largestStack, t.Elements);
                    expertLayers ??= new(StringComparer.Ordinal);
                    int end = t.Name.StartsWith("blk.", StringComparison.Ordinal) ? t.Name.IndexOf('.', 4) : -1;
                    string layer = end < 0 ? string.Empty : t.Name[..end];
                    expertLayers[layer] = checked(expertLayers.GetValueOrDefault(layer) + bytes);
                }
                continue;
            }
            dense = checked(dense + bytes);
            if (generic)
            {
                if (IsFusedSource(t.Name) || t.Name.Contains(".attn_qkv.", StringComparison.Ordinal)
                    || t.Name.EndsWith(".bias", StringComparison.Ordinal)) projections[t.Name] = t;
            }
            else if (!qwen4 && includeRedundantSplits && IsFusedSource(t.Name)) dense = checked(dense + bytes);
        }
        foreach (TextTensorInfo projection in projections.Values)
        {
            if (!WeightCastProfile.TryLayer(projection.Name, out int layer, out int dot)) continue;
            (long required, long optional) = ProjectionCopies(projections, projection, layer, projection.Name[(dot + 1)..], architecture!);
            if (required > 0) requiredCopies[layer] = checked(requiredCopies.GetValueOrDefault(layer) + required);
            dense = checked(dense + required + (includeRedundantSplits ? optional : 0));
        }

        string? hostReason = ExpertsHostReason(tensors, archValue);
        int layers = trunkLayers;
        long heads = archValue("attention.head_count") ?? 1;
        long kvHeads = archValue("attention.head_count_kv") ?? heads;
        long hidden = archValue("embedding_length") ?? 0;
        long keyLength = archValue("attention.key_length") ?? 0;
        if (keyLength == 0 && heads > 0) keyLength = hidden / heads;
        long valueLength = archValue("attention.value_length") ?? keyLength;
        long hcCount = archValue("hyper_connection.count") ?? 1;
        // A looped stack (nanbeige) keeps one K/V slot per layer per loop.
        long loops = architecture is not null && GgufConfigFactory.RunsLayersInLoops(architecture) ? Math.Max(1, archValue("num_loops") ?? 1) : 1;
        long kvPerToken = layers * loops * kvHeads * (keyLength + valueLength) * (kvF16 ? 2 : 4);
        long kvFixed = 0;
        if (qwen4)
        {
            int ratio = (int)(archValue(Qwen4CompressRatioKey) ?? Qwen4Config.DefaultIndexerCompressRatio);
            int indexerDim = (int)(archValue("attention.indexer.key_length") ?? 0);
            long? budget = archValue("attention.indexer.top_k");
            kvPerToken = attentionLayers * (Qwen4Config.AttentionCacheBytesPerToken(kvHeads, keyLength)
                + Qwen4Config.IndexerReserveBytes(1024, indexerDim, ratio) / 1024);
            // A later capped request can reuse an initially uncapped placement. Both must price the physical cache.
            long attention = Qwen4Config.AttentionLayerReserveBytes(contextTokens, (int)kvHeads, (int)keyLength,
                budget.HasValue ? (int)hidden : 0, (int)(budget ?? 0), ratio, indexerDim);
            int recurrent = Math.Max(0, layers - attentionLayers);
            long marks = recurrent > 0 ? Qwen4StateMarkBytes(archValue) : 0;
            kvFixed = checked(attentionLayers * attention + recurrent * marks - kvPerToken * contextTokens);
        }
        long prefillPerToken = PrefillBytesPerToken(tensors, archValue, hidden, layers, heads, kvHeads, keyLength, valueLength, hcCount,
            hostPle: qwen4);
        return new TextPlacementDemand(dense, experts, layers, kvPerToken, contextTokens, prefillPerToken)
        {
            WeightCasts = casts?.Build(),
            ExpertWindow = expertLayers is null ? default : new RoutedExpertWindow(experts,
                expertLayers.ContainsKey(string.Empty) ? experts : expertLayers.Values.Max(),
                expertCount, archValue("expert_used_count") ?? 2)
                { LargestStackElements = largestStack, Hidden = hidden },
            ExpertsHostRunnable = hostReason is null,
            ExpertsHostReason = hostReason,
            SplitExpertOffload = qwen4 && experts > 0,
            KvFixedBytes = kvFixed,
            PrefillBytesBound = qwen4 ? Qwen4PrefillBound(heads, prefillPerToken) : long.MaxValue,
        };
    }

    /// <summary>The most device bytes a qwen4exp prefill holds. The trunk runs a long prompt in passes
    /// (<c>Qwen4Model.PassRows</c>): a pass's attention scores are at most <see cref="Qwen4Model.PassMaskElements"/> per head, and
    /// a pass is at most the square root of that many rows, each holding <paramref name="perRowBytes"/> of activations.</summary>
    private static long Qwen4PrefillBound(long heads, long perRowBytes)
    {
        long maxPassRows = (long)Math.Sqrt(Qwen4Model.PassMaskElements);
        return heads * Qwen4Model.PassMaskElements * sizeof(float) + maxPassRows * perRowBytes;
    }

    /// <summary>F32 activation bytes one prompt token holds during prefill, which runs the whole prompt in one pass
    /// (<c>GenerationCapabilities.MaxPrefillChunk</c> defaults to unbounded). Four hidden-wide buffers (residual, normed input,
    /// attention and FFN inputs), the attention intermediates (Q, K, V and the attention output, at the widths the MLA path uses
    /// for <c>deepseek2</c>), and the FFN intermediates at the widest layer: a dense FFN's gate, up, activation and down, or a
    /// MoE token's experts. The widest FFN comes from the tensor headers, since a model may vary it by layer (Gemma-4). Gemma-4's
    /// per-layer embeddings are built for the whole prompt before the first layer and held across the layers: the direct gather,
    /// the projection and the per-layer results, each a token by per-layer-width by layer count, so three of them at the peak.</summary>
    /// <param name="hostPle">The per-layer embedding is computed on the host and never reaches the device (qwen4exp), so it adds nothing here.</param>
    private static long PrefillBytesPerToken(IReadOnlyCollection<TextTensorInfo> tensors, Func<string, long?> archValue,
        long hidden, long layers, long heads, long kvHeads, long keyLength, long valueLength, long residualGroups = 1, bool hostPle = false)
    {
        bool mla = archValue("attention.key_length_mla") is not null;
        long keyWidth = archValue("attention.key_length_mla") ?? keyLength;
        long valueWidth = archValue("attention.value_length_mla") ?? valueLength;
        long attnKvHeads = mla ? heads : kvHeads;
        long attnWidth = heads * keyWidth + attnKvHeads * keyWidth + attnKvHeads * valueWidth + heads * valueWidth;

        long ffnWidth = Math.Max(archValue("feed_forward_length") ?? 0,
            (archValue("expert_feed_forward_length") ?? 0) * Math.Max(1, archValue("expert_used_count") ?? 1));
        if (hidden > 0)
        {
            foreach (TextTensorInfo t in tensors)
            {
                if (t.Name.Contains("_exps.", StringComparison.Ordinal)) continue;
                // The shared expert (ffn_*_shexp) runs beside the routed experts in the same layer, so its width counts too.
                if (t.Name.EndsWith(".ffn_up.weight", StringComparison.Ordinal) || t.Name.EndsWith(".ffn_gate.weight", StringComparison.Ordinal)
                    || t.Name.EndsWith(".ffn_up_shexp.weight", StringComparison.Ordinal) || t.Name.EndsWith(".ffn_gate_shexp.weight", StringComparison.Ordinal))
                    ffnWidth = Math.Max(ffnWidth, t.Elements / hidden);
            }
        }
        long pleWidth = hostPle ? 0 : PleEmbedDim(tensors, archValue);
        // The residual stream is one hidden-wide buffer per hyper-connection group (qwen4exp); other models keep one.
        return PrefillBufferBytes(hidden, attnWidth, ffnWidth, residualGroups, checked(pleWidth * layers));
    }

    /// <summary>F32 scratch bound shared by device forecasts and the CPU loader's validated projection widths.</summary>
    internal static long PrefillBufferBytes(long hidden, long attention, long ffn, long residualGroups = 1, long layerEmbeddings = 0) =>
        checked((residualGroups * hidden + hidden * 3 + attention + ffn * 4 + 3 * layerEmbeddings) * sizeof(float));

    /// <summary>The PLE layer's total embedding width. A qwen4exp file stores the per-head row width under <c>embedding_length_per_layer_input</c>,
    /// so its total is the table's row width times the heads (the rule <c>Qwen4GgufConfig.PleEmbedDimOf</c> applies). Other PLE models keep their key.</summary>
    private static long PleEmbedDim(IReadOnlyCollection<TextTensorInfo> tensors, Func<string, long?> archValue)
    {
        long? ngramSize = archValue("ple.ngram_size");
        long? headsPerNgram = archValue("ple.heads_per_ngram");
        if (ngramSize is null || headsPerNgram is null) return archValue("embedding_length_per_layer_input") ?? 0;
        long width = tensors.FirstOrDefault(static t => t.Name == "per_layer_token_embd.weight").Width;
        return width * Qwen4Config.PleHeadsOf((int)ngramSize.Value, (int)headsPerNgram.Value);
    }

    /// <summary>Why the packed CPU kernels cannot run this model's experts in place, or null when they can: every <c>*_exps</c>
    /// tensor must be a format <see cref="CpuExpertKernels.Supports"/> accepts, and the model and expert widths must fill its blocks.</summary>
    private static string? ExpertsHostReason(IReadOnlyCollection<TextTensorInfo> tensors, Func<string, long?> archValue)
    {
        long hidden = archValue("embedding_length") ?? 0;
        long inter = archValue("expert_feed_forward_length") ?? archValue("feed_forward_length") ?? 0;
        return ExpertsHostReason(tensors.Where(static t => t.Name.Contains("_exps.", StringComparison.Ordinal)).Select(static t => t.DType),
            hidden, inter);
    }

    /// <summary>Why the packed CPU kernels cannot run routed experts stored as <paramref name="expertTypes"/> with model width
    /// <paramref name="hidden"/> and expert width <paramref name="intermediate"/>, or null when they can: every type must be one
    /// <see cref="CpuExpertKernels.Supports"/> accepts, and both widths must fill its blocks. The reason completes a sentence
    /// starting "Expert offload runs missed experts on the CPU, and".</summary>
    public static string? ExpertsHostReason(IEnumerable<DType> expertTypes, long hidden, long intermediate)
    {
        ArgumentNullException.ThrowIfNull(expertTypes);
        foreach (DType dtype in expertTypes.Distinct())
        {
            if (!CpuExpertKernels.Supports(dtype))
                return $"its experts are stored in {dtype.Name}, which the CPU expert kernels do not read (Q8_0, Q4_0, Q4_K, Q5_K or Q6_K).";
            int block = dtype.BlockElementCount;
            if (hidden <= 0 || intermediate <= 0 || hidden % block != 0 || intermediate % block != 0
                || hidden % CpuExpertKernels.QuantBlock != 0 || intermediate % CpuExpertKernels.QuantBlock != 0)
                return $"its widths ({hidden} and {intermediate}) do not fill {dtype.Name} blocks of {block}.";
        }
        return null;
    }

    /// <summary>Bytes for the active recurrent state, conversation marks and a rollback during prefill.</summary>
    internal static long Qwen4StateMarkBytes(Func<string, long?> archValue)
    {
        int kernel = (int)(archValue("ssm.conv_kernel") ?? 0);
        int heads = (int)(archValue("ssm.time_step_rank") ?? 0);
        int inner = (int)(archValue("ssm.inner_size") ?? 0);
        int keyDim = (int)(archValue("ssm.state_size") ?? 0);
        int keyHeads = (int)(archValue("ssm.group_count") ?? 0);
        // Partial header probes can lack the SSM dimensions. Never credit a negative convolution history.
        if (kernel <= 0 || heads <= 0 || inner <= 0 || keyDim <= 0 || keyHeads <= 0) return 0;
        return checked(Qwen4Model.DeviceStateCopies * Qwen4Config.DeltaNetStateBytes(kernel, keyHeads, keyDim, heads, inner / heads));
    }

    /// <summary>Whether <paramref name="name"/> is a qwen4exp block's key projection, which only its full-attention layers have.</summary>
    internal static bool IsQwen4AttentionKey(string name) =>
        name.StartsWith("blk.", StringComparison.Ordinal) && name.EndsWith(".attn_k.weight", StringComparison.Ordinal);

    /// <summary>Counts extra copies after GgufLanguageModel splits checkpoint stacks and GenericTransformer fuses compatible rows.</summary>
    private static (long Required, long Optional) ProjectionCopies(Dictionary<string, TextTensorInfo> tensors, TextTensorInfo source,
        int layer, string key, string architecture)
    {
        if (key == "ffn_up.weight")
        {
            DType up = TransformerType(source);
            long bytes = TransformerBytes(source, up);
            if (architecture is "phi3" or "glm4") return (0, bytes);
            if (tensors.TryGetValue($"blk.{layer}.ffn_gate.weight", out TextTensorInfo gate) && TransformerType(gate) == up)
            {
                long fusedBias = tensors.TryGetValue($"blk.{layer}.ffn_gate.bias", out TextTensorInfo gateBias)
                    && tensors.TryGetValue($"blk.{layer}.ffn_up.bias", out TextTensorInfo upBias)
                    ? checked((gateBias.Elements + upBias.Elements) * sizeof(float)) : 0;
                return (fusedBias, checked(bytes + TransformerBytes(gate, up)));
            }
            return default;
        }
        if (key == "attn_qkv.weight" && architecture is "phi3" or "gpt2" or "bloom" or "gptneox")
            return (0, TransformerBytes(source, TransformerType(source)));
        if (key == "attn_qkv.bias" && architecture is "gpt2" or "bloom" or "gptneox")
            return (checked(source.Elements * sizeof(float)), 0);
        if (key != "attn_q.weight") return default;
        // Full QKV replaces its individual matrices. Partial QK is only used for single-token decode.
        TextTensorInfo q = source;
        string prefix = $"blk.{layer}.attn_";
        if (!tensors.TryGetValue(prefix + "k.weight", out TextTensorInfo k)
            || !tensors.TryGetValue(prefix + "v.weight", out TextTensorInfo v)) return default;
        DType type = TransformerType(q);
        if (type != TransformerType(k)) return default;
        bool full = type == TransformerType(v);
        if (!full && !EngineKnobs.QkFusion.Value) return default;
        // The preloader lists a fused bias alongside its original vectors in both modes.
        bool hasV = tensors.TryGetValue(prefix + "v.bias", out TextTensorInfo vb);
        long bias = tensors.TryGetValue(prefix + "q.bias", out TextTensorInfo qb)
            && tensors.TryGetValue(prefix + "k.bias", out TextTensorInfo kb) && (!full || hasV)
            ? checked((qb.Elements + kb.Elements + (full ? vb.Elements : 0)) * sizeof(float)) : 0;
        long fused = checked(TransformerBytes(q, type) + TransformerBytes(k, type) + (full ? TransformerBytes(v, type) : 0));
        return full ? (bias, fused) : (checked(bias + fused), 0);
    }

    private static long TransformerBytes(TextTensorInfo tensor, DType type) =>
        type.IsQuantized ? type.ComputeByteCount(tensor.Elements) : checked(tensor.Elements * type.SizeInBytes);

    /// <summary>GenericTransformer widens normalization vectors, biases and routing gates before preloading a stage.</summary>
    private static DType TransformerType(TextTensorInfo t) =>
        MoeFeedForward.IsGgufRouter(t.Name) || t.Name.EndsWith("_norm.weight", StringComparison.Ordinal)
            || t.Name.EndsWith(".bias", StringComparison.Ordinal)
            ? DType.F32 : DeviceType(t);

    /// <summary>The loader widens unsupported quantizations to F32 before upload.</summary>
    private static DType DeviceType(TextTensorInfo t) =>
        t.DType.IsQuantized && !GgufLanguageModel.KeepsQuantizedOnGpu(t.DType.Name) ? DType.F32 : t.DType;

    /// <summary>Tensors the load fuses into a second copy (q|k|v, dense gate|up) and keeps beside the original.</summary>
    private static bool IsFusedSource(string name) =>
        name.EndsWith(".attn_q.weight", StringComparison.Ordinal) || name.EndsWith(".attn_k.weight", StringComparison.Ordinal)
        || name.EndsWith(".attn_v.weight", StringComparison.Ordinal) || name.EndsWith(".ffn_gate.weight", StringComparison.Ordinal)
        || name.EndsWith(".ffn_up.weight", StringComparison.Ordinal);

    private static long? ReadInteger(GgufMetadata meta, string key) =>
        meta.TryGetValue(key, out object? value)
            ? value switch
            {
                uint u => u,
                int i => i,
                ulong ul => (long)ul,
                long l => l,
                ushort us => us,
                short s => s,
                byte b => b,
                sbyte sb => sb,
                _ => null,
            }
            : null;
}

/// <summary>Storage used by the Qwen4 GGUF trunk. Conversion retains a host array or an untiled matrix beside the mapping.
/// Backend parameters are built from those arrays after conversion. Temporary bytes are released before building the parameters.</summary>
internal readonly record struct Qwen4TensorStorage(long Device, long Converted = 0, long Parameters = 0, long Temporary = 0);

/// <summary>Shared by resident, sharded and host admission. The GGUF converter splits rows of packed matrices as views,
/// except where the layout requires untiled copies. It never fuses the three attention projections.</summary>
internal readonly record struct Qwen4TensorLayout(long Hidden, long Inner, long KeyHeads, long ValueHeads, bool KeepQ8)
{
    internal static Qwen4TensorLayout FromHeader(Func<string, long?> value) =>
        new(value("embedding_length") ?? 0, value("ssm.inner_size") ?? 0, value("ssm.group_count") ?? 0,
            value("ssm.time_step_rank") ?? 0, EngineKnobs.Qwen4SsmOutQ8.Value);

    internal static Qwen4TensorLayout FromMetadata(GgufMetadata? metadata)
    {
        if (metadata is null) return default;
        string prefix = Qwen4GgufArchitecture.Of(metadata);
        return FromHeader(key => metadata.GetInteger($"{prefix}.{key}"));
    }

    internal Qwen4TensorStorage Measure(GgufTensorDescriptor tensor) =>
        Measure(new TextTensorInfo(tensor.Name, tensor.DType, tensor.Shape.ElementCount));

    internal Qwen4TensorStorage Measure(TextTensorInfo tensor)
    {
        string key = tensor.Name;
        int dot = key.StartsWith("blk.", StringComparison.Ordinal) ? key.IndexOf('.', 4) : -1;
        if (dot > 4) key = key[(dot + 1)..];
        DType type = tensor.DType;
        long stored = type.ComputeByteCount(tensor.Elements);
        bool identity = KeyHeads > 0 && KeyHeads == ValueHeads;
        checked
        {
            long wide = tensor.Elements * sizeof(float);
            // Qwen4 builds the two F32 gates after untile scratch is gone. An F32 mapping needs no copy.
            if (key is "ffn_gate_inp.weight" or "ffn_gate_inp_shexp.weight")
                return new(wide, Parameters: type == DType.F32 ? 0 : wide);
            if (key == "attn_qkv_gate.weight" && !identity)
            {
                // Q/K stay views of the mapping. Only V and Z get new whole-row copies.
                long rows = Hidden > 0 && Inner > 0 ? Math.Min(tensor.Elements, 2 * Hidden * Inner) : tensor.Elements;
                return new(stored, type.ComputeByteCount(rows));
            }
            if (key == "ssm_out.weight" && !identity)
            {
                bool packed = KeepQ8 && type == DType.Q8_0 && ValueHeads > 0 && Inner > 0
                    && Inner % ValueHeads == 0 && (Inner / ValueHeads) % type.BlockElementCount == 0;
                if (!type.IsQuantized || packed) return new(stored, stored);
                // UntileColumns holds the decoded source and reordered destination until the F16 cast finishes.
                long narrow = tensor.Elements * sizeof(ushort);
                return new(narrow, narrow, Temporary: 2 * wide);
            }
            if (key == "ssm_beta_alpha.weight")
                return new(wide, wide, Temporary: 2 * wide); // source, slice and untiled rows while building the two F32 matrices

            if (key is "ple_conv1d.weight" or "ple_norm_key.weight" or "ple_norm_query.weight" or "ple_norm_conv.weight")
            {
                // Separate step and many-row parameters. The latter also owns one hidden-width ones vector per PLE layer.
                long parameters = 2 * wide + (key == "ple_norm_key.weight" ? Hidden * sizeof(float) : 0);
                return new(parameters, key == "ple_conv1d.weight" ? 2 * wide : wide, parameters, wide);
            }
            if (key.StartsWith("hc_", StringComparison.Ordinal) || key.StartsWith("output_hc_", StringComparison.Ordinal)
                || key.StartsWith("indexer.", StringComparison.Ordinal)
                || key is "ssm_a" or "ssm_conv1d.weight" or "ssm_dt.bias" or "ssm_norm.weight" or "attn_q_norm.weight"
                    or "attn_k_norm.weight" or "ple_key.weight" or "ple_value.weight")
            {
                // Both the host reference arrays and backend tensors survive. Bound gated residuals at their F32 fallback
                // width because the Q8_0 kernel may be unavailable when the stage opens.
                return new(wide, wide, wide, key == "ssm_conv1d.weight" ? 2 * wide : wide);
            }
            return new(stored);
        }
    }
}
