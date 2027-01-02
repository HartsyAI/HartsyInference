using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Placement;

/// <summary>Allocation lifetimes of the Qwen35 GGUF loader, before any tensor is materialized.</summary>
internal readonly record struct HybridMemoryProfile(long Mapped, long Conversion, long Execution, long Recurrent, long DeviceWeights,
    long Experts, long AttentionKvPerToken, long HostKvPerToken, long LargestExpertLayer, long TowerDevice)
{
    /// <summary>Additional packed or widened token table uploaded only for graph decode.</summary>
    internal long GraphEmbeddingBytes { get; init; }

    /// <summary>Full host copy avoided by decoding block-aligned Q8 embedding rows on demand.</summary>
    internal long PackedGatherBytes { get; init; }

    /// <summary>Keep the pipeline eager for the lifetime of a placement without the graph table.</summary>
    internal bool EagerDecodeOnly { get; init; }

    /// <summary>The loader first reserves an empty cache, then grows a live cache by copying to a larger allocation.</summary>
    internal static (long Initial, long Capacity, long CopyPeak) CacheRows(int built, long limit, int prompt, int reply)
    {
        long end = (long)prompt + Math.Max(0, reply);
        if (end + 8 > limit) throw new ArgumentException($"The prompt and reply need {end + 8:N0} tokens with padding. Limit is {limit:N0}.");
        long capacity = Math.Min(Math.Max(built, Round((long)prompt + 8)), Math.Max(built, limit));
        long initial = capacity, peak = 0;
        while (capacity < end)
        {
            long next = Math.Min(Math.Max(built, limit), Round(Math.Max(capacity + 1, capacity * 3 / 2)));
            peak = capacity + next;
            capacity = next;
        }
        return (initial, capacity, peak);

        static long Round(long count) => (count + 1023) / 1024 * 1024;
    }

    /// <summary>Project only this request's KV rows. Conversion happens before the lazy cache
    /// is written. Keep the original F32 rates for forecasting a different request on a warm slot.</summary>
    internal HybridMemoryProfile WithHalfKv(int capacity) => this with
    {
        Execution = checked(Execution - HostKvPerToken / 2 * capacity),
        HostKvPerToken = HostKvPerToken / 2,
        AttentionKvPerToken = AttentionKvPerToken / 2,
    };

    /// <summary>Initial rows and largest pair of simultaneous cache buffers for this request.</summary>
    internal (long Initial, long CopyPeak) Growth { get; init; }

    /// <summary>Routing dimensions from the same metadata as Qwen35Model. Each projection has equally sized expert slices.</summary>
    internal (long Count, long TopK) Routing { get; init; }

    /// <summary>All trunk layers have the three gated expert projections as device-readable GGUF slices.</summary>
    internal bool DeviceExpertMisses { get; init; }

    /// <summary>GPU casts of the projections used by the trunk after untile and expansion.</summary>
    internal WeightCastProfile? WeightCasts { get; init; }

    /// <summary>CPU LinearTransB widens one half projection per call. Logits run after the trunk.</summary>
    internal long CpuProjectionScratch { get; init; }
    internal long CpuLogitsScratch { get; init; }

    /// <summary>Loop residual streams, normalization and router workspace per token.</summary>
    internal long LoopWorkspacePerToken { get; init; }

    /// <summary>Minimum activation bytes per row while scanning a linear-attention layer.</summary>
    internal long CpuLinearRow { get; init; }

    internal long CpuPrefillRow(long ordinary) => Math.Max(CpuLinearRow, checked(ordinary + LoopWorkspacePerToken));

    /// <summary>Cold CPU phases. Vision runs before the first KV write. Decode scratch does not
    /// overlap the copy that expands a populated cache.</summary>
    internal (long Bytes, string Phase) CpuPeak(int context, long perRow, int prompt)
    {
        checked
        {
            long weights = Execution - context * HostKvPerToken;
            long initial = Growth.Initial == 0 ? context : Growth.Initial;
            (long Bytes, string Phase) peak = (Conversion, "conversion");
            Pick(weights - Recurrent + TowerWorkspace, "vision");
            Pick(weights + initial * HostKvPerToken + CpuWorkspace(perRow, prompt), "prefill");
            Pick(weights + Growth.CopyPeak * HostKvPerToken, "KV growth");
            Pick(Execution + CpuWorkspace(perRow, 1), "decode");
            return peak;

            void Pick(long bytes, string phase)
            {
                if (bytes > peak.Bytes) peak = (bytes, phase);
            }
        }
    }

    /// <summary>The logits projection starts after the trunk releases its layer workspace.</summary>
    internal long CpuWorkspace(long perRow, int tokens) =>
        Math.Max(CpuLogitsScratch, checked(perRow * Math.Max(1, tokens) + CpuProjectionScratch));

    private long LargestStack { get; init; }
    private long Hidden { get; init; }

    internal RoutedExpertWindow ExpertWindow => new(Experts, LargestExpertLayer, Routing.Count, Routing.TopK)
    {
        LargestStackElements = LargestStack, Hidden = Hidden,
    };

    /// <summary>Bytes in addition to the final cache. A decode resize and prompt scratch do not coexist.</summary>
    internal long ExtraForPeak(long perRow, long context, long scratch, long decode = 0)
    {
        if (Growth.CopyPeak == 0) return Math.Max(scratch, decode);
        return checked(Math.Max(decode, Math.Max(Growth.Initial * perRow + scratch, Growth.CopyPeak * perRow) - context * perRow));
    }

    /// <summary>Only these loaders share the same GGUF conversion and ownership rules.</summary>
    internal static bool Handles(string architecture, bool cpu = false) =>
        architecture is "qwen35" or "qwen35moe" || cpu && architecture == Qwen35Model.SenseNovaLoopArchitecture;

    /// <summary>Profiles an already parsed shard set, including the eager projector if present.</summary>
    internal static HybridMemoryProfile Read(GgufLoader loader, BackendCapabilities backend, int context, Projector? projector, ImageData? image,
        bool? vulkanF16Gemm = null, bool graphDecodeSupported = true)
    {
        GgufMetadata m = loader.Metadata;
        string arch = m.GetString("general.architecture")!;
        long Get(string key, uint fallback = 0) => m.GetUInt32($"{arch}.{key}", fallback);
        long blocks = Get("block_count") - Get("nextn_predict_layers", m.GetUInt32($"{arch}.nextn.predict_layers"));
        long interval = Get("full_attention_interval", 4);
        long groups = Get("ssm.group_count"), heads = Get("ssm.time_step_rank"), inner = Get("ssm.inner_size");
        long width = Get("attention.key_length");
        if (width == 0) width = Get("embedding_length") / Math.Max(1, Get("attention.head_count"));
        long kvHeads = Get("attention.head_count_kv", (uint)Get("attention.head_count"));
        if (blocks is <= 0 or > 65536 || groups <= 0 || heads <= 0 || heads % groups != 0 || interval <= 0 || inner <= 0 || inner % heads != 0)
            throw new InvalidDataException("Invalid hybrid attention dimensions in the GGUF header.");
        long attention = blocks / interval;
        bool[]? recurrent = m.GetBoolArray($"{arch}.attention.recurrent_layers");
        SenseNovaLoopConfig? loop = null;
        if (arch == Qwen35Model.SenseNovaLoopArchitecture)
        {
            if (!backend.Name.Equals("cpu", StringComparison.OrdinalIgnoreCase) || Get("expert_count") > 0)
                throw new NotSupportedException("Only dense CPU SenseNova-Loop GGUF placement is profiled.");
            if (width <= 0 || kvHeads <= 0 || Get("ssm.conv_kernel") <= 0 || Get("ssm.state_size") <= 0)
                throw new InvalidDataException("Invalid attention or recurrent state dimensions for SenseNova-Loop.");
            loop = Qwen35Model.ReadSenseNovaLoop(m, arch, (int)blocks);
            recurrent = Qwen35Model.SenseNovaLinearLayers(loop, recurrent, checked((int)interval));
        }
        if (recurrent is { Length: > 0 })
        {
            if (recurrent.Length < blocks) throw new InvalidDataException("The recurrent layer mask is shorter than the hybrid trunk.");
            attention = recurrent.Take(checked((int)blocks)).LongCount(static x => !x);
        }
        long state = checked((blocks - attention) * sizeof(float) * (inner * (inner / heads)
            + (Get("ssm.conv_kernel") - 1) * (inner + 2 * groups * Get("ssm.state_size"))));
        long kv = checked(2 * width * kvHeads * sizeof(float));
        // FixedKvCache creates lazy descriptors for every layer. Only full attention ever writes K/V.
        // Keep room for a host mirror for those layers even when device-only append can avoid it.
        long attentionRow = checked(attention * kv);
        HybridMemoryProfile profile = Measure(loader.Descriptors.Values, backend, heads != groups, state,
            attentionRow, attentionRow, context, graphDecodeSupported && Core.Configuration.EngineKnobs.SsmGraph.Value, checked((int)blocks),
            vulkanF16Gemm, loop, recurrent, Get("embedding_length"), inner)
            with
            {
                Routing = (Get("expert_count"), Get("expert_used_count", 8)),
                Hidden = Get("embedding_length"),
                DeviceExpertMisses = CanUploadExperts(loader.Descriptors, checked((int)blocks), Get("expert_count"), backend),
            };
        if (backend.Name.Equals("cpu", StringComparison.OrdinalIgnoreCase) && blocks != attention)
        {
            // LinearAttnCore holds qkvMixed, z, oT, both gates and the split Q/K/V. The residual,
            // collapsed input and (inside MhcBlock) pre, post, comb and streams remain live too.
            long streams = loop?.Streams ?? 0, hidden = Get("embedding_length");
            long perRow = checked((4 * groups * Get("ssm.state_size") + 4 * inner + 2 * heads
                + (2 + streams) * hidden + 2 * streams + streams * streams) * sizeof(float));
            profile = profile with { CpuLinearRow = perRow };
        }
        if (projector is not { } tower) return profile;
        long projectorLoad = checked(profile.Execution - state - attentionRow * context + tower.Owned + tower.Temporary);
        return profile with
        {
            Conversion = Math.Max(profile.Conversion, projectorLoad),
            ProjectorLoad = projectorLoad,
            Execution = checked(profile.Execution + tower.Owned),
            Vision = tower.Memory,
            TowerDevice = image is null ? 0 : tower.Memory.Weights,
            TowerWorkspace = image is null ? 0 : tower.Memory.Project(image.Width, image.Height).Workspace,
        };
    }

    /// <summary>Qwen35Model.BuildMoeLayerWeights splits these three tensors into ordinary device projections.
    /// Other layouts and packed formats still need a compatible host runner or a resident plan.</summary>
    internal static bool CanUploadExperts(IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        int blocks, long count, BackendCapabilities backend)
    {
        if (!backend.SupportsQuantized || count <= 0 || blocks <= 0 || blocks > tensors.Count / 3) return false;
        for (int layer = 0; layer < blocks; layer++)
        {
            if (!Supports($"blk.{layer}.ffn_gate_exps.weight") || !Supports($"blk.{layer}.ffn_up_exps.weight")
                || !Supports($"blk.{layer}.ffn_down_exps.weight"))
                return false;
        }
        return true;

        bool Supports(string name)
        {
            if (!tensors.TryGetValue(name, out GgufTensorDescriptor? tensor) || tensor.Shape.Rank != 3 || tensor.Shape[2] != count)
                return false;
            DType type = tensor.DType;
            if (!type.IsQuantized) return type == DType.F32 || type == DType.F16 || type == DType.BF16;
            return GgufLanguageModel.KeepsQuantizedOnGpu(type.Name) && tensor.Shape[0] % type.BlockElementCount == 0
                && (backend.QuantizedTypes is null || backend.QuantizedTypes.Contains(type));
        }
    }

    internal readonly record struct Projector(Qwen3VlMemory Memory, long Owned, long Temporary);

    /// <summary>Host peak while splitting the eager tower. The trunk has been uploaded but the lazy
    /// recurrent mirrors, attention cache and optional weight casts have not been populated yet.</summary>
    internal long ProjectorLoad { get; init; }
    internal Qwen3VlMemory? Vision { get; init; }
    internal long TowerWorkspace { get; init; }

    /// <summary>Read the sidecar before tokenization. The merged grid changes the cache reservation.</summary>
    internal static Projector? ReadProjector(string path, bool images)
    {
        string? sidecar = TextService.FindMmproj(path);
        if (sidecar is null) return null;
        try
        {
            using GgufLoader projector = new();
            projector.Load(sidecar, reuseHeaders: true);
            if (projector.Metadata.GetString("clip.projector_type") != "qwen3vl_merger" && !TextService.IsQwen3Vl(sidecar))
                return null;
            (long owned, long temporary) = Qwen3VlEncoder.HostProfile(projector);
            return new Projector(Qwen3VlEncoder.Profile(projector), owned, temporary);
        }
        catch (Exception ex) when (!images && ex is IOException or InvalidDataException or NotSupportedException)
        {
            Core.Logging.Logs.Debug($"[Memory] Optional vision sidecar unavailable: {ex.Message}");
            return null;
        }
    }

    /// <summary>Views borrow their source. A column permutation temporarily holds two F32 buffers beside its F16 result.</summary>
    internal static HybridMemoryProfile Measure(IEnumerable<GgufTensorDescriptor> descriptors, BackendCapabilities backend,
        bool untile, long recurrent, long hostKv, long attentionKv, int context, bool graph = false, int trunkLayers = int.MaxValue,
        bool? vulkanF16Gemm = null, SenseNovaLoopConfig? loop = null, bool[]? linear = null, long hidden = 0, long inner = 0)
    {
        if (backend.Name.Equals("cpu", StringComparison.OrdinalIgnoreCase))
            return HybridCpuProfile.Measure(descriptors, untile, recurrent, hostKv, attentionKv, context, trunkLayers, loop, linear, hidden, inner);
        checked
        {
            long mapped = 0, owned = 0, device = 0, experts = 0, scratch = 0, largestRead = 0;
            long embedding = 0, graphEmbedding = 0, packedGather = 0, largestStack = 0;
            WeightCastProfile.Builder? casts = backend.SupportsQuantized && backend.Name.StartsWith("cuda", StringComparison.OrdinalIgnoreCase)
                ? new(trunkLayers, fuse: false, grouped: true) : null;
            if (backend.Name.StartsWith("vulkan", StringComparison.OrdinalIgnoreCase))
                casts = new(trunkLayers, fuse: false, grouped: false)
                {
                    VulkanF16Gemm = backend.SupportsF16 && (vulkanF16Gemm ?? Core.Configuration.EngineKnobs.VkF16Gemm.Value),
                };
            DType embeddingType = DType.F32;
            long embeddingElements = 0;
            bool separateHead = false, packedEmbedding = false, embeddingScale = false, outputScale = false;
            (DType Type, long Elements)? packedOutput = null;
            Dictionary<string, long> layers = new(StringComparer.Ordinal);
            foreach (GgufTensorDescriptor d in descriptors)
            {
                long count = d.Shape.ElementCount, f32 = count * sizeof(float);
                long stored = d.DType.ComputeByteCount(count);
                mapped += stored;
                string name = d.Name;
                // Fold removes scale tensors before the upload. Vulkan direct GEMV rejects a non-unit
                // factor. Metadata alone cannot prove that a factor is one, so reserve the fallback cast.
                if (name.EndsWith(".scale", StringComparison.Ordinal))
                {
                    outputScale |= name == "output.scale";
                    embeddingScale |= name == "token_embd.scale";
                    continue;
                }
                bool expert = name.Contains("_exps.", StringComparison.Ordinal);
                if (name == "output.weight") separateHead = true;
                bool expanded = Qwen35Model.ExpandProjection(d.DType, !backend.SupportsQuantized, backend.QuantizedTypes);
                DType type = expanded ? DType.F32 : d.DType;
                if (expanded) owned += f32;
                if (Qwen35Model.NeedsHostFloat(name, d.Shape.Rank) && d.DType != DType.F32)
                {
                    if (!expanded || name.Contains("ssm_conv1d", StringComparison.Ordinal)) owned += f32;
                    type = DType.F32;
                }
                long bytes = type.ComputeByteCount(count);
                if (!expert || expanded) largestRead = Math.Max(largestRead, stored);
                // ForwardLastLogits always projects one F32 row, including image prefill.
                // Vulkan publishes its direct GEMV formats in QuantizedTypes. GGUF stores K first.
                bool directHead = casts?.VulkanF16Gemm is not null && type.IsQuantized && backend.QuantizedTypes?.Contains(type) == true
                    && d.Shape.Rank == 2 && d.Shape[0] > 0 && d.Shape[0] % type.BlockElementCount == 0;
                if (name == "token_embd.weight")
                {
                    packedEmbedding = directHead;
                    embeddingType = type;
                    embeddingElements = count;
                    embedding = bytes;
                    graphEmbedding = bytes;
                    if (Qwen35Model.NeedsEmbeddingCopy(type, false))
                    {
                        owned += f32;
                        graphEmbedding = f32;
                        if (type == DType.Q8_0 && d.Shape.Rank == 2 && d.Shape[0] % type.BlockElementCount == 0)
                            packedGather = f32;
                    }
                    continue;
                }
                // Draft tensors are mapped and may have been widened, but only trunk experts get views and only
                // trunk linear-attention projections are untiled. Other draft weights remain in EnumerateWeights.
                bool draft = Qwen4MtpLayout.IsDraftTensor(name, trunkLayers);
                if (expert)
                {
                    if (draft) continue;
                    casts?.Add(name, type, count, d.Shape.Rank == 3 ? d.Shape[2] : 0);
                    experts += bytes;
                    if (type.IsQuantized && type != DType.NVFP4) largestStack = Math.Max(largestStack, count);
                    string layer = name[..name.IndexOf("_exps.", StringComparison.Ordinal)];
                    int dot = layer.LastIndexOf('.');
                    if (dot >= 0) layer = layer[..dot];
                    layers[layer] = layers.GetValueOrDefault(layer) + bytes;
                    continue;
                }
                if (untile && !draft && name.StartsWith("blk.", StringComparison.Ordinal))
                {
                    string key = name[(name.IndexOf('.', 4) + 1)..];
                    if (key is "attn_qkv.weight" or "attn_gate.weight" or "attn_qkv_gate.weight" or "ssm_beta.weight"
                        or "ssm_alpha.weight" or "ssm_beta_alpha.weight" or "ssm_a" or "ssm_dt.bias" or "ssm_conv1d.weight")
                        owned += bytes;
                    if (key == "ssm_out.weight")
                    {
                        if (type.IsQuantized)
                        {
                            scratch = Math.Max(scratch, f32 * 2);
                            type = DType.F16;
                            bytes = count * sizeof(ushort);
                        }
                        owned += bytes;
                    }
                }
                if (directHead && name == "output.weight") packedOutput = (type, count);
                else if (!draft) casts?.Add(name, type, count);
                device += bytes;
            }
            if (outputScale && packedOutput is { } head) casts?.Add("output.weight", head.Type, head.Elements);
            if (!separateHead)
            {
                if (!packedEmbedding || embeddingScale) casts?.Add("token_embd.weight", embeddingType, embeddingElements);
                device += embedding;
            }
            long graphBytes = backend.SupportsQuantized && graph && experts == 0
                && (separateHead || graphEmbedding != embedding) ? graphEmbedding : 0;
            device += graphBytes;
            long hostState = recurrent * 2 + hostKv * context;
            return new HybridMemoryProfile(mapped, owned + Math.Max(scratch, largestRead), owned + hostState,
                recurrent, device, experts, attentionKv, hostKv, layers.Values.DefaultIfEmpty().Max(), 0)
            {
                LargestStack = largestStack,
                WeightCasts = casts?.Build(),
                GraphEmbeddingBytes = graphBytes,
                PackedGatherBytes = packedGather,
            };
        }
    }
}
