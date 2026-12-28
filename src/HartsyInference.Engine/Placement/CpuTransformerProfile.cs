using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.Engine.Placement;

/// <summary>CPU GGUF weight lifetimes. Mapping bytes include every part, while the two phase peaks include
/// only owned storage. KV, token-dependent scratch and process headroom are separate admission costs.</summary>
internal readonly record struct CpuTransformerProfile(long Mapped, long Conversion, long Execution)
{
    internal string? Architecture { get; init; }
    internal int HiddenSize { get; init; }
    internal int VocabSize { get; init; }
    internal int Layers { get; init; }
    internal long KvPerRow { get; init; }

    /// <summary>Additional F32 QKV and gate/up concatenations that the standard CPU decoder
    /// can omit. The original projections remain allocated in either representation.</summary>
    internal long ProjectionCopyBytes { get; init; }
    internal long PrefillPerToken { get; init; }

    private (int Experts, int Selected, int Groups, int Width) Router { get; init; }

    internal bool Looped => Architecture == "nanbeige";
    internal bool MappedQ4K => Architecture == "muse-glimmer";
    internal long PackedWorkspace { get; init; }
    internal long SidecarMapped { get; init; }

    /// <summary>The CPU path in MoeFeedForward.ForwardRouted scores every expert, then gathers
    /// one expert at a time. A wide router can peak above even the full top-k FFN allowance.</summary>
    internal long RoutedPeakBytes(int rows)
    {
        if (Router.Experts == 0 || rows <= 0) return 0;
        checked
        {
            long experts = Router.Experts, topK = Router.Selected, groups = Router.Groups;
            long logits = rows * experts * sizeof(float);
            long pairs = rows * topK;
            long distinct = Math.Min(experts, pairs);
            long hidden = (long)rows * HiddenSize * sizeof(float);
            // During the copy, the F32 projection and the managed logits array are both live.
            long references = 2 * experts * IntPtr.Size;
            long projection = 2 * logits + references;

            // The two per-expert lists hold token indices and weights. Each list starts with
            // four slots and doubles, so its capacity is at most 2 * count + 2 when nonempty.
            long lists = references + 2 * experts * (3 * IntPtr.Size + 2 * sizeof(int));
            long capacity = 2 * pairs + 2 * distinct;
            long buckets = 2 * (capacity * sizeof(int) + distinct * 3 * IntPtr.Size);
            long selection;
            if (groups > 0)
            {
                // RouteGroupLimited reuses three score vectors and one mask across the rows.
                selection = (3 * experts + groups + topK) * sizeof(float) + groups * sizeof(bool) + buckets;
            }
            else
            {
                // Route uses two expert vectors and a top-k pair per worker. Bound workers by
                // rows without assuming a thread count. The parallel result arrays outlive the
                // workers and are still read as the picks are merged into the expert lists.
                long worker = (2 * experts + 2 * topK) * sizeof(float);
                long parallel = 2 * pairs * sizeof(int) + Math.Max(rows * worker, buckets);
                selection = Math.Max(worker + buckets, parallel);
            }
            // One expert can receive every row. Its gather and accumulator coexist with the
            // SwiGLU activation/up/product, or with the product and the down-projected rows.
            long width = (long)rows * Router.Width * sizeof(float);
            long expert = buckets + 2L * rows * sizeof(int) + 2 * hidden + Math.Max(3 * width, width + hidden);
            // Keep the same four hidden-wide buffers as the ordinary prefill estimate. Routing
            // and the expert loop are sequential and neither holds the attention workspace.
            return 4 * hidden + Math.Max(projection, lists + Math.Max(logits + selection, expert));
        }
    }

    internal static bool Handles(string arch) => arch is "llama" or "granitemoe" or "qwen2" or "qwen3" or "nanbeige" or "muse-glimmer";

    /// <summary>Mirrors GgufLanguageModel.PrepareWeights and GenericTransformer.LoadWeights for the plain
    /// dense Llama/Qwen/Nanbeige, routed Granite and mapped Muse Glimmer layouts. The descriptors must match
    /// the executor's exact dimensions and storage.</summary>
    internal static CpuTransformerProfile Read(GgufLoader probe)
    {
        GgufMetadata metadata = probe.Metadata;
        string arch = metadata.GetString("general.architecture") ?? "";
        // Mirror GgufConfigFactory's typed reads. A signed optional attention dimension does
        // not override the loader's UInt32 fallback, but num_loops accepts any integer type.
        int ReadInt(string key, uint fallback = 0) => checked((int)metadata.GetUInt32($"{arch}.{key}", fallback));
        int experts = ReadInt("expert_count");
        bool looped = arch == "nanbeige";
        bool mappedQ4K = arch == "muse-glimmer";
        // An exported scratch GGUF pads every dimension to rank four. The dense CPU executor
        // requires matrices and vectors. This is invalid input, not a reason to try the legacy guard.
        if (looped && probe.Descriptors.Values.Any(static tensor => tensor.Shape.Rank > 2))
            throw new UnsupportedModelException("The nanbeige CPU loader requires rank-2 matrices and rank-1 norms. Use the original quantized GGUF.", arch, "GGUF");
        int loops = metadata.GetInteger($"{arch}.num_loops", 1);
        if (!Handles(arch) || (experts > 0) != (arch == "granitemoe")
            || (!looped && loops != 1) || ReadInt("nextn_predict_layers") != 0
            || ReadInt("leading_dense_block_count") != 0 || ReadInt("expert_shared_count") != 0
            || ReadInt("expert_shared_feed_forward_length") != 0 || ReadInt("moe_latent_size") != 0)
            throw new NotSupportedException($"No CPU GGUF weight profile for this '{arch}' layout.");

        int layers = ReadInt("block_count"), hidden = ReadInt("embedding_length"), intermediate = ReadInt("feed_forward_length");
        int heads = ReadInt("attention.head_count"), kvHeads = ReadInt("attention.head_count_kv", (uint)heads);
        if (layers <= 0 || layers > probe.Descriptors.Count || hidden <= 0 || intermediate <= 0 || heads <= 0
            || kvHeads <= 0 || heads % kvHeads != 0)
            throw new InvalidDataException($"Invalid {arch} layer, embedding or attention dimensions.");
        int dim = ReadInt("attention.key_length");
        if (dim == 0) dim = hidden / heads;
        if (dim <= 0 || dim % 2 != 0 || ReadInt("attention.value_length", (uint)dim) != dim)
            throw new NotSupportedException($"Unsupported {arch} attention head widths for CPU admission.");
        int q = checked(heads * dim), kv = checked(kvHeads * dim);
        int topK = 1;
        if (experts > 0)
        {
            // SplitStackedExperts can consume a fused gate/up stack only if the architecture's mapper
            // preserves it. Granite uses LlamaKeyMapper, which maps the two separate projections only.
            if (probe.Descriptors.Keys.Any(static key => key.EndsWith(".ffn_gate_up_exps.weight", StringComparison.Ordinal)))
                throw new NotSupportedException("The Granite GGUF loader does not map fused gate/up expert stacks.");
            topK = ReadInt("expert_used_count", 2);
            if (topK <= 0 || topK > experts)
                throw new InvalidDataException($"Invalid {arch} expert selection count {topK} for {experts} experts.");
            // GgufConfigFactory treats the stack as authoritative over the dense FFN metadata.
            intermediate = Width("blk.0.ffn_up_exps.weight", 3);
        }

        Dictionary<int, long> parts = [];
        long widened = 0, copies = 0, fixedCopies;
        int visited = 0;
        int vocab = Width("token_embd.weight", 2);
        // Only the two-visit dense layout has a CPU profile. The loop visits share every
        // original, widened and fused weight. Each visit has its own KV slots.
        if (looped && (loops != 2 || metadata.GetBool($"{arch}.skip_loop_final_norm")
            || ReadInt("attention.key_length") != dim || ReadInt("attention.value_length") != dim
            || ReadInt("attention.head_count_kv") != kvHeads || ReadInt("rope.dimension_count") != dim
            || metadata.GetInteger($"{arch}.vocab_size") != vocab || !probe.Descriptors.ContainsKey("output.weight")
            || metadata.ContainsKey($"{arch}.attention.key_length_mla") || metadata.ContainsKey($"{arch}.attention.value_length_mla")
            || metadata.ContainsKey($"{arch}.hyper_connection.count")))
            throw new NotSupportedException("The nanbeige CPU profile requires two full dense visits with separate output and standard attention.");
        checked
        {
            Add("token_embd.weight", hidden, vocab);
            Add("output_norm.weight", hidden);
            // Without an output matrix the head aliases the already widened embedding.
            if (probe.Descriptors.ContainsKey("output.weight")) Add("output.weight", hidden, vocab);
            if ((arch is "llama" or "granitemoe") && probe.Descriptors.ContainsKey("rope_freqs.weight"))
                copies += Add("rope_freqs.weight", dim / 2); // BuildRopeScaling retains a float[] of frequency factors.

            // The rope factors are retained with or without concatenation.
            fixedCopies = copies;
            for (int layer = 0; layer < layers; layer++)
            {
                string prefix = $"blk.{layer}.";
                Add(prefix + "attn_norm.weight", hidden);
                Add(prefix + "ffn_norm.weight", hidden);
                // ConcatRows allocates the fused projections alongside their originals. Even mixed source
                // formats fuse because all inputs have been widened to F32 before LoadWeights.
                copies += Add(prefix + "attn_q.weight", hidden, q);
                copies += Add(prefix + "attn_k.weight", hidden, kv);
                copies += Add(prefix + "attn_v.weight", hidden, kv);
                Add(prefix + "attn_output.weight", q, hidden);
                if (arch == "qwen2")
                {
                    // GenericTransformer fuses a complete set of Q/K/V biases alongside the matrices.
                    copies += AttentionVector(prefix + "attn_q.bias", q);
                    copies += AttentionVector(prefix + "attn_k.bias", kv);
                    copies += AttentionVector(prefix + "attn_v.bias", kv);
                }
                else if (arch is "qwen3" or "muse-glimmer")
                {
                    // Per-head RMSNorm consumes the widened vectors in place. QDim may exceed hidden.
                    AttentionVector(prefix + "attn_q_norm.weight", dim);
                    AttentionVector(prefix + "attn_k_norm.weight", dim);
                }
                if (mappedQ4K)
                {
                    Add(prefix + "attn_gate.weight", hidden, q);
                    Add(prefix + "post_attention_norm.weight", hidden);
                    Add(prefix + "post_ffw_norm.weight", hidden);
                }
                if (experts == 0)
                {
                    copies += Add(prefix + "ffn_gate.weight", hidden, intermediate);
                    copies += Add(prefix + "ffn_up.weight", hidden, intermediate);
                    Add(prefix + "ffn_down.weight", intermediate, hidden);
                }
                else
                {
                    // StackedExperts.Split returns borrowed slices. It neither clones nor fuses the experts.
                    Add(prefix + "ffn_gate_inp.weight", hidden, experts);
                    Add(prefix + "ffn_gate_exps.weight", hidden, intermediate, experts);
                    Add(prefix + "ffn_up_exps.weight", hidden, intermediate, experts);
                    Add(prefix + "ffn_down_exps.weight", intermediate, hidden, experts);
                }
            }
        }
        // GgufSplitDetector opens one mapping for a missing split.count or any count <= 1.
        // Some single-file exporters explicitly write zero along with the total tensor count.
        int expectedParts = Math.Max(1, metadata.GetInteger("split.count", 1));
        if (visited != probe.Descriptors.Count || parts.Count != expectedParts)
            throw new NotSupportedException($"CPU GGUF profile for '{arch}' does not cover additional tensors or empty shards.");

        // CastTo and DequantizeToF32 write directly into final storage, and ConcatRows copies directly
        // into the retained fusion. No temporary full-weight scratch coexists with these destinations.
        long owned = mappedQ4K ? fixedCopies : checked(widened + copies);
        long prefill = TextPlacementDemandReader.PrefillBufferBytes(hidden, 2L * (q + (long)kv), (long)intermediate * topK);
        // A narrow FFN can leave too little allowance for wide attention. Forward keeps the input
        // embeddings, hidden state, pre-norm and both RoPE tables while ProjectQkv slices the fused
        // result into Q, K and V. This also bounds the separate path's subsequent K/V permutations.
        long attention = checked((3L * hidden + 2L * dim + (mappedQ4K ? 4L : 2L) * q + 4L * kv) * sizeof(float));
        long packedWorkspace = 0;
        if (mappedQ4K)
        {
            // Packed linear keeps at most eight rows of codes, scales and sums in pooled arrays.
            // Account for rounding each pool bucket up to the next power of two.
            long width = Math.Max(hidden, Math.Max(q, intermediate));
            const int tile = HartsyInference.Core.Backends.Cpu.Moe.CpuExpertKernels.MaxRows;
            const int block = HartsyInference.Core.Backends.Cpu.Moe.CpuExpertKernels.QuantBlock;
            packedWorkspace = checked(2 * tile * (width + width / block * (sizeof(float) + sizeof(int))));
        }
        return new CpuTransformerProfile(parts.Values.Sum(), owned, owned)
        {
            Architecture = arch, HiddenSize = hidden, VocabSize = vocab,
            ProjectionCopyBytes = looped || mappedQ4K ? 0 : checked(copies - fixedCopies),
            PackedWorkspace = packedWorkspace,
            Layers = layers,
            Router = experts == 0 ? default : (experts, topK, ReadInt("expert_group_count"), intermediate),
            KvPerRow = checked(2L * layers * loops * kv * sizeof(float)),
            PrefillPerToken = Math.Max(prefill, attention),
        };

        int Width(string name, int rank) =>
            probe.Descriptors.TryGetValue(name, out GgufTensorDescriptor? tensor) && tensor.Shape.Rank == rank
                ? checked((int)tensor.Shape[1]) : throw new InvalidDataException($"Missing or malformed {arch} tensor '{name}'.");

        long AttentionVector(string name, int width)
        {
            // The config factory detects the attention dialect on layer zero. Validate it on every layer
            // before attributing copies, including the difference between per-head and full-width norms.
            if (!probe.Descriptors.TryGetValue(name, out GgufTensorDescriptor? tensor) || tensor.Shape.Rank != 1
                || tensor.Shape[0] != width || tensor.DType.IsQuantized)
                throw new NotSupportedException($"The {arch} CPU profile requires a floating-point '{name}' of width {width}.");
            return Add(name, width);
        }

        long Add(string name, params int[] dimensions)
        {
            if (!probe.Descriptors.TryGetValue(name, out GgufTensorDescriptor? tensor))
                throw new InvalidDataException($"Missing {arch} tensor '{name}'.");
            long elements = 1;
            for (int axis = 0; axis < dimensions.Length; axis++)
            {
                if (tensor.Shape.Rank != dimensions.Length || tensor.Shape[axis] != dimensions[axis] || dimensions[axis] <= 0)
                    throw new InvalidDataException($"Unexpected {arch} tensor shape {tensor.Shape} for '{name}'.");
                elements = checked(elements * dimensions[axis]);
            }
            DType type = tensor.DType;
            if (mappedQ4K && type != (dimensions.Length == 1 ? DType.F32 : DType.Q4_K))
                throw new NotSupportedException($"The mapped Muse Glimmer CPU profile requires Q4_K matrices and F32 vectors. Tensor '{name}' is {type}.");
            if (looped && (dimensions.Length == 1 ? type != DType.F32
                : type != DType.Q8_0 && type != DType.Q4_K && type != DType.Q5_K && type != DType.Q6_K))
                throw new NotSupportedException($"Unprofiled nanbeige CPU storage {type} for '{name}'.");
            if (type.IsQuantized ? !GgufCodecRegistry.Supports(type) : type != DType.F32 && type != DType.F16 && type != DType.BF16)
                throw new NotSupportedException($"No CPU GGUF conversion for {type} tensor '{name}'.");
            if (type.IsQuantized && dimensions[0] % type.BlockElementCount != 0)
                throw new InvalidDataException($"Tensor '{name}' does not contain whole {type} blocks per row.");
            long f32 = checked(elements * sizeof(float));
            long bytes = checked(type.IsQuantized ? elements / type.BlockElementCount * type.BlockByteSize : elements * type.SizeInBytes);
            if (!parts.TryGetValue(tensor.Part, out long length))
            {
                // Obtain the actual already-open mapped length once per shard. GetTensor borrows the address
                // without reading any payload. MappedFilePages validates the range without touching the pages.
                if (tensor.AbsoluteOffset < 0) throw Truncated(name);
                try
                {
                    using Tensor view = probe.GetTensor(name);
                    IReadOnlyList<MappedFileRange> ranges = MappedFilePages.Of([view]);
                    if (ranges.Count != 1) throw Truncated(name);
                    length = ranges[0].Mapping.ByteLength;
                }
                catch (ArgumentOutOfRangeException)
                {
                    throw Truncated(name);
                }
                parts.Add(tensor.Part, length);
            }
            if (tensor.RelativeOffset < 0 || tensor.AbsoluteOffset < 0 || tensor.AbsoluteOffset > length - bytes)
                throw Truncated(name);
            visited++;
            if (!mappedQ4K && type != DType.F32) widened = checked(widened + f32);
            return f32;
        }

        static InvalidDataException Truncated(string name) => new($"GGUF tensor '{name}' extends outside its mapped file.");
    }
}
