using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Model-free checks against the actual CPU widening, expert slicing and fusion code.</summary>
public sealed class CpuTransformerProfileTests
{
    [Theory]
    [InlineData("llama", false, false, false, false)]
    [InlineData("llama", false, true, true, false)]
    [InlineData("llama", true, false, false, false)]
    [InlineData("granitemoe", false, false, true, false)]
    [InlineData("granitemoe", true, true, false, false)]
    [InlineData("qwen2", false, true, false, false)]
    [InlineData("qwen2", false, false, true, true)]
    [InlineData("qwen3", false, false, false, false)]
    [InlineData("qwen3", false, true, true, true)]
    public void HeaderMatchesPreparedCpuStorage(string arch, bool allFloat, bool separateHead, bool split, bool halfVectors)
    {
        using Fixture fixture = new(arch, allFloat, separateHead, split, halfVectors: halfVectors);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        CpuTransformerProfile profile = CpuTransformerProfile.Read(probe);
        Assert.Equal(fixture.Mapped, profile.Mapped);

        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(fixture.Path);
        (Dictionary<string, Tensor> weights, TransformerConfig config) = GgufLanguageModel.PrepareWeights(
            handle, lowVramQuant: false, dequantizeToF32: true, keepQuantized: null);
        HashSet<Tensor> live = new(weights.Values, ReferenceEqualityComparer.Instance);
        try
        {
            using GenericTransformer model = new(config);
            model.LoadWeights(weights, "model");
            live.UnionWith(model.EnumerateWeights());
            Assert.All(live, tensor => Assert.Equal(DType.F32, tensor.DType));
            Assert.Equal(config.HiddenSize, profile.HiddenSize);
            Assert.Equal(config.VocabSize, profile.VocabSize);
            Assert.Equal(arch, profile.Architecture);
            Assert.Equal(!separateHead, config.TieWordEmbeddings);
            Assert.Equal(arch == "qwen2", config.AttentionBias);
            Assert.Equal(arch == "qwen3", config.QkNorm);
            Assert.False(config.QkNormFullDim);
            // Each sliced expert contributes its own rows once. The stack itself is no longer in the
            // dictionary. F32 file views are already represented in Mapped and do not require commit.
            long measured = live.Where(tensor => !MappedTensorReads.IsMappedView(tensor)).Sum(tensor => tensor.ElementCount);
            measured += config.RopeScaling.InvFreqFactors?.Count ?? 0;
            Assert.Equal(measured * sizeof(float), profile.Conversion);
            Assert.Equal(profile.Conversion, profile.Execution);
            long query = arch == "qwen3" ? 64 : 32;
            long qkv = 32 * (query + query / 2 + query / 2);
            long biases = arch == "qwen2" ? 32 + 16 + 16 : 0;
            long ffn = arch == "granitemoe" ? 0 : 2 * 32 * 64;
            long factors = arch == "llama" ? 4 : 0;
            long widened = allFloat ? 0 : 64 * 32 + (separateHead ? 64 * 32 : 0) + qkv + query * 32
                + 3 * 32 * 64 * (arch == "granitemoe" ? 3 : 1) + (halfVectors ? 2 * 16 : 0);
            Assert.Equal((widened + qkv + biases + ffn + factors) * sizeof(float), profile.Execution);
            Assert.Equal((qkv + biases + ffn) * sizeof(float), profile.ProjectionCopyBytes);
        }
        finally
        {
            foreach (Tensor tensor in live) tensor.Dispose();
        }
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("granitemoe")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    public void CpuProbeUsesF32CacheForTheActualRequestAndIdentifiesAPolicyRefusal(string arch)
    {
        using Fixture fixture = new(arch, split: true);
        TextRequest input = new() { Messages = [], RawTokenIds = [1, 2, 3], MaxTokens = 5 };
        TextPlacement preview = TextService.PlanPlacement("cpu", fixture.Path, input);
        Assert.Equal(9, preview.ContextTokens);
        Assert.Equal(2 * 2 * (arch == "qwen3" ? 16 : 8) * sizeof(float), preview.Transformer!.Value.KvPerRow);
        Assert.Equal(fixture.Mapped, preview.CpuTransformer!.Value.Mapped);
        TextPlacement refused = TextService.PlanPlacement("cpu", fixture.Path, input with { Memory = new() { RamLimit = "1MiB" } });
        Assert.False(refused.Feasible);
        Assert.False(preview.SkipProjectionFusion);
        Assert.True(refused.SkipProjectionFusion);
        Assert.Equal(preview.CpuTransformer.Value.ProjectionCopyBytes, refused.ProjectionCopyBytesAvoided);
        Assert.Equal(preview.HostRequiredBytes - refused.ProjectionCopyBytesAvoided, refused.HostRequiredBytes);
        Assert.Contains("RAM limit", refused.Reason);
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("granitemoe")]
    [InlineData("qwen2")]
    [InlineData("qwen3")]
    public void ProjectionSavingsFitPhysicalAndCommitBudgetsIndependently(string arch)
    {
        using Fixture fixture = new(arch, split: true);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        CpuTransformerProfile weights = CpuTransformerProfile.Read(probe);
        TransformerContext context = new(100, weights.Layers, 9, weights.KvPerRow, weights.PrefillPerToken,
            3 * weights.PrefillPerToken);
        TextPlacement Plan(long? ram, long? commit) => CpuTransformerAdmission.Plan(
            weights, context, new() { RamReserve = "0" }, ram, commit, 3, 5, null);
        TextPlacement full = Plan(long.MaxValue, long.MaxValue);
        long physical = full.HostRequiredBytes!.Value - weights.ProjectionCopyBytes;
        long commit = full.CommitBytes - weights.ProjectionCopyBytes;
        Assert.Equal(physical, commit + weights.Mapped);
        Assert.False(full.SkipProjectionFusion);
        foreach (TextPlacement lean in new[] { Plan(physical, long.MaxValue), Plan(long.MaxValue, commit) })
        {
            Assert.True(lean.Feasible, lean.Reason);
            Assert.True(lean.SkipProjectionFusion);
            Assert.Equal(physical, lean.HostRequiredBytes);
            Assert.Equal(commit, lean.CommitBytes);
            Assert.Equal(full.HostPeakPhase, lean.HostPeakPhase);
            Assert.Equal(full.ContextTokens, lean.ContextTokens);
        }
        Assert.False(Plan(physical - 1, long.MaxValue).Feasible);
        Assert.False(Plan(long.MaxValue, commit - 1).Feasible);
        TextPlacement missing = Plan(null, long.MaxValue);
        Assert.True(missing.TelemetryMissing);
        Assert.False(missing.Feasible);
        Assert.False(missing.SkipProjectionFusion);
    }

    [Fact]
    public void WideAttentionWithNarrowFfnKeepsScratchWhenProjectionCopiesAreOmitted()
    {
        const int hidden = 32, dim = 256, q = 4 * dim, kv = 2 * dim, rows = 3;
        using Fixture fixture = new("qwen3", qwen3HeadDim: dim);
        TextRequest request = new()
        {
            Messages = [], RawTokenIds = new int[rows], MaxTokens = 1, SpeculativeDecode = false,
            Temperature = 0, TopK = 0, TopP = 1, MinP = 0, RepetitionPenalty = 1,
            Memory = new() { RamReserve = "0" },
        };
        TextPlacement cold = TextService.PlanPlacement("cpu", fixture.Path, request);
        CpuTransformerProfile weights = cold.CpuTransformer!.Value;
        TransformerContext context = cold.Transformer!.Value;
        // Even without fused weights both K/V pairs coexist while switching to head-major layout.
        const long permute = (2 * hidden + 2 * dim + q + 4 * kv) * sizeof(float);
        Assert.True(permute > TextPlacementDemandReader.PrefillBufferBytes(hidden, 2 * (q + kv), 64));
        const long scratch = (3 * hidden + 2 * dim + 2 * (q + 2 * kv)) * sizeof(float);
        Assert.Equal(scratch, context.PrefillPerToken);
        Assert.Equal(rows * scratch, context.PlannedPrefill);
        Assert.Equal("prefill", cold.HostPeakPhase);
        long commit = weights.Execution - weights.ProjectionCopyBytes
            + context.PlannedRows * context.KvPerRow + rows * scratch + sizeof(int);
        TextPlacement Plan(long available) => CpuTransformerAdmission.Plan(weights, context, request.Memory!,
            long.MaxValue, available, rows, 1, null, request: request);
        TextPlacement separate = Plan(commit);
        Assert.True(separate.Feasible, separate.Reason);
        Assert.True(separate.SkipProjectionFusion);
        Assert.False(Plan(commit - 1).Feasible);

        const int next = 5;
        TextRequest longer = request with { RawTokenIds = new int[next] };
        long growth = (next + 2) * context.KvPerRow + next * scratch + sizeof(int);
        TextPlacement Warm(long available) => CpuTransformerAdmission.Forecast(separate, longer, next, 0,
            long.MaxValue, available, 0, false);
        Assert.True(Warm(growth).Feasible);
        Assert.False(Warm(growth - 1).Feasible);
    }

    [Fact]
    public void SignedAttentionOverridesIgnoredByLoaderCannotShrinkKvOrPrefill()
    {
        using Fixture fixture = new("llama", signedAttention: true);
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(fixture.Path);
        TransformerConfig config = GgufConfigFactory.FromGguf(handle.Metadata, handle.Weights);
        Assert.Equal(4, config.NumKvHeads);
        Assert.Equal(8, config.HeadDim);
        TextRequest input = new() { Messages = [], RawTokenIds = [1, 2, 3], MaxTokens = 5 };
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, input);
        TransformerContext context = plan.Transformer!.Value;
        long kv = (long)config.NumKvHeads * config.HeadDim;
        long query = (long)config.NumHeads * config.HeadDim;
        long scratch = (4 * config.HiddenSize + 2 * (query + kv) + 4 * config.IntermediateSize) * sizeof(float);
        Assert.Equal(2 * config.NumLayers * kv * sizeof(float), context.KvPerRow);
        Assert.Equal(scratch, context.PrefillPerToken);
        Assert.Equal(3 * scratch, context.PlannedPrefill);
    }

    [Fact]
    public void OnlyTheAutomaticModelOnlyContextUsesTheCheckpointCeiling()
    {
        using Fixture fixture = new("granitemoe", contextLimit: 4096);
        using IDisposable defaults = KnobProfile.Create("cpu-model-only").With(EngineKnobs.TextContextTokens, 0).Push();
        TextRequest load = new() { Messages = [] };
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, load);
        Assert.True(plan.AssumedContext);
        Assert.Equal(4097, plan.ContextTokens);
        TextService.ValidateReuse(plan, new() { VramReserve = "3GiB" }, load);
        TextRequest actual = load with { RawTokenIds = [1, 2], MaxTokens = 4095 };
        Assert.Throws<ArgumentException>(() => TextService.PlanPlacement("cpu", fixture.Path, actual));
        TextRequest hint = load with { PrefixCacheCapacityHint = 10000 };
        Assert.Equal(10000, TextService.PlanPlacement("cpu", fixture.Path, hint).ContextTokens);
        using IDisposable configured = KnobProfile.Create("cpu-model-context").With(EngineKnobs.TextContextTokens, 8192).Push();
        Assert.Equal(8192, TextService.PlanPlacement("cpu", fixture.Path, load).ContextTokens);
    }

    [Fact]
    public void GranitePrefillUsesTheValidatedStackWidthAndSelectedExpertCount()
    {
        using Fixture fixture = new("granitemoe");
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(fixture.Path);
        TransformerConfig config = GgufConfigFactory.FromGguf(handle.Metadata, handle.Weights);
        MoeConfig experts = Assert.IsType<MoeConfig>(config.Moe);
        Assert.Equal(32, config.IntermediateSize);
        Assert.Equal(64, experts.MoeIntermediateSize);
        Assert.Equal(2, experts.NumExpertsPerTok);
        TextRequest input = new() { Messages = [], RawTokenIds = [1, 2, 3], MaxTokens = 5 };
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, input);
        const long scratch = (4 * 32 + 2 * (32 + 16) + 4 * 64 * 2) * sizeof(float);
        Assert.Equal(scratch, plan.Transformer!.Value.PrefillPerToken);
    }

    [Fact]
    public void WideGraniteRouterPeaksAboveTheSelectedExpertWidthOnColdAndWarmPrefill()
    {
        const int experts = 512, rows = 128;
        using Fixture fixture = new("granitemoe", experts: experts, topK: 1);
        TextRequest request = new()
        {
            Messages = [], RawTokenIds = new int[rows], MaxTokens = 1, SpeculativeDecode = false,
            Temperature = 0, TopK = 0, TopP = 1, MinP = 0, RepetitionPenalty = 1,
            Memory = new() { RamReserve = "0" },
        };
        TextPlacement cold = TextService.PlanPlacement("cpu", fixture.Path, request);
        CpuTransformerProfile weights = cold.CpuTransformer!.Value;
        TransformerContext context = cold.Transformer!.Value;
        // ComputeRouterLogits and the host copy alone exceed the old top-1 FFN bound.
        const long twoLogits = 2L * rows * experts * sizeof(float);
        Assert.True(twoLogits > context.PlannedPrefill);
        long routed = weights.RoutedPeakBytes(rows);
        Assert.True(routed >= twoLogits + 2L * experts * sizeof(float));
        Assert.Equal("MoE prefill", cold.HostPeakPhase);
        long incremental = context.PlannedRows * context.KvPerRow + routed + sizeof(int);
        Assert.Equal(weights.Execution + incremental, cold.CommitBytes);
        Assert.Equal(weights.Mapped + cold.CommitBytes, cold.HostRequiredBytes);

        const int next = 256;
        long growth = (next + 2) * context.KvPerRow + weights.RoutedPeakBytes(next) + sizeof(int);
        TextRequest longer = request with { RawTokenIds = new int[next] };
        TextPlacement Warm(long commit) => CpuTransformerAdmission.Forecast(cold, longer, next, 0, growth, commit, 0, false);
        Assert.Equal("MoE prefill", Warm(growth).HostPeakPhase);
        Assert.True(Warm(growth).Feasible);
        Assert.Equal(growth, Warm(growth).CommitBytes);
        Assert.False(Warm(growth - 1).Feasible);
    }

    [Fact]
    public void GroupLimitedGranitePricesSelectionVectorsAndCommitOnOneRow()
    {
        const int experts = 512, groups = 128, topK = 2;
        using Fixture fixture = new("granitemoe", experts: experts, topK: topK, groups: groups);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        CpuTransformerProfile weights = CpuTransformerProfile.Read(probe);
        // The logits, sigmoid, corrected choices, masked scores, group scores, group mask and picks coexist.
        const long vectors = (4 * experts + groups + topK) * sizeof(float) + groups * sizeof(bool);
        Assert.True(weights.RoutedPeakBytes(1) >= vectors);
        Assert.Equal(0, weights.RoutedPeakBytes(0));
        TextRequest request = new()
        {
            Messages = [], RawTokenIds = [1], MaxTokens = 1, SpeculativeDecode = false,
            Temperature = 0, TopK = 0, TopP = 1, MinP = 0, RepetitionPenalty = 1,
            Memory = new() { RamReserve = "0" },
        };
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, request);
        Assert.Equal(weights.Execution + 3 * weights.KvPerRow + weights.RoutedPeakBytes(1) + sizeof(int), plan.CommitBytes);
    }

    [Fact]
    public void ZeroSplitCountDeclaresOneMappedQwen2File()
    {
        using Fixture fixture = new("qwen2", separateHead: true);
        using GgufLoader probe = new();
        probe.Load(fixture.Path, reuseHeaders: true);
        Assert.Equal(0, probe.Metadata.GetInteger("split.count", -1));
        Assert.Equal(probe.Descriptors.Count, probe.Metadata.GetInteger("split.tensors.count"));
        Assert.Equal(fixture.Mapped, CpuTransformerProfile.Read(probe).Mapped);

        TextRequest request = new() { Messages = [], RawTokenIds = [1, 2, 3], MaxTokens = 5 };
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, request);
        Assert.Equal(fixture.Mapped, plan.CpuTransformer!.Value.Mapped);
    }

    [Theory]
    [InlineData("qwen2", "attn_v.bias")]
    [InlineData("qwen3", "attn_q_norm.weight")]
    public void RejectsPartialBiasOrFullWidthNorm(string arch, string vector)
    {
        using Fixture fixture = new(arch, unsupportedAttention: true);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => CpuTransformerProfile.Read(probe));
        Assert.Contains(vector, error.Message);
    }

    [Fact]
    public void RejectsExtraProjectionsAndUnsupportedArchitecture()
    {
        Assert.False(CpuTransformerProfile.Handles("llama4"));
        Assert.False(CpuTransformerProfile.Handles("qwen2moe"));
        Assert.False(CpuTransformerProfile.Handles("qwen3moe"));
        Assert.False(CpuTransformerProfile.Handles("qwen35"));
        using Fixture fixture = new("llama", extra: true);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        Assert.Throws<NotSupportedException>(() => CpuTransformerProfile.Read(probe));
    }

    [Fact]
    public void FusedGraniteStacksAreNotPreservedByTheLoader()
    {
        using Fixture fixture = new("granitemoe", fusedExperts: true);
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(fixture.Path);
        Assert.DoesNotContain("model.layers.0.mlp.gate_up_exps.weight", handle.Weights.Keys);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => CpuTransformerProfile.Read(probe));
        Assert.Contains("fused gate/up", error.Message);
    }

    [Fact]
    public void RejectsMismatchedKeyProjectionBeforeWidening()
    {
        using Fixture fixture = new("llama", badKey: true);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => CpuTransformerProfile.Read(probe));
        Assert.Contains("attn_k.weight", error.Message);
    }

    [Fact]
    public void RejectsTruncatedSecondShard()
    {
        using Fixture fixture = new("granitemoe", split: true);
        using (FileStream file = File.OpenWrite(fixture.Path))
            file.SetLength(file.Length - 128);
        using GgufLoader probe = new();
        probe.Load(fixture.Path);
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => CpuTransformerProfile.Read(probe));
        Assert.Contains("ffn_down_exps.weight", error.Message);
    }

    /// <summary>One GQA layer. Row-major writer shapes become GGUF [in, out, experts] on disk.</summary>
    private sealed class Fixture : IDisposable
    {
        private readonly string[] _paths;
        public string Path => _paths[^1]; // Open the set through its last shard.
        public long Mapped => _paths.Sum(path => new FileInfo(path).Length);

        public Fixture(string arch, bool allFloat = false, bool separateHead = false, bool split = false,
            bool extra = false, bool badKey = false, bool fusedExperts = false, bool halfVectors = false,
            bool unsupportedAttention = false, bool signedAttention = false, int experts = 3, int topK = 2, int groups = 0,
            uint contextLimit = 0, int qwen3HeadDim = 16)
        {
            string stem = System.IO.Path.Combine(Directory.CreateTempSubdirectory("hartsy-cpu-").FullName, "model");
            _paths = split ? [stem + "-00001-of-00002.gguf", stem + "-00002-of-00002.gguf"] : [stem + ".gguf"];
            try
            {
                for (int part = 0; part < _paths.Length; part++)
                {
                    using GgufWriter writer = new(_paths[part]);
                    writer.SetMetadata("general.architecture", arch);
                    writer.SetMetadata($"{arch}.block_count", 1u);
                    if (contextLimit > 0) writer.SetMetadata($"{arch}.context_length", contextLimit);
                    writer.SetMetadata($"{arch}.embedding_length", 32u);
                    writer.SetMetadata($"{arch}.attention.head_count", 4u);
                    // Qwen3's query width exceeds hidden. Use its explicit head width for every projection.
                    int dim = arch == "qwen3" ? qwen3HeadDim : 8;
                    if (signedAttention)
                    {
                        // Signed keys are absent from GetUInt32's perspective. Store the actual
                        // tensors for four KV heads of width eight, as GgufConfigFactory expects.
                        writer.SetMetadata($"{arch}.attention.key_length", 4);
                        writer.SetMetadata($"{arch}.attention.value_length", 0);
                        writer.SetMetadata($"{arch}.attention.head_count_kv", 1);
                    }
                    else
                    {
                        writer.SetMetadata($"{arch}.attention.key_length", arch == "qwen3" ? (uint)dim : 0u);
                        if (arch == "qwen3") writer.SetMetadata($"{arch}.attention.value_length", (uint)dim);
                        writer.SetMetadata($"{arch}.attention.head_count_kv", 2u);
                    }
                    writer.SetMetadata($"{arch}.feed_forward_length", arch == "granitemoe" ? 32u : 64u);
                    if (arch == "granitemoe")
                    {
                        writer.SetMetadata($"{arch}.expert_count", (uint)experts);
                        writer.SetMetadata($"{arch}.expert_used_count", (uint)topK);
                        if (groups > 0)
                        {
                            writer.SetMetadata($"{arch}.expert_group_count", (uint)groups);
                            writer.SetMetadata($"{arch}.expert_group_used_count", 1u);
                        }
                    }
                    if (split)
                    {
                        writer.SetMetadata("split.no", (ulong)part);
                        writer.SetMetadata("split.count", 2UL);
                    }
                    void Add(string key, DType type, params long[] shape)
                    {
                        TensorShape dims = new(shape);
                        DType stored = allFloat ? DType.F32 : type;
                        writer.AddTensor(key, dims, stored, () => new Tensor(dims, stored));
                    }
                    if (part == 0)
                    {
                        Add("token_embd.weight", DType.Q8_0, 64, 32);
                        if (separateHead) Add("output.weight", DType.BF16, 64, 32);
                        if (arch == "llama") Add("rope_freqs.weight", DType.F32, 4);
                        Add("output_norm.weight", DType.F32, 32);
                        if (extra) Add("blk.0.attn_q.bias", DType.F32, 32);
                    }
                    if (part == _paths.Length - 1)
                    {
                        Add("blk.0.attn_norm.weight", DType.F32, 32);
                        Add("blk.0.ffn_norm.weight", DType.F32, 32);
                        Add("blk.0.attn_q.weight", DType.Q8_0, 4 * dim, 32);
                        int kv = (signedAttention ? 4 : 2) * dim;
                        Add("blk.0.attn_k.weight", DType.F16, badKey ? 4 * dim : kv, 32);
                        Add("blk.0.attn_v.weight", DType.Q4_0, kv, 32);
                        Add("blk.0.attn_output.weight", DType.Q8_0, 32, 4 * dim);
                        if (arch == "qwen2")
                        {
                            Add("blk.0.attn_q.bias", DType.F32, 4 * dim);
                            Add("blk.0.attn_k.bias", halfVectors ? DType.F16 : DType.F32, 2 * dim);
                            if (!unsupportedAttention) Add("blk.0.attn_v.bias", halfVectors ? DType.BF16 : DType.F32, 2 * dim);
                        }
                        if (arch == "qwen3")
                        {
                            Add("blk.0.attn_q_norm.weight", halfVectors ? DType.F16 : DType.F32, unsupportedAttention ? 4 * dim : dim);
                            Add("blk.0.attn_k_norm.weight", halfVectors ? DType.BF16 : DType.F32, dim);
                        }
                        if (arch != "granitemoe")
                        {
                            Add("blk.0.ffn_gate.weight", DType.Q4_0, 64, 32);
                            Add("blk.0.ffn_up.weight", DType.BF16, 64, 32);
                            Add("blk.0.ffn_down.weight", DType.Q8_0, 32, 64);
                        }
                        else
                        {
                            Add("blk.0.ffn_gate_inp.weight", DType.F32, experts, 32);
                            if (fusedExperts)
                                Add("blk.0.ffn_gate_up_exps.weight", DType.Q4_0, experts, 128, 32);
                            else
                            {
                                Add("blk.0.ffn_gate_exps.weight", DType.Q4_0, experts, 64, 32);
                                Add("blk.0.ffn_up_exps.weight", DType.Q8_0, experts, 64, 32);
                            }
                            Add("blk.0.ffn_down_exps.weight", DType.Q4_0, experts, 32, 64);
                        }
                    }
                    if (!split && arch == "qwen2")
                    {
                        // Both RAID Qwen2.5 Coder files carry these markers even though they are unsplit.
                        writer.SetMetadata("split.no", (ushort)0);
                        writer.SetMetadata("split.count", (ushort)0);
                        writer.SetMetadata("split.tensors.count", writer.TensorCount);
                    }
                    writer.Flush();
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            foreach (string file in _paths) File.Delete(file);
            Directory.Delete(System.IO.Path.GetDirectoryName(_paths[0])!);
        }
    }
}
