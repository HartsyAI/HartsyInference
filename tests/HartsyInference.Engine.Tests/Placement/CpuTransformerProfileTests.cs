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
    [InlineData("llama", false, false, false)]
    [InlineData("llama", false, true, true)]
    [InlineData("llama", true, false, false)]
    [InlineData("granitemoe", false, false, true)]
    [InlineData("granitemoe", true, true, false)]
    public void HeaderMatchesPreparedCpuStorage(string arch, bool allFloat, bool separateHead, bool split)
    {
        using Fixture fixture = new(arch, allFloat, separateHead, split);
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
            Assert.Equal(!separateHead, config.TieWordEmbeddings);
            // Each sliced expert contributes its own rows once. The stack itself is no longer in the
            // dictionary. F32 file views are already represented in Mapped and do not require commit.
            long measured = live.Where(tensor => !MappedTensorReads.IsMappedView(tensor)).Sum(tensor => tensor.ElementCount);
            measured += config.RopeScaling.InvFreqFactors?.Count ?? 0;
            Assert.Equal(measured * sizeof(float), profile.Conversion);
            Assert.Equal(profile.Conversion, profile.Execution);
            long qkv = 32 * (32 + 16 + 16);
            long ffn = arch == "llama" ? 2 * 32 * 64 : 0;
            long factors = arch == "llama" ? 4 : 0;
            long widened = allFloat ? 0 : 64 * 32 + (separateHead ? 64 * 32 : 0) + qkv + 32 * 32
                + 3 * 32 * 64 * (arch == "llama" ? 1 : 3);
            Assert.Equal((widened + qkv + ffn + factors) * sizeof(float), profile.Execution);
        }
        finally
        {
            foreach (Tensor tensor in live) tensor.Dispose();
        }
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("granitemoe")]
    public void CpuProbeUsesF32CacheForTheActualRequestAndIdentifiesAPolicyRefusal(string arch)
    {
        using Fixture fixture = new(arch, split: true);
        TextRequest input = new() { Messages = [], RawTokenIds = [1, 2, 3], MaxTokens = 5 };
        TextPlacement preview = TextService.PlanPlacement("cpu", fixture.Path, input);
        Assert.Equal(9, preview.ContextTokens);
        Assert.Equal(2 * 2 * 8 * sizeof(float), preview.Transformer!.Value.KvPerRow);
        Assert.Equal(fixture.Mapped, preview.CpuTransformer!.Value.Mapped);
        TextPlacement refused = TextService.PlanPlacement("cpu", fixture.Path, input with { Memory = new() { RamLimit = "1MiB" } });
        Assert.False(refused.Feasible);
        Assert.Equal(preview.HostRequiredBytes, refused.HostRequiredBytes);
        Assert.Contains("RAM limit", refused.Reason);
    }

    [Fact]
    public void RejectsExtraProjectionsAndUnsupportedArchitecture()
    {
        Assert.False(CpuTransformerProfile.Handles("llama4"));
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
            bool extra = false, bool badKey = false, bool fusedExperts = false)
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
                    writer.SetMetadata($"{arch}.embedding_length", 32u);
                    writer.SetMetadata($"{arch}.attention.head_count", 4u);
                    writer.SetMetadata($"{arch}.attention.key_length", 0u);
                    writer.SetMetadata($"{arch}.attention.head_count_kv", 2u);
                    writer.SetMetadata($"{arch}.feed_forward_length", arch == "llama" ? 64u : 32u);
                    if (arch == "granitemoe")
                    {
                        writer.SetMetadata($"{arch}.expert_count", 3u);
                        writer.SetMetadata($"{arch}.expert_used_count", 2u);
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
                        Add("blk.0.attn_q.weight", DType.Q8_0, 32, 32);
                        Add("blk.0.attn_k.weight", DType.F16, badKey ? 32 : 16, 32);
                        Add("blk.0.attn_v.weight", DType.Q4_0, 16, 32);
                        Add("blk.0.attn_output.weight", DType.Q8_0, 32, 32);
                        if (arch == "llama")
                        {
                            Add("blk.0.ffn_gate.weight", DType.Q4_0, 64, 32);
                            Add("blk.0.ffn_up.weight", DType.BF16, 64, 32);
                            Add("blk.0.ffn_down.weight", DType.Q8_0, 32, 64);
                        }
                        else
                        {
                            Add("blk.0.ffn_gate_inp.weight", DType.F32, 3, 32);
                            if (fusedExperts)
                                Add("blk.0.ffn_gate_up_exps.weight", DType.Q4_0, 3, 128, 32);
                            else
                            {
                                Add("blk.0.ffn_gate_exps.weight", DType.Q4_0, 3, 64, 32);
                                Add("blk.0.ffn_up_exps.weight", DType.Q8_0, 3, 64, 32);
                            }
                            Add("blk.0.ffn_down_exps.weight", DType.Q4_0, 3, 32, 64);
                        }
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
