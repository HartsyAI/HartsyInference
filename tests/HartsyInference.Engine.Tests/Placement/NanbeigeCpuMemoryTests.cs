using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class NanbeigeCpuMemoryTests
{
    private static TextRequest Request => new()
    {
        Messages = [], RawTokenIds = [1, 2, 3], MaxTokens = 10, Temperature = 0, TopK = 0, TopP = 1,
        MinP = 0, RepetitionPenalty = 1, SpeculativeDecode = true, Memory = new() { RamReserve = "0" },
    };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BothVisitsSharePreparedWeightsButOwnSeparateKv(bool mixed)
    {
        using Fixture fixture = new(mixed: mixed);
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, Request);
        CpuTransformerProfile weights = plan.CpuTransformer!.Value;
        TransformerContext context = plan.Transformer!.Value;
        Assert.Equal(new FileInfo(fixture.Path).Length, weights.Mapped);
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(fixture.Path);
        (Dictionary<string, Tensor> prepared, TransformerConfig config) = GgufLanguageModel.PrepareWeights(
            handle, lowVramQuant: false, dequantizeToF32: true, keepQuantized: null);
        HashSet<Tensor> live = new(prepared.Values, ReferenceEqualityComparer.Instance);
        try
        {
            using GenericTransformer model = new(config);
            model.LoadWeights(prepared, "model");
            live.UnionWith(model.EnumerateWeights());
            Assert.All(live, tensor => Assert.Equal(DType.F32, tensor.DType));
            long elements = live.Where(tensor => !MappedTensorReads.IsMappedView(tensor)).Sum(tensor => tensor.ElementCount);
            Assert.Equal(elements * sizeof(float), weights.Conversion);
            Assert.Equal(weights.Conversion, weights.Execution);

            using IBackend backend = new CpuBackend();
            using IGenerationModel generation = GenerationModels.For(model, backend);
            Assert.IsType<LoopedStackModel>(generation);
            Assert.False(generation.Capabilities.SupportsSpeculation);
            using FixedKvCache kv = Assert.IsType<FixedKvCache>(generation.CreateSequenceState(new(context.PlannedRows)));
            Assert.Equal(4, kv.NumLayers);
            Assert.Equal(DType.F32, kv.StorageDType);
            long cache = Enumerable.Range(0, kv.NumLayers)
                .Sum(i => kv.KeyPrefix(i).ElementCount + kv.ValuePrefix(i).ElementCount) * sizeof(float);
            Assert.Equal(generation.EstimateSequenceBytes(context.PlannedRows), cache);
            Assert.Equal(context.KvPerRow * context.PlannedRows, cache);
            Assert.Equal(14, context.PlannedRows);
            Assert.Equal(weights.Execution + cache + context.PlannedPrefill + 10 * sizeof(int), plan.CommitBytes);
            Assert.Equal(weights.Mapped + plan.CommitBytes, plan.HostRequiredBytes);
        }
        finally
        {
            foreach (Tensor tensor in live) tensor.Dispose();
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SignedLoopAndVocabularyMetadataRetainBothVisits(bool int8)
    {
        using Fixture fixture = new(signedLoops: int8 ? (object)(sbyte)2 : 2);
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(fixture.Path);
        TransformerConfig config = GgufConfigFactory.FromGguf(handle.Metadata, handle.Weights);
        Assert.Equal(2, config.LoopCount);
        Assert.Equal(512, config.VocabSize);
        long row = 2L * config.NumLayers * config.LoopCount * config.HeadDim * config.NumKvHeads * sizeof(float);
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, Request);
        Assert.Equal(config.VocabSize, plan.CpuTransformer!.Value.VocabSize);
        Assert.Equal(row, plan.Transformer!.Value.KvPerRow);
        TextPlacementDemand demand = TextPlacementDemandReader.FromGguf(fixture.Path, 14, includeRedundantSplits: true, kvF16: false);
        Assert.Equal(row, demand.KvBytesPerToken);
    }

    [Fact]
    public void SecondVisitCarriesFirstHiddenResultDuringColdAndWarmPrefill()
    {
        using Fixture fixture = new();
        TextPlacement plan = TextService.PlanPlacement("cpu", fixture.Path, Request);
        TransformerContext context = plan.Transformer!.Value;
        // Four ordinary hidden buffers plus the loop input, Q/K/V/attention output, dense FFN.
        const long scratch = (5 * 256 + 512 + 128 + 128 + 512 + 4 * 512) * sizeof(float);
        const long row = 2 * 2 * (128 + 128) * sizeof(float);
        Assert.Equal(row, context.KvPerRow);
        Assert.Equal(scratch, context.PrefillPerToken);
        Assert.Equal(3 * scratch, context.PlannedPrefill);
        TextRequest next = Request with { RawTokenIds = [7, 8, 9, 10, 11] };
        const long growth = 16 * row + 5 * scratch + 10 * sizeof(int);
        TextPlacement Warm(long commit) => CpuTransformerAdmission.Forecast(plan, next, 5, 0, growth, commit, 0, false);
        Assert.True(Warm(growth).Feasible);
        Assert.Equal(growth, Warm(growth).CommitBytes);
        Assert.False(Warm(growth - 1).Feasible);
    }

    [Fact]
    public void RankFourExportCannotFallBackToLegacyWeightConversion()
    {
        using Fixture fixture = new(rankFour: true);
        UnsupportedModelException error = Assert.Throws<UnsupportedModelException>(() => TextService.PlanPlacement("cpu", fixture.Path, Request));
        Assert.Contains("rank-2 matrices", error.Message);
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(3, false)]
    [InlineData(2, true)]
    public void UnverifiedLoopLayoutsRemainUnprofiled(int loops, bool skipNorm)
    {
        using Fixture fixture = new(loops: loops, skipNorm: skipNorm);
        Assert.Throws<NotSupportedException>(() => TextService.PlanPlacement("cpu", fixture.Path, Request));
    }

    /// <summary>Two layers with a query width twice the hidden size and four times the KV width.</summary>
    internal sealed class Fixture : IDisposable
    {
        public string Path { get; } = System.IO.Path.Combine(Directory.CreateTempSubdirectory("hartsy-loop-").FullName, "model.gguf");

        public Fixture(bool mixed = false, bool rankFour = false, int loops = 2, bool skipNorm = false, object? signedLoops = null)
        {
            try
            {
                using GgufWriter writer = new(Path);
                writer.SetMetadata("general.architecture", "nanbeige");
                writer.SetMetadata("nanbeige.num_loops", signedLoops ?? (uint)loops);
                writer.SetMetadata("nanbeige.skip_loop_final_norm", skipNorm);
                writer.SetMetadata("nanbeige.block_count", 2u);
                writer.SetMetadata("nanbeige.embedding_length", 256u);
                writer.SetMetadata("nanbeige.feed_forward_length", 512u);
                writer.SetMetadata("nanbeige.vocab_size", signedLoops is null ? (object)512u : 512);
                writer.SetMetadata("nanbeige.attention.head_count", 8u);
                writer.SetMetadata("nanbeige.attention.head_count_kv", 2u);
                writer.SetMetadata("nanbeige.attention.key_length", 64u);
                writer.SetMetadata("nanbeige.attention.value_length", 64u);
                writer.SetMetadata("nanbeige.rope.dimension_count", 64u);
                void Add(string name, DType type, params long[] shape)
                {
                    TensorShape dims = new(shape);
                    writer.AddTensor(name, dims, type, () => new Tensor(dims, type));
                }
                if (rankFour) Add("token_embd.weight", DType.F32, 1, 1, 512, 256);
                else Add("token_embd.weight", DType.Q8_0, 512, 256);
                Add("output.weight", mixed ? DType.Q6_K : DType.Q8_0, 512, 256);
                Add("output_norm.weight", DType.F32, 256);
                for (int i = 0; i < 2; i++)
                {
                    string prefix = $"blk.{i}.";
                    DType projection = mixed ? DType.Q4_K : DType.Q8_0;
                    Add(prefix + "attn_norm.weight", DType.F32, 256);
                    Add(prefix + "ffn_norm.weight", DType.F32, 256);
                    Add(prefix + "attn_q.weight", projection, 512, 256);
                    Add(prefix + "attn_k.weight", projection, 128, 256);
                    Add(prefix + "attn_v.weight", projection, 128, 256);
                    Add(prefix + "attn_output.weight", projection, 256, 512);
                    Add(prefix + "ffn_gate.weight", projection, 512, 256);
                    Add(prefix + "ffn_up.weight", projection, 512, 256);
                    Add(prefix + "ffn_down.weight", mixed ? DType.Q5_K : DType.Q8_0, 256, 512);
                }
                writer.Flush();
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            File.Delete(Path);
            Directory.Delete(System.IO.Path.GetDirectoryName(Path)!);
        }
    }
}
