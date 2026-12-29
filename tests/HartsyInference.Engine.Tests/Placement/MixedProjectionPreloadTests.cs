using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Compares header forecasts with the actual sets of tensors handed to device preload.</summary>
public sealed class MixedProjectionPreloadTests
{
    [Theory]
    [InlineData("phi3", true, false, true)]
    [InlineData("glm4", false, false, true)]
    [InlineData("gpt2", true, true, false)]
    [InlineData("bloom", true, true, false)]
    [InlineData("gptneox", true, true, false)]
    public void CheckpointStacksCountOnlyTheCopiesPreloadedAfterFusion(string architecture, bool qkv, bool bias, bool gateUp)
    {
        string path = Path.Combine(Path.GetTempPath(), $"hartsy-stacks-{Guid.NewGuid():N}.gguf");
        try
        {
            int upRows = gateUp ? 64 : 32;
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", architecture);
                writer.SetMetadata($"{architecture}.block_count", 1u);
                writer.SetMetadata($"{architecture}.embedding_length", 32u);
                writer.SetMetadata($"{architecture}.attention.head_count", 4u);
                writer.SetMetadata($"{architecture}.feed_forward_length", 32u);
                void Add(string key, DType type, TensorShape shape) =>
                    writer.AddTensor("blk.0." + key, shape, type, () => new Tensor(shape, type));
                if (qkv) Add("attn_qkv.weight", DType.Q8_0, new TensorShape(96, 32));
                if (bias) Add("attn_qkv.bias", DType.F32, new TensorShape(96));
                Add("ffn_up.weight", DType.Q8_0, new TensorShape(upRows, 32));
                writer.Flush();
            }
            long attention = qkv ? DType.Q8_0.ComputeByteCount(96 * 32) : 0;
            long up = DType.Q8_0.ComputeByteCount(upRows * 32);
            long required = attention + up + (bias ? 2 * 96 * sizeof(float) : 0);
            foreach (bool redundant in new[] { false, true })
            {
                TextPlacementDemand demand = TextPlacementDemandReader.FromGguf(path, 64, redundant, kvF16: false);
                Assert.Equal(required, Assert.Single(demand.LayerBytes!));
                Assert.Equal(required + (redundant ? attention + (gateUp ? up : 0) : 0), demand.DenseBytes);
                Assert.Equal(((qkv ? 96 : 0) + upRows) * 32 * sizeof(ushort), demand.WeightCasts!.Total);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void PreloadOwnsEveryPrefillProjectionOnce(bool mixed, bool redundant)
    {
        string path = Path.Combine(Path.GetTempPath(), $"hartsy-qk-{Guid.NewGuid():N}.gguf");
        Dictionary<string, Tensor> weights = [];
        HashSet<Tensor> owned = new(ReferenceEqualityComparer.Instance);
        try
        {
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", "llama");
                writer.SetMetadata("llama.block_count", 1u);
                writer.SetMetadata("llama.embedding_length", 32u);
                writer.SetMetadata("llama.attention.head_count", 4u);
                writer.SetMetadata("llama.attention.head_count_kv", 2u);
                void Add(string gguf, string key, DType type, params long[] dims)
                {
                    Tensor tensor = new(new TensorShape(dims), type);
                    owned.Add(tensor);
                    writer.AddTensor(gguf, tensor);
                    weights.Add("model." + key, tensor);
                }
                Add("token_embd.weight", "embed_tokens.weight", DType.F32, 16, 32);
                Add("output_norm.weight", "norm.weight", DType.F32, 32);
                Add("blk.0.attn_norm.weight", "layers.0.input_layernorm.weight", DType.F32, 32);
                Add("blk.0.ffn_norm.weight", "layers.0.post_attention_layernorm.weight", DType.F32, 32);
                foreach (string projection in new[] { "q", "k", "v" })
                {
                    int rows = projection == "q" ? 32 : 16;
                    string gguf = $"blk.0.attn_{projection}", key = $"layers.0.self_attn.{projection}_proj";
                    Add(gguf + ".weight", key + ".weight", mixed && projection == "v" ? DType.Q4_0 : DType.Q8_0, rows, 32);
                    Add(gguf + ".bias", key + ".bias", DType.F32, rows);
                }
                Add("blk.0.attn_output.weight", "layers.0.self_attn.o_proj.weight", DType.F32, 32, 32);
                foreach (string projection in new[] { "gate", "up", "down" })
                {
                    DType type = mixed && projection == "up" ? DType.F16 : DType.F32;
                    Add($"blk.0.ffn_{projection}.weight", $"layers.0.mlp.{projection}_proj.weight", type, 32, 32);
                    Add($"blk.0.ffn_{projection}.bias", $"layers.0.mlp.{projection}_proj.bias", DType.F32, 32);
                }
                writer.Flush();
            }

            using GenericTransformer model = new(new TransformerConfig
            {
                HiddenSize = 32, NumLayers = 1, NumHeads = 4, NumKvHeads = 2, HeadDim = 8,
                IntermediateSize = 32, VocabSize = 16, MaxPositionEmbeddings = 64, AttentionBias = true, FfnBias = true,
            });
            model.LoadWeights(weights, "model");
            owned.UnionWith(model.EnumerateWeights());
            TextPlacementDemand demand = TextPlacementDemandReader.FromGguf(path, 64, redundant, kvF16: false);
            Tensor[] single = [.. model.EnumerateWeightGroups(redundant).SelectMany(static group => group)];
            Tensor[] stage = [.. model.EnumerateStageWeightGroups(0, 1, true, false).SelectMany(static group => group)];
            Assert.Equal(single.Sum(Bytes), demand.DenseBytes);
            Assert.Equal(stage.Sum(Bytes), Assert.Single(demand.LayerBytes!));
            Assert.Equal(64 * 32 * sizeof(ushort), demand.WeightCasts!.Total);
            (List<Tensor> discardable, long bytes) = TextService.ResidentProjectionSplits(model.EnumerateWeights, Bytes);
            Assert.Equal(mixed ? 0 : 5, discardable.Count);
            Assert.Equal(single.Sum(Bytes) - model.EnumerateWeights(false).Sum(Bytes), redundant ? bytes : 0);
            Assert.DoesNotContain(discardable, t => stage.Contains(t));
            if (!mixed)
            {
                Tensor absent = weights["model.layers.0.mlp.up_proj.weight"];
                Tensor cast = weights["model.layers.0.mlp.gate_proj.weight"];
                (List<Tensor> resident, long actual) = TextService.ResidentProjectionSplits(model.EnumerateWeights,
                    t => t == absent ? -1 : t == cast ? Bytes(t) + 1 : Bytes(t));
                Assert.Equal(3, resident.Count);
                Assert.Equal(bytes - Bytes(absent) - Bytes(cast), actual);
            }
            if (mixed)
            {
                foreach (string projection in new[] { "q", "k", "v" })
                {
                    Tensor original = weights[$"model.layers.0.self_attn.{projection}_proj.weight"];
                    Assert.Single(stage, t => ReferenceEquals(t, original));
                    Assert.Single(single, t => ReferenceEquals(t, original));
                }
                if (EngineKnobs.QkFusion.Value)
                    Assert.Single(stage, t => t.DType == DType.Q8_0 && t.ElementCount == 48 * 32);
            }
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
            File.Delete(path);
        }
        static long Bytes(Tensor tensor) => tensor.DType.ComputeByteCount(tensor.ElementCount);
    }
}
