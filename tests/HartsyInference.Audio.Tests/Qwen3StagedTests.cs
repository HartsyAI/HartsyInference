using HartsyInference.Audio.Models.LanguageModels.Qwen3;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>Tests the audio Qwen3 wrapper's staged decode and stage weight ownership.</summary>
public sealed class Qwen3StagedTests
{
    [Fact]
    public void StagedPrefillAndDecodeMatchSingleBackendAndWeightsTile()
    {
        Qwen3Config config = new()
        {
            HiddenSize = 16, NumHiddenLayers = 4, NumAttentionHeads = 4, NumKeyValueHeads = 2,
            HeadDim = 4, IntermediateSize = 32, MaxPositionEmbeddings = 64,
        };
        Dictionary<string, Tensor> weights = CreateWeights(config);
        try
        {
            using CpuBackend first = new();
            using CpuBackend second = new();
            using Qwen3Model model = new(config);
            model.LoadWeightsHeadless(weights, "model");
            LlmPlacement placement = new([new LlmStage(first, 0, 2), new LlmStage(second, 2, 4)]);
            HashSet<Tensor> firstWeights = model.EnumerateStageWeights(0, 2, true, false).ToHashSet();
            HashSet<Tensor> secondWeights = model.EnumerateStageWeights(2, 4, false, true).ToHashSet();
            Assert.Empty(firstWeights.Intersect(secondWeights));
            Assert.True(firstWeights.Union(secondWeights).ToHashSet().SetEquals(model.EnumerateWeights()));

            using IKvCache singleCache = model.CreateDecodeCache(16);
            using IKvCache stagedCache = model.CreateDecodeCache(16);
            int position = 0;
            foreach (int steps in new[] { 4, 1, 1 })
            {
                using Tensor embeds = new(new TensorShape(1, steps, config.HiddenSize), DType.F32);
                Span<float> values = embeds.AsSpan<float>();
                for (int i = 0; i < values.Length; i++) values[i] = (i % 11 - 5) * 0.03f;
                using Tensor expected = model.ForwardEmbeds(first, embeds, steps, position, singleCache);
                using Tensor actual = model.ForwardEmbedsStaged(placement, embeds, steps, position, stagedCache);
                float[] expectedValues = expected.AsReadOnlySpan<float>().ToArray();
                float[] actualValues = actual.AsReadOnlySpan<float>().ToArray();
                Assert.Equal(expectedValues.Length, actualValues.Length);
                for (int i = 0; i < expectedValues.Length; i++) Assert.Equal(expectedValues[i], actualValues[i], 5);
                position += steps;
                Assert.Equal(position, stagedCache.CurrentLength);
                Assert.Equal(singleCache.CurrentLength, stagedCache.CurrentLength);
            }
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static Dictionary<string, Tensor> CreateWeights(Qwen3Config config)
    {
        Dictionary<string, Tensor> weights = new() { ["model.norm.weight"] = Vector(config.HiddenSize) };
        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            string prefix = $"model.layers.{i}";
            weights[$"{prefix}.input_layernorm.weight"] = Vector(config.HiddenSize);
            weights[$"{prefix}.post_attention_layernorm.weight"] = Vector(config.HiddenSize);
            weights[$"{prefix}.self_attn.q_norm.weight"] = Vector(config.HeadDim);
            weights[$"{prefix}.self_attn.k_norm.weight"] = Vector(config.HeadDim);
            weights[$"{prefix}.self_attn.q_proj.weight"] = Matrix(config.NumAttentionHeads * config.HeadDim, config.HiddenSize);
            weights[$"{prefix}.self_attn.k_proj.weight"] = Matrix(config.NumKeyValueHeads * config.HeadDim, config.HiddenSize);
            weights[$"{prefix}.self_attn.v_proj.weight"] = Matrix(config.NumKeyValueHeads * config.HeadDim, config.HiddenSize);
            weights[$"{prefix}.self_attn.o_proj.weight"] = Matrix(config.HiddenSize, config.NumAttentionHeads * config.HeadDim);
            weights[$"{prefix}.mlp.gate_proj.weight"] = Matrix(config.IntermediateSize, config.HiddenSize);
            weights[$"{prefix}.mlp.up_proj.weight"] = Matrix(config.IntermediateSize, config.HiddenSize);
            weights[$"{prefix}.mlp.down_proj.weight"] = Matrix(config.HiddenSize, config.IntermediateSize);
        }
        return weights;
    }

    private static Tensor Vector(int size)
    {
        Tensor tensor = new(new TensorShape(size), DType.F32);
        tensor.AsSpan<float>().Fill(1);
        return tensor;
    }

    private static Tensor Matrix(int rows, int columns)
    {
        Tensor tensor = new(new TensorShape(rows, columns), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (i % 17 - 8) * 0.01f;
        return tensor;
    }
}
