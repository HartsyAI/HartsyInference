using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

public sealed class GroovaMusicProducerTests
{
    [Fact]
    public void BudgetRoundsUpToFourFramesAndIncludesPrompt()
    {
        Assert.Equal(1, GroovaMusicProducer.PatchCount(8999, 0.16));
        Assert.Equal(2, GroovaMusicProducer.PatchCount(8998, 0.161));
        Assert.Throws<ArgumentOutOfRangeException>(() => GroovaMusicProducer.PatchCount(8999, 0.161));
        Assert.Throws<ArgumentOutOfRangeException>(() => GroovaMusicProducer.PatchCount(1, double.NaN));
    }

    [Fact]
    public void TwoPatchesUseBothTransformersAndResetAfterCancellation()
    {
        using CpuBackend cpu = new();
        Dictionary<string, Tensor> weights = [];
        try
        {
            GroovaMusicAcousticsTests.AddWeights(weights);
            AddLanguageWeights(weights);
            TransformerConfig config = new()
            {
                HiddenSize = 32, NumHeads = 4, NumKvHeads = 2, HeadDim = 8, IntermediateSize = 64,
                NumLayers = 1, VocabSize = 16, AttentionBias = true,
            };
            using GroovaMusicProducer model = new(weights, new float[64], Enumerable.Repeat(1f, 64).ToArray(), config, 1);
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                model.Generate(cpu, [1, 2, 3], 0.32, 1, 1.5f, 42, null, default));
            using CancellationTokenSource cts = new();
            Assert.ThrowsAny<OperationCanceledException>(() =>
                model.Generate(cpu, [1, 2, 3], 0.32, 4, 1.5f, 42, (_, _) => cts.Cancel(), cts.Token));
            List<(int, int)> progress = [];
            using Tensor first = model.Generate(cpu, [1, 2, 3], 0.32, 4, 1.5f, 42, (i, n) => progress.Add((i, n)), default);
            using Tensor replay = model.Generate(cpu, [1, 2, 3], 0.32, 4, 1.5f, 42, null, default);
            using Tensor changed = model.Generate(cpu, [1, 4, 3], 0.32, 4, 1.5f, 42, null, default);
            Assert.Equal([(1, 2), (2, 2)], progress);
            Assert.Equal(8 * 64, first.ElementCount);
            float[] audio = first.AsReadOnlySpan<float>().ToArray();
            Assert.All(audio, x => Assert.True(float.IsFinite(x)));
            Assert.Equal(audio, replay.AsReadOnlySpan<float>().ToArray());
            Assert.False(audio.AsSpan(256).SequenceEqual(changed.AsReadOnlySpan<float>()[256..]));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static void AddLanguageWeights(Dictionary<string, Tensor> weights)
    {
        Random rng = new(11);
        void Add(string key, TensorShape shape)
        {
            Tensor tensor = weights[key] = new Tensor(shape, DType.F32);
            foreach (ref float value in tensor.AsSpan<float>())
            {
                value = key.EndsWith("norm.weight", StringComparison.Ordinal) ? 1 : (rng.NextSingle() - 0.5f) / 3;
            }
        }

        Add("base_lm._model.embed_tokens.weight", new TensorShape(16, 32));
        Add("fusion_concat_proj.weight", new TensorShape(32, 64));
        Add("fusion_concat_proj.bias", new TensorShape(32));
        foreach (string prefix in new[] { "base_lm._model.", "residual_lm._model." })
        {
            Add(prefix + "norm.weight", new TensorShape(32));
            string layer = prefix + "layers.0.";
            Add(layer + "input_layernorm.weight", new TensorShape(32));
            Add(layer + "post_attention_layernorm.weight", new TensorShape(32));
            foreach (string projection in new[] { "q", "k", "v" })
            {
                int width = projection == "q" ? 32 : 16;
                Add(layer + $"self_attn.{projection}_proj.weight", new TensorShape(width, 32));
                Add(layer + $"self_attn.{projection}_proj.bias", new TensorShape(width));
            }
            Add(layer + "self_attn.o_proj.weight", new TensorShape(32, 32));
            Add(layer + "mlp.gate_proj.weight", new TensorShape(64, 32));
            Add(layer + "mlp.up_proj.weight", new TensorShape(64, 32));
            Add(layer + "mlp.down_proj.weight", new TensorShape(32, 64));
        }
    }
}
