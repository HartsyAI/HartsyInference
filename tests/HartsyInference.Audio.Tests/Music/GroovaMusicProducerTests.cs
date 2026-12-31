using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

[CollectionDefinition(nameof(GroovaMusicProducerTests), DisableParallelization = true)]
public sealed class GroovaMusicCounters;

[Collection(nameof(GroovaMusicProducerTests))]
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
            using GroovaMusicProducer model = CreateProducer(weights);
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

    [Fact]
    public void PackedDecoderReusesHalfWeightsAndMatchesSeparateProjections()
    {
        const string decoder = "feat_decoder.estimator.decoder";
        const string layer = decoder + ".layers.0.";
        using CpuBackend cpu = new();
        Dictionary<string, Tensor> weights = [];
        try
        {
            using GroovaMusicProducer model = CreateProducer(weights);
            IReadOnlyDictionary<string, Tensor> packed = model.DecoderWeights(true);
            Assert.Same(packed, model.DecoderWeights(true));
            Assert.Same(weights, model.DecoderWeights(false));
            Assert.Same(weights[decoder + ".norm.weight"], packed[decoder + ".norm.weight"]);
            Assert.Equal(DType.F16, packed[layer + "self_attn.qkv_proj.weight"].DType);
            Assert.Equal(DType.F16, packed[layer + "mlp.gate_up_proj.weight"].DType);
            Assert.DoesNotContain(layer + "self_attn.q_proj.weight", packed.Keys);
            Assert.DoesNotContain(layer + "mlp.up_proj.weight", packed.Keys);

            // Fixture weights are multiples of 1/128, exactly representable in F16.
            using GroovaMusicStack separate = new(weights, decoder, 16, 23);
            using GroovaMusicStack fused = new(packed, decoder, 16, 23);
            using Tensor reference = new(new TensorShape(46, 32), DType.F32);
            using Tensor actual = new(reference.Shape, DType.F32);
            using Tensor mask = new(new TensorShape(23, 23), DType.F32);
            GroovaMusicAcoustics.WriteMask(mask.AsSpan<float>());
            Span<float> rows = reference.AsSpan<float>();
            for (int i = 0; i < rows.Length; i++) rows[i] = (i % 37 - 18) / 32f;
            rows.CopyTo(actual.AsSpan<float>());
            separate.Forward(cpu, reference, 23, mask, default);
            fused.Forward(cpu, actual, 23, mask, default);
            ReadOnlySpan<float> result = actual.AsReadOnlySpan<float>();
            for (int i = 0; i < result.Length; i++) Assert.InRange(MathF.Abs(rows[i] - result[i]), 0, 1e-4f);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static GroovaMusicProducer CreateProducer(Dictionary<string, Tensor> weights)
    {
        GroovaMusicAcousticsTests.AddWeights(weights);
        AddLanguageWeights(weights);
        return LoadProducer(weights);
    }

    [Fact]
    public void BothStacksReleaseOwnedCastsOnDisposalAndPartialLoadFailure()
    {
        Dictionary<string, Tensor> weights = [];
        try
        {
            AddLanguageWeights(weights);
            foreach (string key in new[] { "base_lm._model.embed_tokens.weight", "residual_lm._model.norm.weight" })
            {
                using Tensor original = weights[key];
                weights[key] = original.CastTo(DType.F16);
            }
            GC.Collect();
            GC.WaitForPendingFinalizers();
            long before = NativeBuffer.LiveBytes;
            using (GroovaMusicProducer model = LoadProducer(weights))
            {
                Assert.True(NativeBuffer.LiveBytes > before);
            }
            Assert.Equal(before, NativeBuffer.LiveBytes);
            const string last = "residual_lm._model.layers.0.mlp.down_proj.weight";
            using Tensor removed = weights[last];
            weights.Remove(last);
            Assert.Throws<KeyNotFoundException>(() => LoadProducer(weights));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            Assert.Equal(512, weights["base_lm._model.embed_tokens.weight"].AsReadOnlySpan<Half>().Length);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static GroovaMusicProducer LoadProducer(Dictionary<string, Tensor> weights)
    {
        TransformerConfig config = new()
        {
            HiddenSize = 32, NumHeads = 4, NumKvHeads = 2, HeadDim = 8, IntermediateSize = 64,
            NumLayers = 1, VocabSize = 16, AttentionBias = true,
        };
        return new(weights, new float[64], Enumerable.Repeat(1f, 64).ToArray(), config, 1);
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
