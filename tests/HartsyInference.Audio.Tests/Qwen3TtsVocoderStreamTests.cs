using HartsyInference.Audio.Models.QwenTts;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed unsafe class Qwen3TtsVocoderStreamTests
{
    [Fact]
    public void FramesMatchOneShotAcrossTheAttentionWindow()
    {
        Qwen3TtsVocoderConfig cfg = new()
        {
            SemanticCodebookDim = 2, AcousticCodebookDim = 2, AcousticCodebooks = 1, LatentDim = 2,
            PreConvKernel = 3, ConvNeXtDim = 4, TransformerDim = 4, TransformerLayers = 2,
            TransformerHeads = 1, TransformerHeadDim = 4, TransformerFfnDim = 6, SlidingWindow = 2,
            ConvNeXtUpsampleRates = [2], DecoderInChannels = 4, UpsampleRates = [2],
            ResidualDilations = [1, 3], ResidualKernel = 3, DecoderInKernel = 3, OutKernel = 3,
        };
        Dictionary<string, Tensor> weights = MakeWeights();
        try
        {
            using Qwen3TtsVocoder vocoder = new(cfg);
            vocoder.LoadWeights(weights);
            IBackend backend = new CpuBackend();
            int[,] grid = { { 1, 3, 2, 0, 1, 2, 3 }, { 2, 1, 0, 3, 1, 2, 0 } };
            KnobProfile outer = KnobProfile.Create("outer").With(EngineKnobs.AudioConvExact, false);
            using IDisposable scope = KnobProfileScope.Push(outer);
            float[] full = vocoder.Decode(backend, grid);
            Assert.Same(outer, KnobProfileScope.Current);
            Assert.False(EngineKnobs.AudioConvExact.Value);
            using Qwen3TtsVocoderStreamState state = vocoder.CreateStreamState();
            List<float> streamed = [];
            List<float> independent = [];
            for (int i = 0; i < grid.GetLength(1); i++)
            {
                int[,] frame = { { grid[0, i] }, { grid[1, i] } };
                streamed.AddRange(vocoder.DecodeStreaming(backend, frame, state));
                Assert.Same(outer, KnobProfileScope.Current);
                independent.AddRange(vocoder.Decode(backend, frame));
            }
            Assert.Equal(full.Length, streamed.Count);
            Assert.True(full.Zip(independent, (a, b) => MathF.Abs(a - b)).Max() > 1e-4f, "The fixture must detect discarded history.");
            for (int i = 0; i < full.Length; i++)
                Assert.True(MathF.Abs(full[i] - streamed[i]) < 1e-4f, $"Sample {i}: {full[i]} vs {streamed[i]}");
            Assert.Throws<ArgumentException>(() => vocoder.DecodeStreaming(backend, grid, state));
            using Qwen3TtsVocoder other = new(cfg);
            Assert.Throws<ArgumentException>(() => other.DecodeStreaming(backend, new int[,] { { 1 }, { 2 } }, state));
            vocoder.Dispose();
            Assert.Throws<ObjectDisposedException>(() => vocoder.CreateStreamState());
            Assert.Throws<ObjectDisposedException>(() => vocoder.DecodeStreaming(backend, new int[,] { { 1 }, { 2 } }, state));
        }
        finally
        {
            foreach (Tensor weight in weights.Values) weight.Dispose();
        }
    }

    private static Dictionary<string, Tensor> MakeWeights()
    {
        Dictionary<string, Tensor> weights = [];
        Random random = new(42);
        void Add(string name, params long[] shape)
        {
            Tensor tensor = new(new TensorShape(shape), DType.F32);
            float* data = (float*)tensor.DataPointer;
            for (int i = 0; i < tensor.ElementCount; i++) data[i] = (float)(random.NextDouble() - 0.5) * 0.8f;
            weights.Add("decoder." + name, tensor);
        }
        void Codebook(string group)
        {
            string p = $"quantizer.{group}.vq.layers.0._codebook";
            Add(p + ".embedding_sum", 4, 2);
            Add(p + ".cluster_usage", 4);
            float* usage = (float*)weights["decoder." + p + ".cluster_usage"].DataPointer;
            for (int i = 0; i < 4; i++) usage[i] = 1;
            Add($"quantizer.{group}.output_proj.weight", 2, 2, 1);
        }
        Codebook("rvq_first"); Codebook("rvq_rest");
        Add("pre_conv.conv.weight", 4, 2, 3); Add("pre_conv.conv.bias", 4);
        Add("pre_transformer.input_proj.weight", 4, 4); Add("pre_transformer.output_proj.weight", 4, 4);
        Add("pre_transformer.norm.weight", 4);
        for (int i = 0; i < 2; i++)
        {
            string p = $"pre_transformer.layers.{i}.";
            Add(p + "input_layernorm.weight", 4); Add(p + "post_attention_layernorm.weight", 4);
            foreach (string name in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
            {
                Add(p + $"self_attn.{name}.weight", 4, 4); Add(p + $"self_attn.{name}.bias", 4);
            }
            Add(p + "mlp.gate_proj.weight", 6, 4); Add(p + "mlp.up_proj.weight", 6, 4);
            Add(p + "mlp.down_proj.weight", 4, 6); Add(p + "self_attn_layer_scale.scale", 4); Add(p + "mlp_layer_scale.scale", 4);
        }
        Add("upsample.0.0.conv.weight", 4, 4, 2); Add("upsample.0.0.conv.bias", 4);
        Add("upsample.0.1.dwconv.conv.weight", 4, 1, 3); Add("upsample.0.1.dwconv.conv.bias", 4);
        Add("upsample.0.1.norm.weight", 4); Add("upsample.0.1.norm.bias", 4);
        Add("upsample.0.1.pwconv1.weight", 6, 4); Add("upsample.0.1.pwconv1.bias", 6);
        Add("upsample.0.1.pwconv2.weight", 4, 6); Add("upsample.0.1.pwconv2.bias", 4); Add("upsample.0.1.gamma", 4);
        Add("decoder.0.conv.weight", 4, 4, 3); Add("decoder.0.conv.bias", 4);
        Add("decoder.1.block.0.alpha", 4); Add("decoder.1.block.0.beta", 4);
        Add("decoder.1.block.1.conv.weight", 4, 2, 4); Add("decoder.1.block.1.conv.bias", 2);
        for (int i = 2; i < 4; i++)
        {
            string p = $"decoder.1.block.{i}.";
            Add(p + "act1.alpha", 2); Add(p + "act1.beta", 2);
            Add(p + "conv1.conv.weight", 2, 2, 3); Add(p + "conv1.conv.bias", 2);
            Add(p + "act2.alpha", 2); Add(p + "act2.beta", 2);
            Add(p + "conv2.conv.weight", 2, 2, 1); Add(p + "conv2.conv.bias", 2);
        }
        Add("decoder.2.alpha", 2); Add("decoder.2.beta", 2);
        Add("decoder.3.conv.weight", 1, 2, 3); Add("decoder.3.conv.bias", 1);
        return weights;
    }
}
