using HartsyInference.Audio.Layers.Conformer;
using HartsyInference.Audio.Models.Mert2;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Mert2;

/// <summary>MERT-v2's key map onto the shared Conformer layer: every checkpoint tensor is filled with different numbers, the layer is loaded through
/// <see cref="Mert2ConformerLayer"/>, and its output must equal, bit for bit, that of a shared layer wired by hand in this test from the same tensors.
/// A swapped key (an up projection read as a down projection, the first feed-forward's norm read as the second's) changes the output.</summary>
public sealed class Mert2ConformerLayerKeyMapTests
{
    private const int Dim = 32, Heads = 4, Inner = 48, Kernel = 5, Tokens = 9;

    private static readonly Mert2Config Config = new() { Dim = Dim, Heads = Heads, Intermediate = Inner, ConformerConvKernel = Kernel };

    [Fact]
    public void TheKeyMap_WiresEveryRoleToItsOwnTensor()
    {
        Random random = new(21);
        Dictionary<string, Tensor> weights = [];
        Tensor Make(string key, params long[] shape)
        {
            Tensor tensor = new(new TensorShape(shape), DType.F32);
            Span<float> values = tensor.AsSpan<float>();
            bool norm = key.EndsWith("layer_norm.weight", StringComparison.Ordinal) || key.EndsWith("4.1.weight", StringComparison.Ordinal);
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = (norm ? 1f : 0f) + (float)(random.NextDouble() - 0.5) * (norm ? 0.4f : 0.5f);
            }
            weights[key] = tensor;
            return tensor;
        }
        const string P = "encoder.layers.0";
        Tensor T(string key, params long[] shape) => Make($"{P}.{key}", shape);
        Tensor[] ffn1 = [T("ffn1_layer_norm.weight", Dim), T("ffn1_layer_norm.bias", Dim), T("ffn1.w_1.weight", Inner, Dim), T("ffn1.w_1.bias", Inner),
            T("ffn1.w_2.weight", Dim, Inner), T("ffn1.w_2.bias", Dim)];
        Tensor[] ffn2 = [T("ffn2_layer_norm.weight", Dim), T("ffn2_layer_norm.bias", Dim), T("ffn2.w_1.weight", Inner, Dim), T("ffn2.w_1.bias", Inner),
            T("ffn2.w_2.weight", Dim, Inner), T("ffn2.w_2.bias", Dim)];
        Tensor attentionNorm = T("attn_layer_norm.weight", Dim), attentionNormBias = T("attn_layer_norm.bias", Dim);
        Tensor query = T("attn.query_proj.weight", Dim, Dim), queryBias = T("attn.query_proj.bias", Dim);
        Tensor key = T("attn.key_proj.weight", Dim, Dim), keyBias = T("attn.key_proj.bias", Dim);
        Tensor value = T("attn.value_proj.weight", Dim, Dim), valueBias = T("attn.value_proj.bias", Dim);
        Tensor output = T("attn.out_proj.weight", Dim, Dim), outputBias = T("attn.out_proj.bias", Dim);
        Tensor convNorm = T("conv_module.layer_norm.weight", Dim), convNormBias = T("conv_module.layer_norm.bias", Dim);
        Tensor pointwise1 = T("conv_module.conv_block.1.weight", 2 * Dim, Dim, 1);
        Tensor depthwise = T("conv_module.conv_block.3.weight", Dim, 1, Kernel);
        Tensor innerNorm = T("conv_module.conv_block.4.1.weight", Dim), innerNormBias = T("conv_module.conv_block.4.1.bias", Dim);
        Tensor pointwise2 = T("conv_module.conv_block.6.weight", Dim, Dim, 1);
        Tensor finalNorm = T("final_layer_norm.weight", Dim), finalNormBias = T("final_layer_norm.bias", Dim);

        try
        {
            List<Tensor> owned = [];
            Mert2ConformerLayer mapped = new(Config);
            mapped.LoadWeights(weights, P, owned);

            ConformerLayerConfig layerConfig = new()
            {
                Dim = Dim, Heads = Heads, HeadDim = Dim / Heads, Intermediate = Inner, ConvKernel = Kernel,
                Norm = ConformerNormKind.LayerNorm, FeedForward = ConformerFeedForwardKind.Plain, FeedForwardActivation = ConformerActivation.GeluErf,
                ConvNorm = ConformerConvNormKind.LayerNorm, ConvActivation = ConformerActivation.GeluErf, FinalNorm = true,
                NormEps = Config.LayerNormEps, RopeTheta = Config.RopeTheta, AllowF16Attention = true,
            };
            ConformerFeedForwardWeights Ff(Tensor[] t) => new()
            {
                NormWeight = t[0], NormBias = t[1], Up = t[2], UpBias = t[3], Down = t[4], DownBias = t[5],
            };
            ConformerLayer byHand = new(layerConfig, new ConformerLayerWeights
            {
                FeedForward1 = Ff(ffn1), FeedForward2 = Ff(ffn2),
                AttentionNormWeight = attentionNorm, AttentionNormBias = attentionNormBias,
                Query = query, QueryBias = queryBias, Key = key, KeyBias = keyBias, Value = value, ValueBias = valueBias,
                Output = output, OutputBias = outputBias,
                ConvNormWeight = convNorm, ConvNormBias = convNormBias, ConvPointwise1 = pointwise1, ConvDepthwise = depthwise,
                ConvInnerNormWeight = innerNorm, ConvInnerNormBias = innerNormBias, ConvPointwise2 = pointwise2,
                FinalNormWeight = finalNorm, FinalNormBias = finalNormBias,
            });

            using Tensor input = new(new TensorShape(Tokens, Dim), DType.F32);
            Span<float> inputValues = input.AsSpan<float>();
            for (int i = 0; i < inputValues.Length; i++)
            {
                inputValues[i] = (float)(random.NextDouble() - 0.5);
            }
            using ConformerScratch scratch = Mert2ConformerLayer.CreateScratch(Config, Tokens);
            using Tensor viaMap = new(new TensorShape(Tokens, Dim), DType.F32);
            using Tensor viaHand = new(new TensorShape(Tokens, Dim), DType.F32);
            CpuBackend backend = new();
            mapped.Forward(backend, input, viaMap, scratch);
            byHand.Forward(backend, input, viaHand, scratch);
            Assert.True(viaMap.AsReadOnlySpan<float>().SequenceEqual(viaHand.AsReadOnlySpan<float>()));
            Assert.Contains(viaMap.AsReadOnlySpan<float>().ToArray(), v => MathF.Abs(v) > 1e-3f);

            // The test can fail: swapping two feed-forward key roles in the hand-wired layer changes the output.
            ConformerLayer swapped = new(layerConfig, new ConformerLayerWeights
            {
                FeedForward1 = Ff(ffn2), FeedForward2 = Ff(ffn1),
                AttentionNormWeight = attentionNorm, AttentionNormBias = attentionNormBias,
                Query = query, QueryBias = queryBias, Key = key, KeyBias = keyBias, Value = value, ValueBias = valueBias,
                Output = output, OutputBias = outputBias,
                ConvNormWeight = convNorm, ConvNormBias = convNormBias, ConvPointwise1 = pointwise1, ConvDepthwise = depthwise,
                ConvInnerNormWeight = innerNorm, ConvInnerNormBias = innerNormBias, ConvPointwise2 = pointwise2,
                FinalNormWeight = finalNorm, FinalNormBias = finalNormBias,
            });
            using Tensor viaSwapped = new(new TensorShape(Tokens, Dim), DType.F32);
            swapped.Forward(backend, input, viaSwapped, scratch);
            Assert.False(viaMap.AsReadOnlySpan<float>().SequenceEqual(viaSwapped.AsReadOnlySpan<float>()));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values)
            {
                tensor.Dispose();
            }
        }
    }
}
