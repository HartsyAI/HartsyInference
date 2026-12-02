using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Qwen3-VL vision tower keeps its FP8 matrices off the native fp8 GEMM, like the language model its tokens are spliced
/// into: an FP8 file reaches it through MiniMax-H3, MOSS-VL and MOSS-Image.</summary>
public sealed class Qwen3VlVisionNativeFp8MarkTests
{
    private static readonly Qwen3VlVisionConfig Tiny = new()
    {
        Depth = 1,
        HiddenSize = 16,
        NumHeads = 2,
        IntermediateSize = 32,
        InChannels = 3,
        PatchSize = 2,
        SpatialMergeSize = 2,
        TemporalPatchSize = 1,
        OutHiddenSize = 16,
        NumPositionEmbeddings = 4,
        DeepstackVisualIndexes = [],
    };

    [Fact]
    public void LoadWeightsMarksEveryFp8Matrix()
    {
        List<Tensor> owned = [];
        try
        {
            Dictionary<string, Tensor> weights = Checkpoint(owned);
            Assert.All(weights.Values, weight => Assert.False(weight.SkipNativeFp8Gemm));

            using Qwen3VlVisionEncoder encoder = new(Tiny);
            encoder.LoadWeights(weights);

            Tensor[] fp8 = encoder.EnumerateWeights().Where(weight => weight.DType.IsFp8).ToArray();
            Assert.Equal(6, fp8.Length); // qkv, proj, fc1 and fc2 of the block, and the merger's two
            Assert.All(fp8, weight => Assert.True(weight.SkipNativeFp8Gemm, $"an FP8 matrix of shape {weight.Shape} is not marked"));
            // A vision tower runs once per image and is not the text encoder re-uploaded per prompt: no host copy.
            Assert.All(encoder.EnumerateWeights(), weight => Assert.False(weight.RetainHostCopy));
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }

    /// <summary>A tiny vision checkpoint whose six matrices are FP8 with a per-tensor scale; everything else is F32.</summary>
    private static Dictionary<string, Tensor> Checkpoint(List<Tensor> owned)
    {
        Random random = new(5);
        int h = Tiny.HiddenSize, i = Tiny.IntermediateSize, merged = h * Tiny.SpatialMergeSize * Tiny.SpatialMergeSize;
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal);
        void Dense(string key, params long[] dims)
        {
            Tensor t = new(new TensorShape(dims), DType.F32);
            foreach (ref float value in t.AsSpan<float>())
                value = (float)(random.NextDouble() * 0.5 - 0.25);
            w[key] = t;
            owned.Add(t);
        }
        void Fp8(string key, int rows, int cols)
        {
            Dense(key, rows, cols);
            Tensor packed = CheckpointConvertUtils.QuantizeF32ToFp8Scaled(w[key]);
            w[key] = packed;
            owned.Add(packed);
        }

        Dense("patch_embed.proj.weight", h, Tiny.InChannels, 1, Tiny.PatchSize, Tiny.PatchSize);
        Dense("patch_embed.proj.bias", h);
        Dense("pos_embed.weight", Tiny.NumPositionEmbeddings, h);
        Dense("blocks.0.norm1.weight", h);
        Dense("blocks.0.norm1.bias", h);
        Dense("blocks.0.norm2.weight", h);
        Dense("blocks.0.norm2.bias", h);
        Fp8("blocks.0.attn.qkv.weight", 3 * h, h);
        Dense("blocks.0.attn.qkv.bias", 3 * h);
        Fp8("blocks.0.attn.proj.weight", h, h);
        Dense("blocks.0.attn.proj.bias", h);
        Fp8("blocks.0.mlp.linear_fc1.weight", i, h);
        Dense("blocks.0.mlp.linear_fc1.bias", i);
        Fp8("blocks.0.mlp.linear_fc2.weight", h, i);
        Dense("blocks.0.mlp.linear_fc2.bias", h);
        Dense("merger.norm.weight", h);
        Dense("merger.norm.bias", h);
        Fp8("merger.linear_fc1.weight", merged, merged);
        Dense("merger.linear_fc1.bias", merged);
        Fp8("merger.linear_fc2.weight", Tiny.OutHiddenSize, merged);
        Dense("merger.linear_fc2.bias", Tiny.OutHiddenSize);
        return w;
    }
}
