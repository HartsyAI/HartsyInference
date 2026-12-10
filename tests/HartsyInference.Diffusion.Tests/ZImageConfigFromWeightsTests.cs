using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Architecture detection from the converter's key names: the hidden size comes from the fused qkv width.</summary>
public sealed class ZImageConfigFromWeightsTests
{
    [Fact]
    public void HiddenSize_IsReadFromTheFusedQkvWidth()
    {
        // The hidden size is the qkv column count (qkv.Shape[1]), not the row count / 3. The width here is 192 with 3·256 rows,
        // so a row-derived read would give 256 and fail. (A square qkv would hide the difference.)
        Dictionary<string, Tensor> weights = new()
        {
            ["layers.0.attention.qkv.weight"] = ZImageTinyFixture.Fill(new TensorShape(3 * 256, 192), seed: 3, scale: 0.01f),
            ["layers.0.feed_forward.w1.weight"] = ZImageTinyFixture.Fill(new TensorShape(512, 192), seed: 5, scale: 0.01f),
            ["layers.1.attention.qkv.weight"] = ZImageTinyFixture.Fill(new TensorShape(3 * 256, 192), seed: 7, scale: 0.01f),
        };

        ZImageConfig config = ZImageConfig.FromWeights(weights);

        Assert.Equal(192, config.HiddenSize);
        Assert.Equal(1, config.NumHeads);
        Assert.Equal(512, config.FfnDim);
        Assert.Equal(2, config.NumLayers);
    }
}
