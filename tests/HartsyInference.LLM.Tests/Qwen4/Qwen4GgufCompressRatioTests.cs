using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The qwen4exp GGUF stores the indexer's compress ratio per layer: 0 on linear-attention layers. The reader must take the ratio
/// from the full-attention layers, and refuse a file whose full-attention layers disagree.</summary>
public sealed class Qwen4GgufCompressRatioTests
{
    [Fact]
    public void FullAttentionLayers_GiveTheRatio_NotTheLinearZero()
    {
        int[] compress = [0, 0, 0, 4, 0, 0, 0, 4];
        bool[] linear = [true, true, true, false, true, true, true, false];
        Assert.Equal(4, Qwen4GgufConfig.CompressRatio(compress, linear));
    }

    [Fact]
    public void NoArray_UsesTheConfigDefault()
    {
        Assert.Equal(4, Qwen4GgufConfig.CompressRatio([], [true, false]));
    }

    [Fact]
    public void FullAttentionLayersDisagree_AreRefused()
    {
        int[] compress = [0, 4, 0, 8];
        bool[] linear = [true, false, true, false];
        Assert.Throws<InvalidDataException>(() => Qwen4GgufConfig.CompressRatio(compress, linear));
    }

    [Fact]
    public void ZeroRatioOnAFullAttentionLayer_IsRefused()
    {
        int[] compress = [0, 0];
        bool[] linear = [true, false];
        Assert.Throws<InvalidDataException>(() => Qwen4GgufConfig.CompressRatio(compress, linear));
    }
}
