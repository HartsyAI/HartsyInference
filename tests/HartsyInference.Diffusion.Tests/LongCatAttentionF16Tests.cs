using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The F16 permission of the LongCat DiT: off by default on a transformer built directly (the tiny parity tests), and when granted it reaches every
/// block's self-attention call only; the text cross-attention keeps the exact F32 call.</summary>
public sealed class LongCatAttentionF16Tests
{
    [Fact]
    public void ADirectlyBuiltTransformerKeepsTheExactAttention()
    {
        using LongCatTransformer dit = new(LongCatTestData.Tiny);
        Dictionary<string, Tensor> weights = LongCatTestData.Weights(LongCatTestData.Tiny, seed: 5);
        try
        {
            dit.LoadWeights(weights);
            Assert.False(dit.AllowF16Attention);
            for (int i = 0; i < dit.BlockCount; i++)
            {
                (AttentionLayerConfig? self, AttentionLayerConfig? cross) = ((Models.Denoisers.DiTBlocks.LongCatBlock)dit.GetBlock(i)).AttentionConfigs;
                Assert.False(self!.AllowF16);
                Assert.False(cross!.AllowF16);
            }
        }
        finally
        {
            foreach (Tensor t in weights.Values) t.Dispose();
        }
    }

    [Fact]
    public void TheGrantReachesTheSelfAttentionOnly()
    {
        using LongCatTransformer dit = new(LongCatTestData.Tiny) { AllowF16Attention = true };
        Dictionary<string, Tensor> weights = LongCatTestData.Weights(LongCatTestData.Tiny, seed: 5);
        try
        {
            dit.LoadWeights(weights);
            Assert.True(dit.AllowF16Attention);
            for (int i = 0; i < dit.BlockCount; i++)
            {
                (AttentionLayerConfig? self, AttentionLayerConfig? cross) = ((Models.Denoisers.DiTBlocks.LongCatBlock)dit.GetBlock(i)).AttentionConfigs;
                Assert.True(self!.AllowF16);
                Assert.True(self.Numerics.LegacyAssertedBounded);
                Assert.False(cross!.AllowF16);
                Assert.False(cross.Numerics.LegacyAssertedBounded);
            }
        }
        finally
        {
            foreach (Tensor t in weights.Values) t.Dispose();
        }
    }
}
