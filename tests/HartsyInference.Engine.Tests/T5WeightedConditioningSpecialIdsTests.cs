using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>A weighted prompt ends and pads with the tokenizer's own ids, as the plain encode does, so a tokenizer whose
/// vocabulary puts them elsewhere (Pile-T5: end 2, padding 1) gets the same layout weighted or not.</summary>
public sealed class T5WeightedConditioningSpecialIdsTests
{
    [Fact]
    public void WeightedTokens_UseTheTokenizersEndAndPaddingIds()
    {
        string path = Path.Combine(Path.GetTempPath(), $"t5-weighted-ids-{Guid.NewGuid():N}.model");
        using (Stream source = EmbeddedTokenizerResources.OpenT5Spiece())
        using (FileStream target = File.Create(path))
        {
            source.CopyTo(target);
        }
        try
        {
            using T5Tokenizer tokenizer = new(path, 24, endId: 2, paddingId: 1);
            (int[] plain, float[]? none) = T5WeightedConditioning.Tokenize(tokenizer, "a red cat");
            (int[] weighted, float[]? weights) = T5WeightedConditioning.Tokenize(tokenizer, "a (red:1.5) cat");

            Assert.Null(none);
            Assert.NotNull(weights);
            Assert.Equal(plain, weighted);
            Assert.Equal(tokenizer.Encode("a red cat"), weighted);
            Assert.Equal(1, weighted[^1]);
            Assert.Contains(2, weighted);
            Assert.Equal(tokenizer.AttentionMask(plain), tokenizer.AttentionMask(weighted));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void WeightedTokens_DefaultTokenizer_KeepT5Ids()
    {
        using T5Tokenizer tokenizer = new(24);
        (int[] weighted, float[]? weights) = T5WeightedConditioning.Tokenize(tokenizer, "a (red:1.5) cat");

        Assert.NotNull(weights);
        Assert.Equal(tokenizer.Encode("a red cat"), weighted);
        Assert.Equal(T5Tokenizer.PadTokenId, weighted[^1]);
        Assert.Equal(T5Tokenizer.CreateAttentionMask(weighted), tokenizer.AttentionMask(weighted));
    }
}
