using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>Wan's padding-row zeroing moved to the shared <see cref="EncoderPaddingRows"/>, fed the attention mask
/// <c>EncodeUmT5PromptBatch</c> already builds. Pinned bit for bit against the removed Wan loop, which zeroed every row
/// from the first pad id 0 on, over real umT5 token sets.</summary>
public sealed class WanPaddingRowsSharedOwnerTests
{
    [Theory]
    [InlineData("")]
    [InlineData("a cat sitting on a windowsill at sunset, cinematic lighting")]
    [InlineData("\u4e00\u53ea\u732b\u5750\u5728\u7a97\u53f0\u4e0a\uff0c\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd")]
    [InlineData("a flamingo \U0001f9a9 at dawn, \u16a0\u16c7\u16bb runes")]
    public void SharedZeroing_IsBitEqualToTheRemovedWanLoop(string prompt)
    {
        const int width = 16;
        using T5Tokenizer tokenizer = T5Tokenizer.CreateUmt5(512);
        int[] tokens = tokenizer.Encode(prompt);
        using Tensor shared = Filled(tokens.Length, width);
        using Tensor removed = Filled(tokens.Length, width);

        EncoderPaddingRows.Zero(shared, T5Tokenizer.CreateAttentionMask(tokens));
        RemovedWanLoop(removed, tokens, width);

        Assert.Equal(removed.AsReadOnlySpan<float>().ToArray(), shared.AsReadOnlySpan<float>().ToArray());
    }

    private static Tensor Filled(int rows, int width)
    {
        Tensor tensor = new(new TensorShape(1, rows, width), DType.F32);
        Span<float> data = tensor.AsSpan<float>();
        Random random = new(7);
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (float)(random.NextDouble() * 2 - 1);
        }
        return tensor;
    }

    // VideoRecipeUtils.ZeroPaddedRows as it was before the move.
    private static void RemovedWanLoop(Tensor embeds, int[] tokens, int dim)
    {
        int realLen = 0;
        while (realLen < tokens.Length && tokens[realLen] != 0)
        {
            realLen++;
        }
        int rows = (int)(embeds.Shape.ElementCount / dim);
        if (realLen >= rows)
        {
            return;
        }
        embeds.AsSpan<float>().Slice(realLen * dim, (rows - realLen) * dim).Clear();
    }
}
