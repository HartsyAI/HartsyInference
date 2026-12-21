using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The shared zeroing of encoder rows at padding positions (diffusers <c>prompt_embeds * mask</c>).</summary>
public sealed class EncoderPaddingRowsTests
{
    [Fact]
    public void Zero_ClearsMaskedRows_InEveryBatchItem_AndKeepsTheRest()
    {
        using Tensor states = new(new TensorShape(2, 4, 3), DType.F32);
        Span<float> data = states.AsSpan<float>();
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = i + 1;
        }

        EncoderPaddingRows.Zero(states, [1, 1, 0, 0]);

        float[] expected = new float[24];
        for (int b = 0; b < 2; b++)
        {
            for (int i = 0; i < 6; i++)
            {
                expected[b * 12 + i] = b * 12 + i + 1;
            }
        }
        Assert.Equal(expected, states.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void Zero_MasksInTheMiddleToo_AndRejectsAMaskOfTheWrongLength()
    {
        using Tensor states = new(new TensorShape(1, 3, 2), DType.F32);
        states.AsSpan<float>().Fill(5f);

        EncoderPaddingRows.Zero(states, [1, 0, 1]);

        Assert.Equal([5f, 5f, 0f, 0f, 5f, 5f], states.AsReadOnlySpan<float>().ToArray());
        Assert.Throws<ArgumentException>(() => EncoderPaddingRows.Zero(states, [1, 0]));
    }
}
