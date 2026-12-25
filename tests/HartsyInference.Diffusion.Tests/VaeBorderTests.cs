using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class VaeBorderTests
{
    [Theory]
    [InlineData(1, 1, 18)]
    [InlineData(2, 3, 0)]
    [InlineData(5, 3, 7)]
    [InlineData(32, 48, 18)]
    [InlineData(16, 32, 144)]
    public void WrapsBothAxesWithoutMixingPlanesAndRestoresCenter(int height, int width, int border)
    {
        using Tensor source = new(new TensorShape(2, 3, height, width), DType.F32);
        Span<float> original = source.AsSpan<float>();
        for (int i = 0; i < original.Length; i++) original[i] = i;
        using Tensor wrapped = VaeTiling.WrapBorder(source, border);
        int rows = height + 2 * border, columns = width + 2 * border;
        Assert.Equal(new TensorShape(2, 3, rows, columns), wrapped.Shape);
        ReadOnlySpan<float> pixels = wrapped.AsSpan<float>();
        for (int p = 0; p < 6; p++)
        {
            for (int y = 0; y < rows; y++)
            {
                int sy = ((y - border) % height + height) % height;
                for (int x = 0; x < columns; x++)
                {
                    int sx = ((x - border) % width + width) % width;
                    Assert.Equal(original[(p * height + sy) * width + sx], pixels[(p * rows + y) * columns + x]);
                }
            }
        }
        using Tensor center = VaeTiling.ExtractTile(wrapped, 2, 3, border, border, height, width);
        Assert.True(original.SequenceEqual(center.AsSpan<float>()));
    }
}
