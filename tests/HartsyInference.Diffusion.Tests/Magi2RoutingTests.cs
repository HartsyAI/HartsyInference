using HartsyInference.Diffusion.Models.Magi2;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Normalization must follow the L1 floor even when all selected scores underflow.</summary>
public sealed class Magi2RoutingTests
{
    [Fact]
    public void RowsHaveIndependentDenominatorFloors()
    {
        Span<float> weights = stackalloc float[32];
        weights.Clear();
        weights[8] = 5e-13f;
        weights[16] = 1e-12f;
        weights[24] = 0.75f;
        weights[31] = 0.25f;
        Magi2RoutedHead.Normalize(weights);
        Assert.False(weights[..8].ContainsAnyExcept(0f));
        Assert.Equal(2.58f, weights[8], 5);
        Assert.Equal(5.16f, weights[16], 5);
        Assert.Equal(3.87f, weights[24], 5);
        Assert.Equal(1.29f, weights[31], 5);
    }

    [Fact]
    public void RejectsIncompleteRows() =>
        Assert.Throws<ArgumentException>(() => Magi2RoutedHead.Normalize(new float[9]));
}
