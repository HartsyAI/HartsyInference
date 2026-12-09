using HartsyInference.LLM.Transformer.Mhc;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The batched gated-residual read (<see cref="GatedResidualHost.ReadRows"/>, products spread across cores) against the
/// one-row read: the same values bit for bit, with and without the write weights.</summary>
public sealed class Qwen4GatedResidualRowsTests
{
    [Theory]
    [InlineData(1, true)]
    [InlineData(5, true)]
    [InlineData(5, false)]
    [InlineData(150, true)]
    public void ReadRows_EqualsReadPerRow_BitForBit(int rows, bool withInject)
    {
        // Wide enough that the vector loop and the scalar tail of the dot product both run.
        const int N = 4, Dim = 37, Rank = 9, D = N * Dim;
        Random rng = new(7);
        float[] x = Fill(rng, rows * D), norm = Fill(rng, D), down = Fill(rng, Rank * D), up = Fill(rng, D * Rank);
        float[] injectWeight = withInject ? Fill(rng, N * D) : [];

        float[] mixed = new float[rows * Dim], inject = new float[withInject ? rows * N : 0];
        GatedResidualHost.ReadRows(x, rows, N, Dim, Rank, 1e-6f, norm, down, up, injectWeight, mixed, inject);

        float[] scratch = new float[GatedResidualHost.ScratchLength(N, Dim, Rank)];
        float[] oneMixed = new float[Dim], oneInject = new float[withInject ? N : 0];
        for (int t = 0; t < rows; t++)
        {
            GatedResidualHost.Read(x.AsSpan(t * D, D), N, Dim, Rank, 1e-6f, norm, down, up, injectWeight, oneMixed, oneInject, scratch);
            Assert.True(oneMixed.AsSpan().SequenceEqual(mixed.AsSpan(t * Dim, Dim)), $"row {t}: the sublayer input differs");
            if (withInject) Assert.True(oneInject.AsSpan().SequenceEqual(inject.AsSpan(t * N, N)), $"row {t}: the write weights differ");
        }
        Assert.All(mixed, v => Assert.True(float.IsFinite(v)));
    }

    private static float[] Fill(Random rng, int length)
    {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
        return values;
    }
}
