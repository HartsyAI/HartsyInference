using HartsyInference.Audio.Dsp.Positional;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The Fourier position and seconds embeddings against their closed forms.</summary>
[Trait("Category", "Unit")]
public sealed class PositionalEmbeddingTests
{
    [Fact]
    public void FourierPositionEmbedding_PutsSinThenCosOfEachCoordinateInOrder()
    {
        float[] frequencies = [1f, 2f, 4f];
        float[] coordinates = [0.05f, -0.02f, 0.11f];
        float[] embedding = new float[FourierPositionEmbedding.Width(3, 3)];
        FourierPositionEmbedding.Embed(coordinates, frequencies, 5.0, embedding);
        Assert.Equal(18, embedding.Length);
        for (int d = 0; d < 3; d++)
        {
            for (int f = 0; f < 3; f++)
            {
                double angle = 2 * Math.PI * 5.0 * coordinates[d] * frequencies[f];
                Assert.Equal(Math.Sin(angle), embedding[(d * 6) + f], 5);
                Assert.Equal(Math.Cos(angle), embedding[(d * 6) + 3 + f], 5);
            }
        }
    }

    [Fact]
    public void FourierPositionEmbedding_OfTheOrigin_IsSinZeroAndCosOne_AndRefusesASmallDestination()
    {
        float[] embedding = new float[12];
        FourierPositionEmbedding.Embed([0f, 0f, 0f], [1f, 3f], 5.0, embedding);
        Assert.Equal([0f, 0f, 1f, 1f, 0f, 0f, 1f, 1f, 0f, 0f, 1f, 1f], embedding);
        Assert.Throws<ArgumentException>(() => FourierPositionEmbedding.Embed([0f, 0f, 0f], [1f, 3f], 5.0, new float[11]));
    }

    [Fact]
    public void AllEqual_RecognisesThePaddingMarker()
    {
        Assert.True(FourierPositionEmbedding.AllEqual([-0.1f, -0.1f, -0.1f], FourierPositionEmbedding.InvalidCoordinate));
        Assert.False(FourierPositionEmbedding.AllEqual([-0.1f, 0f, -0.1f], FourierPositionEmbedding.InvalidCoordinate));
        Assert.True(FourierPositionEmbedding.AllEqual([0f, 0f, 0f], 0f));
    }

    [Fact]
    public void SecondsEmbedding_Omegas_SpanMaxFrequencyDownByTheBase()
    {
        float[] omega = SecondsEmbedding.Omegas(384, 640.0, 10.0);
        Assert.Equal(2 * Math.PI * 10.0, omega[0], 4);
        Assert.Equal(2 * Math.PI * 10.0 / Math.Pow(640.0, 383.0 / 384.0), omega[383], 5);
        Assert.True(omega.Zip(omega.Skip(1), (a, b) => a > b).All(x => x));
    }

    [Fact]
    public void SecondsEmbedding_TokensSitAtTheirPatchCentres()
    {
        double offset = (1.0 / 2.0 - 1.0 / 200.0) / 2.0;
        Assert.Equal(0.2475, offset, 12);
        Assert.Equal(0.2475f, SecondsEmbedding.TokenSeconds(0, 2.0, 0.0, offset), 6);
        Assert.Equal(3.2475f, SecondsEmbedding.TokenSeconds(6, 2.0, 0.0, offset), 6);
    }

    [Fact]
    public void SecondsEmbedding_Embed_IsSinThenCos()
    {
        float[] omega = [1f, 0.5f];
        float[] embedding = new float[4];
        SecondsEmbedding.Embed(2f, omega, embedding);
        Assert.Equal(Math.Sin(2.0), embedding[0], 6);
        Assert.Equal(Math.Sin(1.0), embedding[1], 6);
        Assert.Equal(Math.Cos(2.0), embedding[2], 6);
        Assert.Equal(Math.Cos(1.0), embedding[3], 6);
    }
}
