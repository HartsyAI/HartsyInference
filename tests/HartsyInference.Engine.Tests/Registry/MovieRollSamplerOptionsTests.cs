using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The rolling sampler's chunk layout for a clip: upstream sizes the chunks that drain the queue after the last real chunk as <c>chunk_sizes[-1]</c>
/// (<c>movieroll_dmd_pipeline.py</c>, the round loop), which is four latent frames, except in a 17-frame clip whose only chunk is the first of five. Found by
/// running upstream on 17 frames: its second window was ten latent frames, the engine's nine.</summary>
public sealed class MovieRollSamplerOptionsTests
{
    [Theory]
    [InlineData(1, 5)]
    [InlineData(2, 4)]
    [InlineData(5, 4)]
    public void DrainChunksHaveTheLastRealChunksSize(int chunks, int expectedTail)
    {
        MovieRollSamplerOptions options = MovieRollRecipe.SamplerOptions(chunks);
        Assert.Equal(expectedTail, options.TailChunkFrames);
        Assert.Equal(5, options.FirstChunkFrames);
        Assert.Equal(4, options.ChunkFrames);
        Assert.Equal(chunks, options.NumChunks);
        Assert.Null(options.Cfg);
    }
}
