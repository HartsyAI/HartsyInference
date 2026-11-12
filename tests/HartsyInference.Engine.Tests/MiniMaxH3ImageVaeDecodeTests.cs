using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Recipes.Image;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>ComfyUI's H3ImageVAE.decode runs the decoder once over the whole latent (comfy/ldm/minimax/vae.py). Tiling is the
/// video class's path. The image build must not tile: a tiled decode computes tile-local attention and launches one decode
/// per tile, so it is both a different function and slower.</summary>
public sealed class MiniMaxH3ImageVaeDecodeTests
{
    [Fact]
    public void ImageDecoderConfigDecodesTheWholeLatentInOnePass()
    {
        MiniMaxH3VideoVaeConfig detected = new MiniMaxH3VideoVaeConfig();
        Assert.True(detected.DecoderTiling, "precondition: the video default tiles");

        MiniMaxH3VideoVaeConfig image = MiniMaxH3ImageRecipe.ImageDecoderConfig(detected);

        Assert.False(image.DecoderTiling);
        Assert.Equal(detected.TileSize, image.TileSize);
        Assert.Equal(detected.VaeRatio, image.VaeRatio);
    }
}
