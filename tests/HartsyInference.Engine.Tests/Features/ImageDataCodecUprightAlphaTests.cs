using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests.Shared;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>A request image reaches a vision-language model upright and with its coverage plane, whichever transport it came by: the model's own loader
/// rotates it and composites it onto white, so an image that arrives rotated or without its alpha reads differently from the one the user sent.</summary>
public sealed class ImageDataCodecUprightAlphaTests
{
    [Fact]
    public void ARgbaPngKeepsItsAlphaAndIsRotatedByItsOrientation()
    {
        // 2 x 1: a red opaque pixel and a green half-transparent one. Orientation 6 turns it a quarter clockwise into 1 x 2: the left pixel ends on top.
        byte[] png = TestPngBuilder.RotatedTransparentPage();

        ImageData image = ImageDataCodec.DecodeUprightWithAlpha(png);

        Assert.Equal((1, 2), (image.Width, image.Height));
        Assert.Equal([255, 0, 0, 0, 255, 0], image.Rgb);
        Assert.Equal([255, 128], image.Alpha);
        Assert.True(image.HasAlpha);
    }

    [Fact]
    public void ABase64DataUriDecodesTheSameWay()
    {
        byte[] png = TestPngBuilder.RotatedTransparentPage();

        ImageData image = ImageDataCodec.DecodeBase64UprightWithAlpha("data:image/png;base64," + Convert.ToBase64String(png));

        Assert.Equal([255, 128], image.Alpha);
        Assert.Equal((1, 2), (image.Width, image.Height));
    }

    [Fact]
    public void APalettePngWithATransparentEntryDecodes()
    {
        byte[] png = TestPngBuilder.Build(2, 1, 8, 3, [[0, 1]], TestPngBuilder.Chunk("PLTE", [9, 9, 9, 200, 100, 50]), TestPngBuilder.Chunk("tRNS", [0]));

        ImageData image = ImageDataCodec.DecodeUprightWithAlpha(png);

        Assert.Equal([9, 9, 9, 200, 100, 50], image.Rgb);
        Assert.Equal([0, 255], image.Alpha);
    }

    [Fact]
    public void AnOpaqueRgbPngHasNoAlphaPlane()
    {
        byte[] png = TestPngBuilder.Build(1, 1, 8, 2, [[1, 2, 3]]);

        Assert.Null(ImageDataCodec.DecodeUprightWithAlpha(png).Alpha);
    }

    [Fact]
    public void ATransparentPageFlattensOntoWhiteLikeTheModelsOwnLoader()
    {
        // Half-transparent black over white is mid grey (127 or 128 by rounding); a fully transparent pixel is white whatever its colour.
        ImageData page = ImageDataCodec.DecodeUprightWithAlpha(TestPngBuilder.Build(2, 1, 8, 6, [[0, 0, 0, 128, 10, 20, 30, 0]]));

        byte[] flat = DeepseekOcrRuntime.FlattenOnWhite(page);

        Assert.InRange(flat[0], 126, 128);
        Assert.Equal([255, 255, 255], flat[3..6]);
    }
}
