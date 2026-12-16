using HartsyInference.API.Endpoints;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Requests;
using NativeImageData = HartsyInference.Engine.Requests.ImageData;
using HartsyInference.Tests.Shared;

namespace HartsyInference.API.Tests;

/// <summary>An image sent in a chat request is read upright and with its alpha, so a vision model sees the picture as a viewer would: a phone photo turned by
/// its EXIF orientation, a transparent page with its transparency, a palette PNG as colours.</summary>
public sealed class ImageUrlDecodeTests
{
    private static string DataUri(byte[] png) => "data:image/png;base64," + Convert.ToBase64String(png);

    [Fact]
    public void APngTurnedByItsOrientationChunkComesBackUprightWithItsAlpha()
    {
        NativeImageData image = CompatEndpoints.DecodeImageUrl(DataUri(TestPngBuilder.RotatedTransparentPage()));

        Assert.Equal((1, 2), (image.Width, image.Height));
        Assert.Equal(new byte[] { 255, 0, 0, 0, 255, 0 }, image.Rgb);
        Assert.Equal(new byte[] { 255, 128 }, image.Alpha);
    }

    [Fact]
    public void APalettePngWithATransparentEntryIsDecodedWithItsAlpha()
    {
        byte[] png = TestPngBuilder.Build(2, 1, 8, 3, [[0, 1]], TestPngBuilder.Chunk("PLTE", [9, 9, 9, 200, 100, 50]), TestPngBuilder.Chunk("tRNS", [0]));

        NativeImageData image = CompatEndpoints.DecodeImageUrl(DataUri(png));

        Assert.Equal(new byte[] { 9, 9, 9, 200, 100, 50 }, image.Rgb);
        Assert.Equal(new byte[] { 0, 255 }, image.Alpha);
    }

    [Fact]
    public void ARemoteUrlIsStillRefusedAsTheCallersToFix()
    {
        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(() => CompatEndpoints.DecodeImageUrl("https://example.com/a.png"));
        Assert.Contains("data: URIs", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AnUnusableReplyIsTheServersFaultAndAMissingChoiceOfFeatureIsNot()
    {
        (int status, string type) = GenerationErrors.Classify(new UnusableReplyException("no svg", "raw", StopReason.Length, 5));
        Assert.Equal(502, status);
        Assert.Equal("server_error", type);

        Assert.Equal(400, GenerationErrors.Classify(new ArgumentException("takes no tools")).Status);
        Assert.Equal(501, GenerationErrors.Classify(new NotSupportedException("no recipe")).Status);
    }
}
