using HartsyInference.LLM.Models.Dexter1;
using Xunit;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The 8-bit picture work around Dexter-1's vision tower, on pictures small enough to work out by hand. The same functions against
/// SteelmanLabs' own on screens of several sizes are in <c>DexterScreenFramesRealTests</c> (engine tests, gated).</summary>
public sealed class DexterScreenFramesTests
{
    private static byte[] Gradient(int width, int height)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int i = ((y * width) + x) * 3;
                rgb[i] = (byte)(x * 10);
                rgb[i + 1] = (byte)(y * 10);
                rgb[i + 2] = (byte)(x + y);
            }
        }
        return rgb;
    }

    [Fact]
    public void AFrameAlreadyOnTheGridIsReturnedUnchanged()
    {
        byte[] frame = Gradient(8, 6);
        Assert.Equal(frame, DexterScreenFrames.ResizeNative(frame, 8, 6, 8, 6));
    }

    [Fact]
    public void AFlatFrameStaysFlatWhenResized()
    {
        byte[] flat = Enumerable.Repeat((byte)77, 40 * 30 * 3).ToArray();
        byte[] resized = DexterScreenFrames.ResizeNative(flat, 40, 30, 16, 12);
        Assert.Equal(16 * 12 * 3, resized.Length);
        Assert.All(resized, value => Assert.Equal(77, value));
    }

    [Fact]
    public void TheFoveaIsTheWindowOfThePixelsAroundTheCursorAtTheFramesOwnResolution()
    {
        byte[] frame = Gradient(20, 12);
        (byte[] image, float[] box) = DexterScreenFrames.RenderFovea(frame, 20, 12, 0.5f, 0.5f, 4, 4);
        Assert.Equal(new[] { 8f / 20f, 4f / 12f, 4f / 20f, 4f / 12f }, box);
        for (int y = 0; y < 4; y++)
        {
            for (int x = 0; x < 4; x++)
            {
                Assert.Equal(frame.AsSpan((((4 + y) * 20) + 8 + x) * 3, 3).ToArray(), image.AsSpan(((y * 4) + x) * 3, 3).ToArray());
            }
        }
    }

    [Fact]
    public void AWindowAtTheCornerIsHeldInsideTheFrame()
    {
        byte[] frame = Gradient(20, 12);
        (byte[] image, float[] box) = DexterScreenFrames.RenderFovea(frame, 20, 12, 1f, 1f, 4, 4);
        Assert.Equal(new[] { 16f / 20f, 8f / 12f, 4f / 20f, 4f / 12f }, box);
        Assert.Equal(frame.AsSpan(((8 * 20) + 16) * 3, 3).ToArray(), image.AsSpan(0, 3).ToArray());
    }

    [Fact]
    public void AWindowLargerThanTheFrameReadsBlackOutsideIt()
    {
        byte[] frame = Enumerable.Repeat((byte)200, 4 * 3 * 3).ToArray();
        (byte[] image, _) = DexterScreenFrames.RenderFovea(frame, 4, 3, 0.5f, 0.5f, 6, 6);
        int inside = 0;
        for (int i = 0; i < image.Length; i += 3)
        {
            inside += image[i] == 200 ? 1 : 0;
            Assert.True(image[i] == 200 || image[i] == 0, "a pixel is either the frame's or black");
        }
        Assert.Equal(4 * 3, inside);
    }

    [Fact]
    public void TheFoveaIsResizedToTheRenderSize()
    {
        (byte[] image, _) = DexterScreenFrames.RenderFovea(Gradient(40, 30), 40, 30, 0.3f, 0.7f, 16, 24);
        Assert.Equal(24 * 24 * 3, image.Length);
    }

    [Fact]
    public void ThePlanarPictureHasOnePlanePerChannelInUnitRange()
    {
        byte[] frame = [255, 0, 51, 0, 255, 102];
        Assert.Equal(new[] { 1f, 0f, 0f, 1f, 0.2f, 0.4f }, DexterScreenFrames.ToPlanarUnit(frame, 2, 1));
    }

    [Fact]
    public void ABadFrameIsRefused()
    {
        Assert.Throws<ArgumentException>(() => DexterScreenFrames.ResizeNative(new byte[10], 2, 2, 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterScreenFrames.ResizeNative(new byte[12], 2, 2, 0, 1));
        Assert.Throws<ArgumentException>(() => DexterScreenFrames.RenderFovea(new byte[12], 2, 2, float.NaN, 0.5f, 2, 2));
    }
}
