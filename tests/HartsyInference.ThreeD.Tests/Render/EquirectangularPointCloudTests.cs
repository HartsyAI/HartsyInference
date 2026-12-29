using System.Numerics;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Render;

namespace HartsyInference.ThreeD.Tests.Render;

public sealed class EquirectangularPointCloudTests
{
    private static readonly MeshRenderOptions Options = new() { Width = 64, Height = 32, Samples = 1, PointSize = 4f };

    [Fact]
    public void RearPointWrapsAndNearPointsOccludeRegardlessOfInputOrder()
    {
        PointCloud first = new()
        {
            Positions = [0, 0, -3, 0, 0, -1], Colors = [0, 1, 0, 1, 0, 0],
        };
        PointCloud second = new()
        {
            Positions = [0, 0, -1, 0, 0, -3], Colors = [1, 0, 0, 0, 1, 0],
        };

        TextureImage panorama = PointCloudRenderer.RenderEquirectangular(first, Vector3.Zero, Quaternion.Identity, Options);
        TextureImage reversed = PointCloudRenderer.RenderEquirectangular(second, Vector3.Zero, Quaternion.Identity, Options);

        Assert.Equal(panorama.Pixels, reversed.Pixels);
        Assert.Equal((255, 0, 0, 255), Pixel(panorama, 0, 16));
        Assert.Equal((255, 0, 0, 255), Pixel(panorama, 63, 16));
        Assert.Equal((0, 0, 0, 0), Pixel(panorama, 32, 16));
    }

    [Fact]
    public void CameraPoseMovesFrontPointAndKeepsLatitude()
    {
        Vector3 cameraPosition = new(10, 2, 4);
        PointCloud cloud = new() { Positions = [11, 2, 4, 10, 3, 4] };
        MeshRenderOptions options = Options with { Background = [10, 20, 30] };
        Quaternion cameraToWorld = Quaternion.CreateFromAxisAngle(Vector3.UnitY, MathF.PI / 2f);

        TextureImage panorama = PointCloudRenderer.RenderEquirectangular(cloud, cameraPosition, cameraToWorld, options);

        Assert.Equal(3, panorama.Channels);
        Assert.Equal((200, 200, 200, 255), Pixel(panorama, 32, 16));
        Assert.Equal((200, 200, 200, 255), Pixel(panorama, 32, 0));
        Assert.Equal((10, 20, 30, 255), Pixel(panorama, 48, 16));
        Assert.Equal((10, 20, 30, 255), Pixel(panorama, 32, 31));
    }

    [Fact]
    public void RefusesMalformedInputAndAnAlreadyCancelledRequest()
    {
        PointCloud cloud = new() { Positions = [0, 0, 1] };

        Assert.Throws<ArgumentException>(() => PointCloudRenderer.RenderEquirectangular(
            cloud, Vector3.Zero, Quaternion.Identity, Options with { Width = 61 }));
        Assert.Throws<ArgumentException>(() => PointCloudRenderer.RenderEquirectangular(
            cloud, Vector3.Zero, default, Options));
        Assert.Throws<OperationCanceledException>(() => PointCloudRenderer.RenderEquirectangular(
            cloud, Vector3.Zero, Quaternion.Identity, Options, new CancellationToken(canceled: true)));
    }

    private static (int R, int G, int B, int A) Pixel(TextureImage image, int x, int y)
    {
        int offset = (y * image.Width + x) * image.Channels;
        int alpha = image.Channels == 4 ? image.Pixels[offset + 3] : 255;
        return (image.Pixels[offset], image.Pixels[offset + 1], image.Pixels[offset + 2], alpha);
    }
}
