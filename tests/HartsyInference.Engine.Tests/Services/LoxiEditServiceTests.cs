using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests;

public sealed class LoxiEditServiceTests
{
    [Fact]
    public void WhitePaddingGoesAroundTheWholeReferenceWithOddPixelOnTheRight()
    {
        ImageData image = new() { Width = 1, Height = 2, Rgb = [0, 1, 2, 3, 4, 5] };
        byte[] padded = LoxiEditService.Fit(image, 4, 2, pad: true);
        Assert.Equal(new byte[]
        {
            255, 255, 255, 0, 1, 2, 255, 255, 255, 255, 255, 255,
            255, 255, 255, 3, 4, 5, 255, 255, 255, 255, 255, 255,
        }, padded);
    }

    [Fact]
    public void DriverCropsTheCenterWithoutWhitePadding()
    {
        ImageData image = new() { Width = 4, Height = 1, Rgb = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] };
        Assert.Equal(new byte[] { 3, 4, 5 }, LoxiEditService.Fit(image, 1, 1, pad: false));
    }

    [Fact]
    public async Task SnapshotPinsTheTwoRolesAndReleasesFilesAfterFailure()
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        string high = Path.Combine(root.CreateSubdirectory("high_noise_model").FullName, "diffusion_pytorch_model.safetensors");
        string low = Path.Combine(root.CreateSubdirectory("low_noise_model").FullName, "diffusion_pytorch_model.safetensors");
        try
        {
            File.WriteAllBytes(high, [0]);
            File.WriteAllBytes(low, [1]);
            Assert.Throws<FileNotFoundException>(() => new LoxiEditFiles(root.FullName));
            File.WriteAllBytes(high, [2]);
            File.WriteAllBytes(Path.Combine(root.FullName, "Wan2.1_VAE.pth"), [3]);
            File.WriteAllBytes(Path.Combine(root.FullName, "replace.npz"), [4]);
            using LoxiEditFiles files = new(root.FullName);
            LoxiEditHashes actual = await files.InspectAsync(CancellationToken.None);
            Assert.Equal(await VideoCheckpointHashCache.GetSha256Async(high, CancellationToken.None), actual.High);
            Assert.Equal(await VideoCheckpointHashCache.GetSha256Async(low, CancellationToken.None), actual.Low);
            Assert.NotEqual(actual.High, actual.Low);
        }
        finally
        {
            Directory.Delete(root.FullName, recursive: true);
        }
    }
}
