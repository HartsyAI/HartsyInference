using HartsyInference.API;
using HartsyInference.API.Endpoints;
using HartsyInference.ModelAssets.Quant;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.HttpResults;
using Xunit;

namespace HartsyInference.API.Tests;

/// <summary>The speculation capability the model list and the <c>/admin/packages</c> route report: off for every text format, with the reason that format gives.</summary>
public sealed class PackageListingTests
{
    [Fact]
    public void Gguf_Only_Model_Reports_Speculation_Off_With_The_GGUF_Reason()
    {
        CapabilitiesDto caps = CompatEndpoints.TextCapabilities([null]);

        Assert.False(caps.Speculation);
        Assert.Equal("GGUF packages carry no DSpark draft head", caps.SpeculationReason);
    }

    [Fact]
    public void Mlx_Only_Model_Reports_The_MLX_Reason()
    {
        CapabilitiesDto caps = CompatEndpoints.TextCapabilities([QuantFlavor.Mlx]);

        Assert.False(caps.Speculation);
        Assert.Equal("MLX checkpoints are not served with DSpark speculation", caps.SpeculationReason);
    }

    [Fact]
    public void Safetensors_Variant_Reports_The_Wiring_Reason_Even_Beside_An_MLX_Variant()
    {
        Assert.Equal("DSpark speculation is not wired into serving yet", CompatEndpoints.TextCapabilities([QuantFlavor.Official]).SpeculationReason);
        Assert.Equal("DSpark speculation is not wired into serving yet", CompatEndpoints.TextCapabilities([QuantFlavor.Mlx, QuantFlavor.Official]).SpeculationReason);
    }

    [Fact]
    public void Model_With_No_Variant_Says_So()
    {
        CapabilitiesDto caps = CompatEndpoints.TextCapabilities([]);

        Assert.False(caps.Speculation);
        Assert.Equal("no variant ships a DSpark draft head", caps.SpeculationReason);
    }

    [Fact]
    public void Packages_Route_Refuses_A_Missing_Explicit_Root_With_404()
    {
        string missing = Path.Combine(Path.GetTempPath(), "hartsy-absent-" + Guid.NewGuid().ToString("N"));

        IResult result = PackageListing.Respond(missing);

        Assert.Equal(StatusCodes.Status404NotFound, Assert.IsAssignableFrom<IStatusCodeHttpResult>(result).StatusCode);
    }

    [Fact]
    public void Packages_Route_Lists_The_Packages_Under_The_Given_Root()
    {
        string root = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "hartsy-packages-" + Guid.NewGuid().ToString("N"))).FullName;
        try
        {
            File.WriteAllBytes(Path.Combine(root, "model.gguf"), [1, 2, 3]);

            IResult result = PackageListing.Respond(root);

            PackageListResponse body = Assert.IsType<PackageListResponse>(((IValueHttpResult)result).Value);
            Assert.Equal(root, body.Root);
            PackageDto package = Assert.Single(body.Packages);
            Assert.Equal("model.gguf", package.Id);
            Assert.Equal("gguf", package.Format);
            Assert.Equal(3, package.TotalBytes);
            Assert.False(package.Capabilities.Speculation);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
