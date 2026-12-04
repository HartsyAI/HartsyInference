using HartsyInference.ModelAssets.Registry;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The Ming-Image rule sits ahead of Z-Image. Ming and Z-Image share the S3-DiT layout; the int8 Ming builds add the
/// <c>attention.comfy_attention.config</c> tensors, and a Design-Layer build also carries the learned pad tokens that would
/// otherwise select Z-Image.</summary>
public sealed class MingImageDetectionTests
{
    private const string MingInt8Marker = "layers.0.attention.comfy_attention.config";

    private static readonly string[] SharedLayout =
    [
        "noise_refiner.0.attention.qkv.weight", "context_refiner.0.attention.qkv.weight", "t_embedder.mlp.0.weight",
        "x_embedder.weight", "cap_embedder.1.weight", "layers.0.attention.qkv.weight",
    ];

    private static readonly string[] PadTokens = ["cap_pad_token", "x_pad_token"];

    [Fact]
    public void Design02Int8IsMingImage()
    {
        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.Detect(SharedLayout.Append(MingInt8Marker)));
    }

    [Fact]
    public void Design02LayerInt8WithPadTokensIsMingImageNotZImage()
    {
        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.Detect(SharedLayout.Append(MingInt8Marker).Concat(PadTokens)));
    }

    [Fact]
    public void ZImageWithPadTokensAndNoMingTensorStaysZImage()
    {
        Assert.Equal(ModelArchitecture.ZImage, ModelArchitectureDetector.Detect(SharedLayout.Concat(PadTokens)));
    }

    [Theory]
    [InlineData("model.diffusion_model.")]
    public void WrappedPrefixIsMingImage(string prefix)
    {
        IEnumerable<string> keys = SharedLayout.Select(key => prefix + key).Append(prefix + MingInt8Marker);

        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.Detect(keys));
    }

    [Fact]
    public void Bf16MingBuildWithoutTheMingTensorIsNotDetectedHere()
    {
        // The bf16 builds use the official Z-Image names (all_x_embedder.2-1) and carry no comfy_attention tensors, so no key rule
        // separates them from Z-Image bf16. The package resolver identifies them by hash instead.
        ModelArchitecture arch = ModelArchitectureDetector.Detect(SharedLayout.Append("all_x_embedder.2-1.weight").Concat(PadTokens));

        Assert.NotEqual(ModelArchitecture.MingImage, arch);
    }

    [Fact]
    public void LocalMingDesignHeaderIsDetectedAsMingImage()
    {
        const string path = @"E:\Models\Ming-Image\diffusion_models\ming_image_0.2_design_int8_convrot.safetensors";
        if (!File.Exists(path))
        {
            return; // Resource gate: the file lives on this PC only. Absence is not evidence.
        }

        Assert.Equal(ModelArchitecture.MingImage, ModelArchitectureDetector.DetectFromFile(path));
    }

    [Fact]
    public void LocalZImageHeaderStillDetectsAsZImage()
    {
        const string path = @"E:\Models\SwarmUI\Stable-Diffusion\ZImage\z_image_turbo_int8_convrot.safetensors";
        if (!File.Exists(path))
        {
            return; // Resource gate: the file lives on this PC only.
        }

        Assert.Equal(ModelArchitecture.ZImage, ModelArchitectureDetector.DetectFromFile(path));
    }
}
