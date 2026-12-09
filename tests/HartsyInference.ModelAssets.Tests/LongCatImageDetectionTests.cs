using HartsyInference.ModelAssets.Registry;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>LongCat-Image is BFL-keyed Flux without a pooled-text or guidance embedder, so it must be told from Flux.1 (both builds
/// carry one of those) and from Chroma's distilled guidance layer before the Flux.1 rule claims it.</summary>
public sealed class LongCatImageDetectionTests
{
    private static readonly string[] BflBlocks =
        ["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "img_in.weight", "txt_in.weight", "final_layer.linear.weight"];

    [Theory]
    [InlineData("")]
    [InlineData("model.diffusion_model.")]
    public void TheComfyRepackIsLongCat(string prefix)
    {
        Assert.Equal(ModelArchitecture.LongCatImage, ModelArchitectureDetector.Detect(With(prefix, BflBlocks, "time_in.in_layer.weight")));
    }

    [Fact]
    public void MeituansDiffusersFileIsLongCat()
    {
        string[] keys =
        [
            "transformer_blocks.0.attn.to_q.weight", "single_transformer_blocks.0.proj_mlp.weight", "x_embedder.weight",
            "context_embedder.weight", "time_embed.timestep_embedder.linear_1.weight", "norm_out.linear.weight", "proj_out.weight",
        ];

        Assert.Equal(ModelArchitecture.LongCatImage, ModelArchitectureDetector.Detect(keys));
    }

    [Fact]
    public void FluxDevAndSchnellStayFlux1()
    {
        Assert.Equal(ModelArchitecture.Flux1,
            ModelArchitectureDetector.Detect(With("", BflBlocks, "time_in.in_layer.weight", "vector_in.in_layer.weight", "guidance_in.in_layer.weight")));
        Assert.Equal(ModelArchitecture.Flux1,
            ModelArchitectureDetector.Detect(With("", BflBlocks, "time_in.in_layer.weight", "vector_in.in_layer.weight")));
    }

    [Fact]
    public void ChromasDistilledGuidanceLayerIsNotLongCat()
    {
        ModelArchitecture arch = ModelArchitectureDetector.Detect(With("", BflBlocks, "distilled_guidance_layer.in_proj.weight"));

        Assert.NotEqual(ModelArchitecture.LongCatImage, arch);
    }

    [Fact]
    public void AFluxDiffusersFileIsNotLongCat()
    {
        string[] keys =
        [
            "transformer_blocks.0.attn.to_q.weight", "single_transformer_blocks.0.proj_mlp.weight", "x_embedder.weight",
            "context_embedder.weight", "time_text_embed.timestep_embedder.linear_1.weight", "time_text_embed.text_embedder.linear_1.weight",
        ];

        Assert.NotEqual(ModelArchitecture.LongCatImage, ModelArchitectureDetector.Detect(keys));
    }

    /// <summary>The real Comfy-Org file's header, when it is on this machine (sha256 7c83c314… in the catalog); skipped elsewhere.</summary>
    [Fact]
    public void TheRealComfyHeaderIsLongCat()
    {
        const string path = @"E:\Models\HartsyInference\Stable-Diffusion\LongCat-Image\longcat_image_bf16.safetensors";
        if (!File.Exists(path))
        {
            return;
        }

        Assert.Equal(ModelArchitecture.LongCatImage, ModelArchitectureDetector.DetectFromFile(path));
    }

    private static string[] With(string prefix, string[] keys, params string[] extra) =>
        [.. keys.Concat(extra).Select(key => prefix + key)];
}
