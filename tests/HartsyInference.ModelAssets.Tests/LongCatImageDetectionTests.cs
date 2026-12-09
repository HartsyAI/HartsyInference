using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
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

    /// <summary>The Comfy repack's own key names (read from the real file's header, 412 tensors): RMSNorm weights are
    /// <c>norm.query_norm.weight</c> where BFL's original files say <c>.scale</c>. The converter must split the fused projections and
    /// land every tensor on the diffusers name <c>FluxTransformer</c> loads, with <c>time_embed</c> for the timestep embedder.</summary>
    [Fact]
    public void TheComfyRepackConvertsToTheDiffusersNamesTheTransformerLoads()
    {
        const int hidden = 8, mlp = 32;
        Dictionary<string, Tensor> bfl = new()
        {
            ["img_in.weight"] = T(hidden, 64), ["img_in.bias"] = T(hidden),
            ["txt_in.weight"] = T(hidden, 16), ["txt_in.bias"] = T(hidden),
            ["time_in.in_layer.weight"] = T(hidden, 256), ["time_in.in_layer.bias"] = T(hidden),
            ["time_in.out_layer.weight"] = T(hidden, hidden), ["time_in.out_layer.bias"] = T(hidden),
            ["final_layer.adaLN_modulation.1.weight"] = T(2 * hidden, hidden), ["final_layer.adaLN_modulation.1.bias"] = T(2 * hidden),
            ["final_layer.linear.weight"] = T(64, hidden), ["final_layer.linear.bias"] = T(64),
        };
        foreach (string stream in new[] { "img", "txt" })
        {
            bfl[$"double_blocks.0.{stream}_attn.qkv.weight"] = T(3 * hidden, hidden);
            bfl[$"double_blocks.0.{stream}_attn.qkv.bias"] = T(3 * hidden);
            bfl[$"double_blocks.0.{stream}_attn.proj.weight"] = T(hidden, hidden);
            bfl[$"double_blocks.0.{stream}_attn.proj.bias"] = T(hidden);
            bfl[$"double_blocks.0.{stream}_attn.norm.query_norm.weight"] = T(4);
            bfl[$"double_blocks.0.{stream}_attn.norm.key_norm.weight"] = T(4);
            bfl[$"double_blocks.0.{stream}_mlp.0.weight"] = T(mlp, hidden);
            bfl[$"double_blocks.0.{stream}_mlp.0.bias"] = T(mlp);
            bfl[$"double_blocks.0.{stream}_mlp.2.weight"] = T(hidden, mlp);
            bfl[$"double_blocks.0.{stream}_mlp.2.bias"] = T(hidden);
            bfl[$"double_blocks.0.{stream}_mod.lin.weight"] = T(6 * hidden, hidden);
            bfl[$"double_blocks.0.{stream}_mod.lin.bias"] = T(6 * hidden);
        }
        bfl["single_blocks.0.linear1.weight"] = T(3 * hidden + mlp, hidden);
        bfl["single_blocks.0.linear1.bias"] = T(3 * hidden + mlp);
        bfl["single_blocks.0.linear2.weight"] = T(hidden, hidden + mlp);
        bfl["single_blocks.0.linear2.bias"] = T(hidden);
        bfl["single_blocks.0.modulation.lin.weight"] = T(3 * hidden, hidden);
        bfl["single_blocks.0.modulation.lin.bias"] = T(3 * hidden);
        bfl["single_blocks.0.norm.query_norm.weight"] = T(4);
        bfl["single_blocks.0.norm.key_norm.weight"] = T(4);

        Dictionary<string, Tensor> converted = FluxCheckpointConverter.Convert(bfl, timeEmbedKeyPrefix: "time_embed").Transformer;

        string[] expected =
        [
            "x_embedder.weight", "x_embedder.bias", "context_embedder.weight", "context_embedder.bias",
            "time_embed.timestep_embedder.linear_1.weight", "time_embed.timestep_embedder.linear_2.bias",
            "norm_out.linear.weight", "norm_out.linear.bias", "proj_out.weight", "proj_out.bias",
            "transformer_blocks.0.norm1.linear.weight", "transformer_blocks.0.norm1_context.linear.bias",
            "transformer_blocks.0.attn.to_q.weight", "transformer_blocks.0.attn.to_k.bias", "transformer_blocks.0.attn.to_v.weight",
            "transformer_blocks.0.attn.add_q_proj.weight", "transformer_blocks.0.attn.add_k_proj.bias", "transformer_blocks.0.attn.add_v_proj.weight",
            "transformer_blocks.0.attn.norm_q.weight", "transformer_blocks.0.attn.norm_k.weight",
            "transformer_blocks.0.attn.norm_added_q.weight", "transformer_blocks.0.attn.norm_added_k.weight",
            "transformer_blocks.0.attn.to_out.0.weight", "transformer_blocks.0.attn.to_add_out.bias",
            "transformer_blocks.0.ff.net.0.proj.weight", "transformer_blocks.0.ff.net.2.bias",
            "transformer_blocks.0.ff_context.net.0.proj.weight", "transformer_blocks.0.ff_context.net.2.bias",
            "single_transformer_blocks.0.norm.linear.weight", "single_transformer_blocks.0.proj_mlp.weight",
            "single_transformer_blocks.0.proj_out.bias", "single_transformer_blocks.0.attn.to_q.weight",
            "single_transformer_blocks.0.attn.to_v.bias", "single_transformer_blocks.0.attn.norm_q.weight",
            "single_transformer_blocks.0.attn.norm_k.weight",
        ];
        foreach (string key in expected)
        {
            Assert.True(converted.ContainsKey(key), $"missing {key}");
        }
        Assert.DoesNotContain(converted.Keys, key => key.StartsWith("time_text_embed.", StringComparison.Ordinal));
        Assert.Equal(new TensorShape(hidden, hidden), converted["transformer_blocks.0.attn.to_q.weight"].Shape);
        Assert.Equal(new TensorShape(mlp, hidden), converted["single_transformer_blocks.0.proj_mlp.weight"].Shape);
        Assert.Equal(new TensorShape(hidden, hidden + mlp), converted["single_transformer_blocks.0.proj_out.weight"].Shape);
    }

    private static Tensor T(params int[] shape) => new(new TensorShape(shape.Select(d => (long)d).ToArray()), DType.F32);
}
