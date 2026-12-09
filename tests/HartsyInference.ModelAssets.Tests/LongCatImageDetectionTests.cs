using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Registry;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>LongCat-Image is Flux blocks without a pooled-text or guidance embedder, which other families' key sets share, so it is
/// recognised only from a header that gives its 3584-wide text input together with the layout. Each case writes a small safetensors file
/// with the real shapes of the tensors that decide it (the rest are one-element stand-ins).</summary>
public sealed class LongCatImageDetectionTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("longcat-detect-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private static readonly string[] BflBlocks =
        ["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "img_in.weight", "final_layer.linear.weight", "time_in.in_layer.weight"];

    [Theory]
    [InlineData("")]
    [InlineData("model.diffusion_model.")]
    public void TheComfyRepackIsLongCat(string prefix)
    {
        Assert.Equal(ModelArchitecture.LongCatImage, Detect(prefix, BflBlocks, (prefix + "txt_in.weight", 3584)));
    }

    [Fact]
    public void MeituansDiffusersFileIsLongCat()
    {
        string[] keys =
        [
            "transformer_blocks.0.attn.to_q.weight", "single_transformer_blocks.0.proj_mlp.weight", "x_embedder.weight",
            "time_embed.timestep_embedder.linear_1.weight", "norm_out.linear.weight", "proj_out.weight",
        ];

        Assert.Equal(ModelArchitecture.LongCatImage, Detect("", keys, ("context_embedder.weight", 3584)));
    }

    [Fact]
    public void ABflFileWithAnotherTextWidthIsNotLongCat()
    {
        Assert.NotEqual(ModelArchitecture.LongCatImage, Detect("", BflBlocks, ("txt_in.weight", 4096)));
    }

    [Fact]
    public void HunyuanImageKeepsItsOwnKeySets()
    {
        // HunyuanImage 2.1's BFL layout has no vector_in or guidance_in either; its byt5 input and token refiner mark it.
        Assert.NotEqual(ModelArchitecture.LongCatImage,
            Detect("", [.. BflBlocks, "byt5_in.fc1.weight"], ("txt_in.weight", 3584)));
        Assert.NotEqual(ModelArchitecture.LongCatImage,
            Detect("", [.. BflBlocks, "txt_in.individual_token_refiner.blocks.0.norm1.weight"], ("txt_in.input_embedder.weight", 3584)));
    }

    [Fact]
    public void ADiffusersFileWithTimeEmbedAndAnotherContextWidthIsNotLongCat()
    {
        // Bria 3.2 and FIBO name their timestep embedder time_embed too, with their own text widths.
        string[] keys =
        [
            "transformer_blocks.0.attn.to_q.weight", "single_transformer_blocks.0.proj_mlp.weight", "x_embedder.weight",
            "time_embed.timestep_embedder.linear_1.weight",
        ];

        Assert.NotEqual(ModelArchitecture.LongCatImage, Detect("", keys, ("context_embedder.weight", 4096)));
    }

    [Fact]
    public void FluxDevSchnellChromaAndOvisAreNotLongCat()
    {
        Assert.Equal(ModelArchitecture.Flux1, Detect("", BflBlocks, ("txt_in.weight", 4096), ("vector_in.in_layer.weight", 768), ("guidance_in.in_layer.weight", 256)));
        Assert.Equal(ModelArchitecture.Flux1, Detect("", BflBlocks, ("txt_in.weight", 4096), ("vector_in.in_layer.weight", 768)));
        Assert.NotEqual(ModelArchitecture.LongCatImage, Detect("", BflBlocks, ("txt_in.weight", 3584), ("distilled_guidance_layer.in_proj.weight", 64)));
        // Ovis-Image is BFL-keyed without vector_in too, and carries an RMSNorm on its text input.
        Assert.NotEqual(ModelArchitecture.LongCatImage, Detect("", BflBlocks, ("txt_in.weight", 3584), ("txt_norm.scale", 3584)));
    }

    /// <summary>The real Comfy-Org file's header (sha256 7c83c314… in the catalog), when <c>HARTSYINFERENCE_MODELS_DIR</c> points at a
    /// models root that holds it; reported as skipped otherwise, never as passed.</summary>
    [LocalLongCatImageBuildFact("Stable-Diffusion/LongCat-Image/longcat_image_bf16.safetensors")]
    [Trait("Category", "Integration")]
    public void TheRealComfyHeaderIsLongCat()
    {
        string path = Path.Combine(Environment.GetEnvironmentVariable("HARTSYINFERENCE_MODELS_DIR")!, "Stable-Diffusion/LongCat-Image/longcat_image_bf16.safetensors");

        Assert.Equal(ModelArchitecture.LongCatImage, ModelArchitectureDetector.DetectFromFile(path));
    }

    private ModelArchitecture Detect(string prefix, string[] keys, params (string Name, int Width)[] shaped)
    {
        Dictionary<string, Tensor> tensors = new();
        foreach (string key in keys)
        {
            tensors[prefix + key] = new Tensor(new TensorShape(1), DType.F32);
        }
        foreach ((string name, int width) in shaped)
        {
            tensors[name] = new Tensor(new TensorShape(2, width), DType.F32);
        }
        string path = Path.Combine(_dir, $"{Guid.NewGuid():N}.safetensors");
        SafeTensorsWriter.Save(path, tensors);
        foreach (Tensor tensor in tensors.Values)
        {
            tensor.Dispose();
        }
        return ModelArchitectureDetector.DetectFromFile(path);
    }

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

/// <summary>A fact that is skipped, and says so, when the file is not under <c>HARTSYINFERENCE_MODELS_DIR</c>.</summary>
public sealed class LocalLongCatImageBuildFactAttribute : FactAttribute
{
    public LocalLongCatImageBuildFactAttribute(string relativePath)
    {
        string? root = Environment.GetEnvironmentVariable("HARTSYINFERENCE_MODELS_DIR");
        if (string.IsNullOrWhiteSpace(root) || !File.Exists(Path.Combine(root, relativePath)))
        {
            Skip = $"SKIPPED: {relativePath} is not under HARTSYINFERENCE_MODELS_DIR; this header was not checked.";
        }
    }
}
