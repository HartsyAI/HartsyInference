using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Tests;

public sealed class AuraFlowOwnershipTests
{
    private static readonly AuraFlowConfig Config = AuraFlowConfig.V03 with { NumDoubleBlocks = 0, NumSingleBlocks = 0 };

    [Fact]
    public void RecipeReleasesEncoderAndPrivateCastsButLeavesSharedWeightsAlone()
    {
        using CpuBackend backend = new();
        using Tensor half = new(new TensorShape(1, 1, 2), DType.F16);
        using Tensor shared = new(half.Shape, DType.F32);
        half.AsSpan<Half>()[0] = (Half)3;
        shared.AsSpan<float>()[0] = 7;
        AuraFlowCheckpointConverter.ConvertedWeights weights = Fixture(half, shared);
        List<IDisposable> owned = [];
        (AuraFlowTransformer transformer, T5TextEncoder encoder, Dictionary<string, Tensor> vae) =
            AuraFlowRecipe.LoadComponents(Config, weights, DType.F32, owned);
        using CompositeDisposable checkpoint = new([.. Enumerable.Reverse(owned)]);
        AuraFlowPipeline pipeline = new(backend, encoder, transformer, new VaeDecoder(VaeConfig.AuraFlow), Config);
        using AuraFlowRecipePipeline recipe = new(pipeline, new T5Tokenizer(), checkpoint);

        Tensor embedding = encoder.EnumerateWeights().First();
        Tensor position = weights.Transformer["pos_embed.pos_embed"];
        Assert.Equal(3f, embedding.AsReadOnlySpan<float>()[0]);
        Assert.Equal(3f, position.AsReadOnlySpan<float>()[0]);
        Assert.Equal(3f, vae["copy"].AsReadOnlySpan<float>()[0]);
        Assert.Same(shared, weights.Transformer["register_tokens"]);
        Assert.Same(shared, vae["borrow"]);

        recipe.Dispose();
        recipe.Dispose();
        AssertReleased(embedding);
        AssertReleased(position);
        AssertReleased(vae["copy"]);
        Assert.Equal((Half)3, half.AsReadOnlySpan<Half>()[0]);
        Assert.Equal(7f, shared.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void MissingLayerAfterWideningKeepsPartialEncoderInRollbackSet()
    {
        using Tensor half = new(new TensorShape(1, 1, 2), DType.F16);
        using Tensor shared = new(half.Shape, DType.F32);
        AuraFlowCheckpointConverter.ConvertedWeights weights = Fixture(half, shared);
        weights.T5.Remove("encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight");
        List<IDisposable> owned = [];
        Assert.Throws<KeyNotFoundException>(() => AuraFlowRecipe.LoadComponents(Config, weights, DType.F32, owned));
        using CompositeDisposable rollback = new([.. Enumerable.Reverse(owned)]);
        T5TextEncoder encoder = Assert.Single(owned.OfType<T5TextEncoder>());
        Tensor[] partial = encoder.EnumerateWeights().ToArray();
        Assert.Equal(2, partial.Length);
        rollback.Dispose();
        Assert.All(partial, AssertReleased);
        AssertReleased(weights.Transformer["pos_embed.pos_embed"]);
        Assert.Same(shared, weights.Transformer["register_tokens"]);
        Assert.Equal(2, shared.AsReadOnlySpan<float>().Length);
    }

    private static void AssertReleased(Tensor tensor) =>
        Assert.Throws<ObjectDisposedException>(() => tensor.AsReadOnlySpan<float>().Length);

    // Load only. These stand-ins exercise real cast and borrow decisions without running model kernels.
    private static AuraFlowCheckpointConverter.ConvertedWeights Fixture(Tensor half, Tensor shared)
    {
        Dictionary<string, Tensor> t5 = new() { ["shared.weight"] = half, ["encoder.final_layer_norm.weight"] = shared };
        for (int i = 0; i < T5TextEncoderConfig.PileT5Xl.NumLayers; i++)
        {
            string layer = $"encoder.block.{i}.layer.";
            t5[layer + "0.SelfAttention.relative_attention_bias.weight"] = half;
            t5[layer + "0.layer_norm.weight"] = shared;
            t5[layer + "1.layer_norm.weight"] = shared;
            foreach (string key in new[] { "q", "k", "v", "o" })
                t5[$"{layer}0.SelfAttention.{key}.weight"] = half;
            foreach (string key in new[] { "wi_0", "wi_1", "wo" })
                t5[$"{layer}1.DenseReluDense.{key}.weight"] = half;
        }
        return new AuraFlowCheckpointConverter.ConvertedWeights
        {
            Transformer = new()
            {
                ["pos_embed.proj.weight"] = shared, ["pos_embed.pos_embed"] = half, ["register_tokens"] = shared,
                ["time_step_proj.linear_1.weight"] = shared, ["time_step_proj.linear_1.bias"] = shared,
                ["time_step_proj.linear_2.weight"] = shared, ["time_step_proj.linear_2.bias"] = shared,
                ["context_embedder.weight"] = shared, ["norm_out.linear.weight"] = shared, ["proj_out.weight"] = shared,
            },
            T5 = t5,
            Vae = new() { ["copy"] = half, ["borrow"] = shared },
        };
    }
}
