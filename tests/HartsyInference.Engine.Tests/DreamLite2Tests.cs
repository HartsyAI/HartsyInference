using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests;

public sealed class DreamLite2Tests
{
    [Theory]
    [InlineData("base", 20, 7.5f)]
    [InlineData("mobile", 4, 1f)]
    public void VariantSelectsGuidanceAndSteps(string variant, int steps, float cfg)
    {
        string id = $"dreamlite2-{variant}";
        DreamLite2Recipe recipe = Assert.IsType<DreamLite2Recipe>(RecipeRegistry.Resolve(id));
        CheckpointProbe probe = CheckpointProbe.Empty with { FileNames = ["diffusion_pytorch_model", "transformer", id] };
        ResolvedModelVariant resolved = ModelVariantResolver.Classify(recipe.Variants, probe, []);
        Assert.Equal(variant, resolved.Id);
        ImageDefaults defaults = recipe.DefaultsFor(resolved);
        Assert.Equal(steps, defaults.Steps);
        Assert.Equal(cfg, defaults.CfgScale);
        Assert.Equal("CC BY-NC 4.0", ModelCatalog.Find(id)!.Licence);
        Assert.Empty(SamplingCapabilities.ForImage(id).Samplers);
    }

    [Fact]
    public void ExplicitModelIdsResolveWithoutVariantFolderNames()
    {
        DreamLite2Recipe recipe = new();
        CheckpointProbe probe = CheckpointProbe.Empty with { FileNames = ["diffusion_pytorch_model", "transformer"] };
        foreach (string variant in new[] { "base", "mobile" })
        {
            ResolvedModelVariant resolved = ModelVariantResolver.Classify(recipe.Variants, probe, [$"dreamlite2-{variant}"]);
            Assert.Equal(variant, resolved.Id);
            Assert.Equal(ModelVariantSource.CallerHint, resolved.Source);
        }
    }

    [Fact]
    public void DetectionRequiresBothWingsAndMiddle()
    {
        string[] keys = ["dl2_patch_embed.weight", "dl2_down_blocks_L0.0.dwconv.weight",
            "transformer_blocks.0.attn1.to_q.weight", "dl2_unpatch.weight"];
        Assert.Equal(ModelArchitecture.DreamLite2, ModelArchitectureDetector.Detect(keys));
        Assert.NotEqual(ModelArchitecture.DreamLite2, ModelArchitectureDetector.Detect(keys[..3]));
    }

    [Fact]
    public void QuantUsesItsOwnFileAndSiblingComponents()
    {
        string root = Path.GetFullPath("DreamLite2-mobile");
        string file = Path.Combine(root, "transformer", "DreamLite2-mobile-mixed-Q4_K_M.gguf");
        Assert.Equal((root, file), DreamLite2Recipe.ResolvePaths(file));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SelfAttentionPacksOnlyBiasFreeProjectionsInQkvOrder(bool bias)
    {
        const string prefix = "transformer_blocks.0.attn1.";
        using Tensor q = new(new TensorShape(1, 2), DType.F32);
        using Tensor k = new(q.Shape, DType.F32);
        using Tensor v = new(q.Shape, DType.F32);
        q.AsSpan<float>().Fill(1);
        k.AsSpan<float>().Fill(2);
        v.AsSpan<float>().Fill(3);
        Dictionary<string, Tensor> weights = new()
        {
            [prefix + "to_q.weight"] = q, [prefix + "to_k.weight"] = k, [prefix + "to_v.weight"] = v,
        };
        if (bias) weights.Add(prefix + "to_v.bias", v);
        List<IDisposable> owned = [];
        try
        {
            DreamLite2Recipe.FuseSelfAttention(weights, owned);
            if (bias)
            {
                Assert.Empty(owned);
                Assert.Same(q, weights[prefix + "to_q.weight"]);
                return;
            }
            Tensor packed = Assert.IsType<Tensor>(Assert.Single(owned));
            Assert.Same(packed, Assert.Single(weights).Value);
            Assert.Equal(new Half[] { (Half)1, (Half)1, (Half)2, (Half)2, (Half)3, (Half)3 }, packed.AsSpan<Half>().ToArray());
        }
        finally
        {
            foreach (IDisposable item in owned) item.Dispose();
        }
    }
}
