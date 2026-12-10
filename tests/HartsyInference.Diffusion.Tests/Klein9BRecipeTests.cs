using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>What the FLUX.2 recipe decides for the two Klein 9B builds: which one a checkpoint is, the sampling and features each
/// declares, and how a prompt reaches the encoder. No weights are read.</summary>
public sealed class Klein9BRecipeTests
{
    [Theory]
    [InlineData("flux-2-klein-9b", null, "klein-9b")]
    [InlineData("flux-2-klein-9b-fp8", null, "klein-9b")]
    [InlineData("flux-2-klein-base-9b", null, "klein-base-9b")]
    [InlineData("flux-2-klein-base-9b-fp8", null, "klein-base-9b")]
    // SwarmUI has one class for both 9B files, so its hint must not turn the base file into the distilled build.
    [InlineData("flux-2-klein-base-9b", "flux.2-klein-9b", "klein-base-9b")]
    [InlineData("flux-2-klein-9b", "flux.2-klein-9b", "klein-9b")]
    [InlineData("model", "flux2-klein-base-9b", "klein-base-9b")]
    [InlineData("model", "flux2-klein-9b", "klein-9b")]
    [InlineData("model", null, "klein-9b")]
    [InlineData("OVB-9B-zeroshot", "flux.2-klein-9b", "open-vision-banana-9b")]
    public void AFourThousandWideCheckpointIsTheBuildItsNameOrHintSays(string fileName, string? hint, string expected)
    {
        ResolvedModelVariant variant = ModelVariantResolver.Classify(Flux2Variants.Catalog, Probe(4096, fileName), [hint]);

        Assert.Equal(expected, variant.Id);
    }

    [Fact]
    public void ABaseNameOnFourBillionWeightsStaysKleinFourB()
    {
        Assert.Equal("klein-4b",
            ModelVariantResolver.Classify(Flux2Variants.Catalog, Probe(3072, "flux-2-klein-base-9b"), ["flux2-klein-base-9b"]).Id);
    }

    /// <summary>The values of <c>transformer/config.json</c> in both BFL 9B repos.</summary>
    [Fact]
    public void BothBuildsHaveTheReleasedTransformerConfig()
    {
        foreach (ModelVariant build in new[] { Flux2Variants.Klein9B, Flux2Variants.KleinBase9B })
        {
            Flux2Config config = Flux2Variants.ConfigFor(Resolved(build));

            Assert.Equal((4096, 32, 128, 8, 24), (config.HiddenSize, config.NumHeads, config.HeadDim, config.Depth, config.DepthSingleBlocks));
            Assert.Equal((128, 128, 12288, 3.0f), (config.InChannels, config.OutChannels, config.ContextInDim, config.MlpRatio));
            Assert.Equal([32, 32, 32, 32], config.AxesDim);
            Assert.Equal((2000f, 256, false), ((float)config.Theta, config.TimestepChannels, config.GuidanceEmbed));
        }
    }

    [Fact]
    public void EachBuildDeclaresItsOwnSamplingAndBothDeclareReferenceEditing()
    {
        Flux2Recipe recipe = new();
        ResolvedModelVariant distilled = Resolved(Flux2Variants.Klein9B), basis = Resolved(Flux2Variants.KleinBase9B);

        Assert.Equal((8, 1.0f), (recipe.DefaultsFor(distilled).Steps, recipe.DefaultsFor(distilled).CfgScale));
        Assert.Equal((50, 4.0f), (recipe.DefaultsFor(basis).Steps, recipe.DefaultsFor(basis).CfgScale));
        foreach (ResolvedModelVariant build in new[] { distilled, basis })
        {
            Assert.Equal(ImageFeatures.RefEdit | ImageFeatures.Lora, recipe.SupportsFor(build));
            Assert.Equal(PromptWeightingMode.CondScale, recipe.PromptWeightingFor(build));
        }
        Assert.Equal(recipe.Supports, recipe.SupportsFor(Resolved(Flux2Variants.Klein4B)));
    }

    /// <summary>The catalog pairs BFL's own file, pinned by hash, with the Qwen3-8B encoder the recipe loads, and its id alone picks the build: the
    /// two files cannot be told apart once they are renamed.</summary>
    [Theory]
    [InlineData("flux2-klein-9b", "klein-9b")]
    [InlineData("flux2-klein-base-9b", "klein-base-9b")]
    public void TheCatalogIdResolvesToItsBuildAndItsFiles(string id, string build)
    {
        CatalogEntry entry = ModelCatalog.Find(id) ?? throw new InvalidOperationException($"{id} is not in the catalog.");
        ModelAsset transformer = Assert.Single(entry.Assets, asset => asset.Role == "transformer");

        Assert.Same(RecipeRegistry.Resolve("flux2"), RecipeRegistry.Resolve(id));
        Assert.Equal(build, ModelVariantResolver.Classify(Flux2Variants.Catalog, Probe(4096, "renamed"), [id]).Id);
        Assert.StartsWith("black-forest-labs/", transformer.Repo);
        Assert.Equal(64, transformer.Sha256?.Length);
        Assert.Equal(40, transformer.Revision?.Length);
        Assert.All(SideModels.Qwen3_8B_Fp8.Files, file => Assert.Contains(file, entry.Assets));
        Assert.Contains(SideModels.Flux2Vae, entry.Assets);
    }

    /// <summary>A plain Klein prompt is the ids and the padding layout the verbatim path sends, which is diffusers' call; emphasis changes the
    /// ids to the bare text's and hands the weights on, right-aligned with the padded sequence.</summary>
    [Fact]
    public void APlainPromptMatchesTheVerbatimOneAndAnEmphasizedOneCarriesItsWeights()
    {
        using Qwen3Tokenizer tokenizer = new(maxLength: 512);
        Flux2EditRecipePipeline klein = Klein(tokenizer);

        IrisZPrompt plain = klein.TokenizeWeighted("a red fox in the snow");
        IrisZPrompt weighted = klein.TokenizeWeighted("a (red fox:1.5) in the snow");
        IrisZPrompt verbatim = klein.Tokenize("a red fox in the snow");

        Assert.Equal(verbatim.Tokens, plain.Tokens);
        Assert.Equal(verbatim.ValidLength, plain.ValidLength);
        Assert.Equal(TextEncoderPadding.SequentialPositions(plain.ValidLength), plain.Padding);
        Assert.Null(plain.Weights);
        float[] weights = weighted.Weights!.Weights;
        Assert.Equal(512, weights.Length);
        Assert.Contains(1.5f, weights);
        Assert.All(weights[weighted.ValidLength..], w => Assert.Equal(1f, w));
    }

    [Fact]
    public void AStrengthBasedImageToImageIsRefusedByTheBuildsName()
    {
        using Qwen3Tokenizer tokenizer = new(maxLength: 512);
        ImageRequest request = new()
        {
            Prompt = "a fox",
            Img2Img = new Img2Img { InitImage = new ImageData { Rgb = new byte[16 * 16 * 3], Width = 16, Height = 16 }, Mode = Img2ImgMode.Denoise },
        };

        NotSupportedException refused = Assert.Throws<NotSupportedException>(() =>
            Klein(tokenizer).Generate(request, new ImageEffectiveSettings { Width = 16, Height = 16, Steps = 4, CfgScale = 1f }, null, CancellationToken.None));

        Assert.Contains("FLUX.2 Klein 9B", refused.Message);
    }

    [Fact]
    public void ARegionTagIsRefusedRatherThanReadAsProse()
    {
        using Qwen3Tokenizer tokenizer = new(maxLength: 512);
        ImageRequest request = new() { Prompt = "a street <region:0,0,0.5,1>a red car" };

        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => Klein(tokenizer).Generate(request,
            new ImageEffectiveSettings { Width = 16, Height = 16, Steps = 4, CfgScale = 1f }, null, CancellationToken.None));

        Assert.Contains("regional", refused.Message);
    }

    private static Flux2EditRecipePipeline Klein(Qwen3Tokenizer tokenizer) => new(null!, tokenizer, "klein-9b", null!, [])
    {
        Family = Flux2Variants.Klein9B.DisplayName,
        PromptTokenizer = new Flux2PromptTokenizer(Flux2Config.Klein9B, tokenizer, null, ""),
    };

    private static ResolvedModelVariant Resolved(ModelVariant variant) => new("flux2", variant, ModelVariantSource.Structure, "test");

    private static CheckpointProbe Probe(int hidden, string fileName)
    {
        Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal) { ["img_in.weight"] = new TensorShape(hidden, 128) };
        return new CheckpointProbe(new HashSet<string>(shapes.Keys, StringComparer.Ordinal), shapes, new Dictionary<string, string>(), [fileName]);
    }
}
