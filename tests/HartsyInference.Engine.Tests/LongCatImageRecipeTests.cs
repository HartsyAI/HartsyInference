using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The LongCat-Image recipe's ledger: its registry entry and upstream-derived defaults, and the prompt builder that
/// reproduces diffusers' <c>split_quotation</c> and <c>_encode_prompt</c> (per-character quoted text, 512 tokens, pad ids).</summary>
public sealed class LongCatImageRecipeTests
{
    [Fact]
    public void Registry_ResolvesTheLongCatImageRecipe_WithSwarmUiDefaults()
    {
        IArchitectureRecipe? recipe = RecipeRegistry.Resolve("longcat-image");

        Assert.IsType<LongCatImageRecipe>(recipe);
        Assert.Equal(20, recipe!.Defaults.Steps);
        Assert.Equal(4.0f, recipe.Defaults.CfgScale);
        Assert.Equal(1024, recipe.Defaults.Width);
        Assert.Equal(1024, recipe.Defaults.Height);
        Assert.Same(LongCatImageVariants.Catalog, recipe.Variants);
        Assert.Equal("separate", recipe.Prompt!.Negative);
    }

    [Fact]
    public void TheTransformerConfigIsTheReleasedLongCatShape()
    {
        FluxConfig config = FluxConfig.LongCatImage;

        Assert.Equal((10, 20, 3072, 24), (config.Depth, config.DepthSingleBlocks, config.HiddenSize, config.NumHeads));
        Assert.Equal(3584, config.ContextInDim);
        Assert.False(config.PooledVector);
        Assert.False(config.GuidanceEmbed);
        Assert.Equal(FluxPositionIdLayout.LongCat, config.PositionIds);
        Assert.Equal(128, config.AxesDim.Sum());
    }

    [Fact]
    public void SplitQuotation_MatchesTheDiffusersDocstringExample()
    {
        List<(string Text, bool Quoted)> parts = LongCatImagePrompt.SplitQuotation("Please write 'Hello' on the blackboard for me.");

        Assert.Equal([("Please write ", false), ("'Hello'", true), (" on the blackboard for me.", false)], parts);
    }

    [Theory]
    [InlineData("a dog's toy and the cat's bowl")]
    [InlineData("it's fine, isn't it")]
    public void SplitQuotation_LeavesWordInternalApostrophesAlone(string prompt)
    {
        Assert.Equal([(prompt, false)], LongCatImagePrompt.SplitQuotation(prompt));
    }

    [Fact]
    public void SplitQuotation_ReadsEveryQuotePair_AndKeepsAnApostropheInsideAQuote()
    {
        List<(string Text, bool Quoted)> parts = LongCatImagePrompt.SplitQuotation("sign \"OPEN\" and “你好” then ‘hi’ then 'don't'");

        Assert.Equal(
        [
            ("sign ", false), ("\"OPEN\"", true), (" and ", false), ("“你好”", true), (" then ", false),
            ("‘hi’", true), (" then ", false), ("'don't'", true),
        ], parts);
    }

    [Fact]
    public void SplitQuotation_LeavesAnUnclosedQuoteAsPlainText()
    {
        Assert.Equal([("say 'hello", false)], LongCatImagePrompt.SplitQuotation("say 'hello"));
    }

    [Fact]
    public void Build_TokenizesQuotedTextOneCharacterAtATime_AndPadsToFiveHundredTwelveRows()
    {
        using Qwen3Tokenizer tokenizer = new(maxLength: LongCatImagePrompt.MaxTokens);
        LongCatImagePromptTokens plain = LongCatImagePrompt.Build(tokenizer, "Hello world");
        LongCatImagePromptTokens quoted = LongCatImagePrompt.Build(tokenizer, "\"Hello\"");

        Assert.Equal(plain.DropIndex + LongCatImagePrompt.MaxTokens, plain.TokenIds.Length);
        Assert.Equal(quoted.DropIndex + LongCatImagePrompt.MaxTokens, quoted.TokenIds.Length);
        // "Hello" is one BPE token on its own; inside quotes each of the five letters and both quote marks is its own.
        Assert.Equal(quoted.DropIndex + 7, quoted.ValidLength);
        int[] expected = [.. new[] { "\"", "H", "e", "l", "l", "o", "\"" }.SelectMany(c => tokenizer.EncodeRaw(c))];
        Assert.Equal(expected, quoted.TokenIds[quoted.DropIndex..quoted.ValidLength]);
        Assert.All(quoted.TokenIds[quoted.ValidLength..], id => Assert.Equal(tokenizer.PadTokenId, id));
        Assert.True(plain.ValidLength < quoted.ValidLength + 2);
    }

    [Fact]
    public void Build_StartsWithTheImageCaptioningSystemPrompt_AndTruncatesLongPrompts()
    {
        using Qwen3Tokenizer tokenizer = new(maxLength: LongCatImagePrompt.MaxTokens);
        LongCatImagePromptTokens empty = LongCatImagePrompt.Build(tokenizer, "");
        LongCatImagePromptTokens longPrompt = LongCatImagePrompt.Build(tokenizer, string.Join(' ', Enumerable.Repeat("a brightly coloured parrot", 400)));

        Assert.Equal(Qwen3Tokenizer.ImStartId, empty.TokenIds[0]);
        Assert.Equal(empty.DropIndex, empty.ValidLength);
        Assert.Equal(longPrompt.DropIndex + LongCatImagePrompt.MaxTokens, longPrompt.ValidLength);
        Assert.Equal(longPrompt.ValidLength, longPrompt.TokenIds.Length);
        Assert.Equal(1, longPrompt.Padding.PaddedPosition);
        Assert.Equal(longPrompt.ValidLength, longPrompt.Padding.ValidLength);
    }

    [Theory]
    [InlineData("edit", "edit")]
    [InlineData("edit-turbo", "edit-turbo")]
    [InlineData("dev", "dev")]
    [InlineData("longcat-image", "base")]
    public void AHintSelectsTheVariant(string hint, string expected)
    {
        Assert.Equal(expected, ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(null, [hint])).Id);
    }

    [Theory]
    [InlineData("longcat_image_bf16.safetensors", "base")]
    [InlineData("longcat_image_edit_bf16.safetensors", "edit")]
    [InlineData("longcat_image_edit_turbo_bf16.safetensors", "edit-turbo")]
    [InlineData("LongCat-Image-Dev.safetensors", "dev")]
    public void TheFileNameDecidesLast(string file, string expected)
    {
        // An empty safetensors header: the name is the only evidence.
        string folder = Directory.CreateTempSubdirectory("longcat-variant-").FullName;
        string path = Path.Combine(folder, file);
        byte[] header = [2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'}'];
        File.WriteAllBytes(path, header);
        try
        {

            Assert.Equal(expected, ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(path, [])).Id);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Theory]
    [InlineData("longcat-image", false)]
    [InlineData("dev", false)]
    [InlineData("edit", true)]
    [InlineData("edit-turbo", true)]
    public void OnlyTheEditBuildsDeclareReferenceEditing(string hint, bool refEdit)
    {
        LongCatImageRecipe recipe = new();
        ResolvedModelVariant variant = ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(null, [hint]));

        Assert.Equal(refEdit, recipe.SupportsFor(variant).HasFlag(ImageFeatures.RefEdit));
        Assert.Equal(refEdit, LongCatImageVariants.IsEdit(variant));
    }

    [Fact]
    public void TheEditBuildsCarryUpstreamDefaultsAndTheTurboHasNoNegative()
    {
        LongCatImageRecipe recipe = new();
        ResolvedModelVariant edit = ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(null, ["edit"]));
        ResolvedModelVariant turbo = ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(null, ["edit-turbo"]));

        Assert.Equal((50, 4.5f), (recipe.DefaultsFor(edit).Steps, recipe.DefaultsFor(edit).CfgScale));
        Assert.Equal((8, 1.0f), (recipe.DefaultsFor(turbo).Steps, recipe.DefaultsFor(turbo).CfgScale));
        Assert.Equal("none", recipe.PromptFor(turbo)!.Negative);
        Assert.Equal("separate", recipe.PromptFor(edit)!.Negative);
        Assert.True(LongCatImageVariants.IsTurbo(turbo));
        Assert.True(recipe.Matches("longcat-image-edit") && recipe.Matches("longcat-image-edit-turbo"));
    }

    // Expected sizes from diffusers' calculate_dimensions (area 1024*1024, each side rounded up to a multiple of 16), computed in Python.
    [Theory]
    [InlineData(1024, 1024, 1024, 1024)]
    [InlineData(1920, 1080, 1376, 768)]
    [InlineData(1080, 1920, 768, 1376)]
    [InlineData(640, 480, 1184, 896)]
    [InlineData(512, 768, 848, 1264)]
    [InlineData(333, 777, 672, 1568)]
    public void TheEditSizeIsDiffusersCalculateDimensions(int sourceW, int sourceH, int width, int height)
    {
        Assert.Equal((width, height), LongCatImageEditReference.Dimensions(sourceW, sourceH));
    }

    [Fact]
    public void BuildEdit_KeepsTheVisionRowsAheadOfThePromptRows()
    {
        using Qwen3Tokenizer tokenizer = new(maxLength: LongCatImagePrompt.MaxTokens);
        LongCatImagePromptTokens tokens = LongCatImagePrompt.BuildEdit(tokenizer, "Make the cat a dog", visionTokenCount: 6);

        int start = tokens.DropIndex;
        Assert.Equal(Qwen25VlMultimodalEncoder.VisionStartId, tokens.TokenIds[start]);
        Assert.Equal(Enumerable.Repeat(Qwen25VlMultimodalEncoder.ImageTokenId, 6), tokens.TokenIds[(start + 1)..(start + 7)]);
        Assert.Equal(Qwen25VlMultimodalEncoder.VisionEndId, tokens.TokenIds[start + 7]);
        // The drop stops at the vision start, so the kept rows are start, 6 placeholders, end and then the 512 prompt rows.
        Assert.Equal(start + 8 + LongCatImagePrompt.MaxTokens, tokens.TokenIds.Length);
        int[] prompt = [.. tokenizer.EncodeRaw("Make the cat a dog")];
        Assert.Equal(prompt, tokens.TokenIds[(start + 8)..(start + 8 + prompt.Length)]);
        Assert.Equal(start + 8 + prompt.Length, tokens.ValidLength);
        Assert.All(tokens.TokenIds[tokens.ValidLength..], id => Assert.Equal(tokenizer.PadTokenId, id));
        Assert.Throws<ArgumentOutOfRangeException>(() => LongCatImagePrompt.BuildEdit(tokenizer, "x", 0));
    }

    [Theory]
    [InlineData("edit-turbo", 4.5f, 1f)]
    [InlineData("edit-turbo", 1f, 1f)]
    [InlineData("edit", 4.5f, 4.5f)]
    [InlineData("longcat-image", 4f, 4f)]
    public void OnlyTheTurboClampsCfgToOne(string hint, float requested, float expected)
    {
        ResolvedModelVariant variant = ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(null, [hint]));

        Assert.Equal(expected, LongCatImageRecipePipeline.EffectiveCfg(variant, requested));
    }

    [Fact]
    public void AVariantGuessedFromTheFileNameOrTheDefaultIsWarnedAboutAndAHintIsNot()
    {
        ResolvedModelVariant hinted = ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(null, ["edit"]));
        ResolvedModelVariant guessed = ModelVariantResolver.Resolve(LongCatImageVariants.Catalog, new ModelVariantEvidence(null, []));

        Assert.Null(LongCatImageRecipe.GuessWarning("longcat_image_edit_bf16.safetensors", hinted));
        string? warning = LongCatImageRecipe.GuessWarning("renamed.safetensors", guessed);
        Assert.NotNull(warning);
        Assert.Contains("renamed.safetensors", warning);
        Assert.Contains("LongCat-Image", warning);
        Assert.Contains("-m longcat-image:base", warning);
        Assert.Contains(":edit-turbo", warning);
    }
}
