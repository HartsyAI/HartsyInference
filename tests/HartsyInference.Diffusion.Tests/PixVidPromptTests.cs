using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The PixVid recipe's prompt path against upstream's tokenizer (ftfy cleaning, then the google/umt5-xxl tokenizer), recorded by
/// <c>tests/python-reference/pixvid/dump_sampling.py tokens</c>. The encoder's numerics are not compared here.</summary>
public sealed class PixVidPromptTests
{
    public static TheoryData<string> Prompts()
    {
        TheoryData<string> names = [];
        foreach (JsonElement prompt in Recorded().GetProperty("prompts").EnumerateArray()) names.Add(prompt.GetProperty("name").GetString()!);
        return names;
    }

    [Theory]
    [MemberData(nameof(Prompts))]
    public void ThePromptsTokensAreUpstreams(string name)
    {
        JsonElement recorded = Recorded(), prompt = Prompt(recorded, name);
        string text = prompt.GetProperty("text").GetString()!;
        using T5Tokenizer tokenizer = Umt5();

        int[] tokens = PixVidRecipe.Tokenize(tokenizer, text);

        Assert.Equal(prompt.GetProperty("cleaned").GetString(), PythonTextClean.PromptClean(text));
        Assert.Equal(recorded.GetProperty("length").GetInt32(), tokens.Length);
        int[] expected = [.. prompt.GetProperty("ids").EnumerateArray().Select(id => id.GetInt32())];
        Assert.Equal(expected, tokens[..expected.Length]);
        Assert.All(tokens[expected.Length..], id => Assert.Equal(0, id));
    }

    [Fact]
    public void TheDefaultNegativePromptIsUpstreams() =>
        Assert.Equal(WanVideoRecipe.DefaultNegativePrompt, Prompt(Recorded(), "negative").GetProperty("text").GetString());

    /// <summary>Upstream's encoder zeroes the rows its attention mask hides (<c>masked_fill</c>, umt5/model.py); so does this path.</summary>
    [Fact]
    public void TheRowsPastThePromptAreZero()
    {
        JsonElement prompt = Prompt(Recorded(), "plain");
        int count = prompt.GetProperty("ids").GetArrayLength();
        using T5Tokenizer tokenizer = Umt5();
        using Tensor features = new(new TensorShape(WanVideoRecipe.TokenLength, 2), DType.F32);
        features.AsSpan<float>().Fill(1f);

        // The attention mask is 1 where a token is real and 0 on padding (id 0), as the encoder's own mask is.
        int[] tokens = PixVidRecipe.Tokenize(tokenizer, prompt.GetProperty("text").GetString());
        EncoderPaddingRows.Zero(features, Array.ConvertAll(tokens, id => id == 0 ? 0 : 1));

        Assert.All(features.AsReadOnlySpan<float>()[..(2 * count)].ToArray(), value => Assert.Equal(1f, value));
        Assert.All(features.AsReadOnlySpan<float>()[(2 * count)..].ToArray(), value => Assert.Equal(0f, value));
    }

    [Fact]
    public void ATagLeavesNoWeightSyntaxInTheText()
    {
        using T5Tokenizer tokenizer = Umt5();

        Assert.Equal(PixVidRecipe.Tokenize(tokenizer, "a red fox"), PixVidRecipe.Tokenize(tokenizer, "a <weight[1.5]:red> fox"));
    }

    // The ids VideoRecipeUtils.LoadUmt5 asks for: upstream loads the tokenizer with AutoTokenizer.
    private static T5Tokenizer Umt5() => T5Tokenizer.CreateUmt5(WanVideoRecipe.TokenLength, SentencePieceIdOptions.HuggingFaceFast);

    private static JsonElement Prompt(JsonElement recorded, string name) =>
        recorded.GetProperty("prompts").EnumerateArray().Single(prompt => prompt.GetProperty("name").GetString() == name);

    private static JsonElement Recorded() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(PixVidReference.FixtureDirectory, "tokens.json"))).RootElement;
}
