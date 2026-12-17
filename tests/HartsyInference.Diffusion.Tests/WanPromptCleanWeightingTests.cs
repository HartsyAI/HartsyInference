using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The umT5 video families clean the prompt as their upstream does before the emphasis grammar is parsed.
/// The grammar comes only from what the user typed: weights, escapes and tags stay where they were, and brackets,
/// backslashes and colons the cleaning makes stay plain text.</summary>
public sealed class WanPromptCleanWeightingTests
{
    [Fact]
    public void CleanAndParse_KeepsWeightsEscapesAndTags()
    {
        const string prompt = "a  (red\tcar:1.3),\n“shiny” (wheels)  &amp; road \\(not a weight\\) <lora:x:0.8>";

        IReadOnlyList<WeightedSpan> spans = VideoRecipeUtils.CleanAndParse(prompt);

        Assert.Equal(
            [new("a ", 1f), new("red car", 1.3f), new(", \"shiny\" ", 1f), new("wheels", 1.1f),
                new(" & road (not a weight) <lora:x:0.8>", 1f)],
            spans);
    }

    [Fact]
    public void CleanAndParse_LeavesACleanPromptAsParseDoes()
    {
        const string prompt = "a (red:1.2) cat, (blue eyes), [background], <weight[1.5]:sky>";

        Assert.Equal(PromptWeighting.Parse(prompt), VideoRecipeUtils.CleanAndParse(prompt));
        Assert.Equal(prompt, PythonTextClean.PromptClean(prompt));
    }

    [Theory]
    [InlineData("一只（红色）的猫")]
    [InlineData("一只（红色：1.5）的猫")]
    [InlineData("&#40;red&#41; cat &#40;blue&#58;1.5&#41;")]
    [InlineData("a ＼（quiet） room")]
    public void CleanAndParse_KeepsBracketsTheCleaningMakesAsText(string prompt)
    {
        IReadOnlyList<WeightedSpan> spans = VideoRecipeUtils.CleanAndParse(prompt);

        Assert.False(PromptWeighting.HasWeights(spans));
        // The unweighted path tokenizes the joined text; it is upstream's cleaned prompt, whose ids the HF reference
        // fixture (Umt5HuggingFaceIdsTests) checks.
        Assert.Equal(PythonTextClean.PromptClean(prompt), PromptWeighting.Join(spans));
    }

    [Fact]
    public void CleanAndParse_TakesGrammarOnlyFromTypedCharacters()
    {
        // Typed ( ) weigh; full-width ones and an entity-made colon and backslash stay text.
        const string prompt = "(a) （b） \\(c\\) &#92;(x&#58;2) (d:1.5)";

        IReadOnlyList<WeightedSpan> spans = VideoRecipeUtils.CleanAndParse(prompt);

        Assert.Equal(
            [new("a", 1.1f), new(" (b) (c) \\", 1f), new("x:2", 1.1f), new(" ", 1f), new("d", 1.5f)],
            spans);
    }
}
