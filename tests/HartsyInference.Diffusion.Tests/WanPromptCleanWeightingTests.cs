using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The umT5 video families clean the prompt as their upstream does before the emphasis grammar is parsed;
/// the cleaning must leave the weights, escapes and tags the grammar reads where they were.</summary>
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
}
