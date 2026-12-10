using System.Text.Json;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>What surrounds FLUX.3's prompt upsampler, against BFL's own code. <c>flux3_upsampler_rules.json</c> is written by
/// <c>tests/python-reference/dump_flux3_upsampler_reference.py</c>.</summary>
public sealed class Flux3PromptUpsamplerTests
{
    /// <summary>The upsampler's folder, and the prompt ids the dump script wrote from it.</summary>
    private const string FolderVariable = "HARTSY_FLUX3_UPSAMPLER_DIR", IdsVariable = "HARTSY_FLUX3_UPSAMPLER_IDS";

    private static readonly JsonElement Rules = JsonDocument.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "Fixtures", "Flux3", "flux3_upsampler_rules.json"))).RootElement;

    [Fact]
    public void BoxInput_AndReconciledAnswer_MatchBfl()
    {
        foreach (JsonElement row in Rules.GetProperty("inputs").EnumerateArray())
            Assert.Equal(Text(row, "text"), Flux3BoxTable.UpsamplingInput(Text(row, "prompt"), Text(row, "table")));
        foreach (JsonElement row in Rules.GetProperty("reconciled").EnumerateArray())
            Assert.Equal(Text(row, "result"), Flux3BoxTable.Reconcile(Text(row, "answer"), Text(row, "table")));
    }

    [Fact]
    public void FinishedPrompt_IsRecognizedAsBflDoes()
    {
        foreach (JsonElement row in Rules.GetProperty("finished").EnumerateArray())
            Assert.Equal(row.GetProperty("finished").GetBoolean(), Flux3BoxTable.IsFinished(Text(row, "prompt")));
    }

    [Fact]
    public void ReferenceSize_MatchesBfl()
    {
        foreach (JsonElement row in Rules.GetProperty("sizes").EnumerateArray())
        {
            JsonElement size = row.GetProperty("size"), read = row.GetProperty("read");
            Assert.Equal((read[0].GetInt32(), read[1].GetInt32()),
                Flux3PromptUpsampler.ReferenceSize(size[0].GetInt32(), size[1].GetInt32(), row.GetProperty("references").GetInt32()));
        }
        Assert.Throws<ArgumentException>(() => Flux3PromptUpsampler.ReferenceSize(4020, 20, 1));
    }

    [Fact]
    public void PresencePenalty_IsSubtractedOncePerToken()
    {
        SamplerChain sampler = SamplerChain.FromSteps([new PresencePenaltyStep(1.5f)], greedy: true, seed: 0);
        List<int> history = [];
        float[] logits = [3f, 2f, 1.8f];
        Assert.Equal(0, sampler.Next((float[])logits.Clone(), history));
        history.Add(0);
        Assert.Equal(1, sampler.Next((float[])logits.Clone(), history));
        history.AddRange([1, 0, 0]);
        // 3 - 1.5 = 1.5 however often token 0 was written, so the unseen token 2 wins.
        Assert.Equal(2, sampler.Next((float[])logits.Clone(), history));
        Assert.Equal(0, sampler.Next([3.4f, 2f, 1.8f], history));
    }

    [Fact]
    public void OnlyFlux3HasAnUpsampler()
    {
        Assert.Throws<NotSupportedException>(() => PromptUpsamplingStage.ResolveFolder(new ChromaRecipe(), PromptUpsamplingStage.DefaultName));
        DirectoryNotFoundException missing = Assert.Throws<DirectoryNotFoundException>(() =>
            PromptUpsamplingStage.ResolveFolder(new Flux3Recipe(), Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"))));
        Assert.Contains("black-forest-labs/flux-3-image-klein-pup", missing.Message, StringComparison.Ordinal);
    }

    /// <summary>Every mode's prompt, token for token, through the release's own tokenizer and chat template.</summary>
    [UpsamplerFolderFact]
    [Trait("Category", "Integration")]
    public void PromptIds_MatchTheReleasedTemplate()
    {
        string folder = Environment.GetEnvironmentVariable(FolderVariable)!;
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(folder);
        (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(folder, HfStopIds.Read(folder, null), bos, eos, hfWhitespace: true);
        Dictionary<string, string> systems = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(Path.Combine(folder, "system_prompts.json")))!;
        using JsonDocument dumped = JsonDocument.Parse(File.ReadAllText(Environment.GetEnvironmentVariable(IdsVariable)!));
        foreach (JsonElement row in dumped.RootElement.EnumerateArray())
        {
            int[] images = [.. row.GetProperty("image_tokens").EnumerateArray().Select(count => count.GetInt32())];
            int[] expected = [.. row.GetProperty("ids").EnumerateArray().Select(id => id.GetInt32())];
            Assert.Equal(expected, Flux3PromptUpsampler.PromptIds(tokenizer, template, systems, Text(row, "request"), row.GetProperty("boxes").GetString(),
                images.Length > 0, images));
        }
    }

    private static string Text(JsonElement row, string name) => row.GetProperty(name).GetString()!;

    private sealed class UpsamplerFolderFactAttribute : FactAttribute
    {
        public UpsamplerFolderFactAttribute()
        {
            if (!Directory.Exists(Environment.GetEnvironmentVariable(FolderVariable)) || !File.Exists(Environment.GetEnvironmentVariable(IdsVariable)))
                Skip = $"SKIPPED: {FolderVariable} and {IdsVariable} do not name the upsampler folder and its dumped ids; the real-tokenizer check did not run.";
        }
    }
}
