using System.Text.Json;
using HartsyInference.Diffusion.Prompting.Dialects;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.LLM.Sampling;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary><see cref="Ideogram46Captions"/> and <see cref="Ideogram46MagicPrompt"/> against the reference's caption verifier and magic prompt helpers. No language model runs. Regenerate the fixture with
/// <c>tests/python-reference/dump_ideogram46_captions.py</c>.</summary>
public sealed class Ideogram46CaptionTests
{
    private static readonly JsonElement Fixture = JsonDocument.Parse(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ideogram46", "captions.json"))).RootElement;

    /// <summary>The wording differs, so the number of problems per caption is what has to match.</summary>
    [Fact]
    public void EveryCaptionHasAsManyProblemsAsTheReferenceFinds()
    {
        List<string> wrong = [];
        int cases = 0;
        foreach (JsonProperty entry in Fixture.GetProperty("verify").EnumerateObject())
        {
            IReadOnlyList<string> issues = Ideogram46Captions.Verify(entry.Value.GetProperty("caption").GetString()!);
            int expected = entry.Value.GetProperty("issues").GetArrayLength();
            if (issues.Count != expected)
                wrong.Add($"{entry.Name}: {issues.Count} [{string.Join(" | ", issues)}], the reference finds {expected} {entry.Value.GetProperty("issues")}");
            cases++;
        }
        Assert.True(wrong.Count == 0, string.Join(Environment.NewLine, wrong));
        Assert.True(cases > 35);
    }

    [Fact]
    public void AnswersAreShapedAsTheReferenceShapesThem()
    {
        foreach (JsonProperty entry in Fixture.GetProperty("responses").EnumerateObject())
        {
            string text = entry.Value.GetProperty("text").GetString()!;
            AssertShaped(entry, "caption", () => Ideogram46Captions.ParseCaption(text));
            AssertShaped(entry, "brief", () => Ideogram46Captions.ParseBrief(text));
            AssertShaped(entry, "instruction", () => Ideogram46Captions.ParseInstruction(text));
        }
    }

    [Fact]
    public void UserTurnsMatchTheReference()
    {
        foreach (JsonProperty entry in Fixture.GetProperty("aspect").EnumerateObject())
        {
            int[] size = [.. entry.Name.Split('x').Select(int.Parse)];
            Assert.Equal(entry.Value.GetString(), Ideogram46Captions.AspectRatio(size[0], size[1]));
        }
        Assert.Equal(Fixture.GetProperty("text_turn").GetString(), Ideogram46Captions.TextToImageTurn(1920, 1080, "a fox"));
        Assert.Equal(Fixture.GetProperty("edit_turn").GetString(), Ideogram46Captions.EditTurn("make it red", [(1000, 750), (1024, 1536)]));
    }

    [Fact]
    public void OnlyABraceMakesAPromptJson()
    {
        Assert.True(Ideogram46Captions.IsJson("\n  {\"a\":1}"));
        Assert.False(Ideogram46Captions.IsJson("a fox {running}"));
        Assert.False(Ideogram46Captions.IsJson(""));
    }

    [Fact]
    public void TheMagicPromptMakesTheCallsItWasTrainedOn()
    {
        Dictionary<string, string> system = new() { ["text_to_image_brief"] = "B", ["text_to_image_caption"] = "C", ["image_to_image"] = "E" };
        List<(string System, string User)> calls = [];
        string caption = Ideogram46MagicPrompt.Run(system, "a fox", 1920, 1080, [], (prompt, user) =>
        {
            calls.Add((prompt, user));
            return prompt == "B" ? "{\"aspect_ratio\":\"16:9\",\"prompt\":\"subject: fox\"}" : "```json\n{\"aspect_ratio\": \"16:9\", \"high_level_description\": \"fox\"}\n```";
        });
        Assert.Equal([("B", "Aspect ratio: 16:9\nPrompt: a fox"), ("C", "Aspect ratio: 16:9\nPrompt: subject: fox")], calls);
        Assert.Equal("{\"high_level_description\":\"fox\"}", caption);

        calls.Clear();
        string edit = Ideogram46MagicPrompt.Run(system, "make it red", 1000, 750, [(1000, 750), (1024, 1536)], (prompt, user) =>
        {
            calls.Add((prompt, user));
            return "{\"target_canvas\":{},\"instruction_caption\":{\"high_level_instruction\":\"red\"}}";
        });
        Assert.Equal([("E", Fixture.GetProperty("edit_turn").GetString()!)], calls);
        Assert.Equal("{\"instruction_caption\":{\"high_level_instruction\":\"red\"}}", edit);
        Assert.Throws<InvalidDataException>(() => Ideogram46MagicPrompt.Run(system, "a fox", 1024, 1024, [], (_, _) => "Sure!"));
    }

    [Fact]
    public void TheAdaptersOwnSettingsAreRead()
    {
        SamplingOptions sampling = Ideogram46MagicPrompt.ReadSampling("{\"do_sample\":true,\"temperature\":0.7,\"top_k\":20,\"top_p\":0.8,\"repetition_penalty\":1.05}");
        Assert.Equal((false, 0.7f, 20, 0.8f, 1.05f), (sampling.Greedy, sampling.Temperature, sampling.TopK, sampling.TopP, sampling.RepetitionPenalty));
        Assert.True(Ideogram46MagicPrompt.ReadSampling("{}").Greedy);
        Assert.Throws<InvalidDataException>(() => Ideogram46MagicPrompt.ReadSystemPrompts("{\"image_to_image\":{\"text\":\"E\"}}"));

        Qwen3VlConfig config = Qwen3VlConfig.FromJson(JsonDocument.Parse(Ideogram46MagicPrompt.Qwen3Vl8BConfig).RootElement);
        Assert.Equal((36, 4096, 151936, 3), (config.Text.NumLayers, config.Text.HiddenSize, config.Text.VocabSize, config.DeepstackLayers));
    }

    private static void AssertShaped(JsonProperty entry, string kind, Func<string> parse)
    {
        string? expected = entry.Value.GetProperty(kind).GetString();
        if (expected is null) Assert.Throws<InvalidDataException>(parse);
        else Assert.Equal(expected, parse());
    }
}
