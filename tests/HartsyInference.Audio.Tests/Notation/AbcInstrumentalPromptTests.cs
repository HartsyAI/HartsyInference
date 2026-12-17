using System.Text.Json;
using HartsyInference.Audio.Notation;
using Xunit;

namespace HartsyInference.Audio.Tests.Notation;

/// <summary>The words of an instrumental song against the reference's own answers (tests/python-reference/dump_instrumental_prompt.py).</summary>
public sealed class AbcInstrumentalPromptTests
{
    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "AbcScore", "instrumental-prompt.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.Clone();
    });

    public static IEnumerable<object[]> StyleCases() => Data.Value.GetProperty("styles").EnumerateArray()
        .Select(c => new object[] { c.GetProperty("input").GetString()!, c.GetProperty("output").GetString()! });

    [Theory]
    [MemberData(nameof(StyleCases))]
    public void Style_words_match_the_reference(string input, string expected)
    {
        Assert.Equal(expected, AbcInstrumentalPrompt.Style(input));
    }

    [Fact]
    public void An_absent_style_is_the_default()
    {
        string expected = Data.Value.GetProperty("defaultStyle").GetString()!;
        Assert.Equal(expected, AbcInstrumentalPrompt.Style(null));
        Assert.Equal(expected, AbcInstrumentalPrompt.Style("   "));
    }

    [Fact]
    public void Planning_defaults_match_the_reference()
    {
        Assert.Equal(Data.Value.GetProperty("planningStyle").GetString(), AbcInstrumentalPrompt.PlanningStyle(null));
        Assert.Equal(Data.Value.GetProperty("planningLyrics").GetString(), AbcInstrumentalPrompt.PlanningLyrics(null));
        Assert.Equal("my style", AbcInstrumentalPrompt.PlanningStyle("my style"));
    }

    [Fact]
    public void Lyric_tags_match_the_reference()
    {
        int checkedCases = 0;
        foreach (JsonElement c in Data.Value.GetProperty("lyricTags").EnumerateArray())
        {
            string abc = c.GetProperty("abc").GetString()!;
            Assert.Equal(c.GetProperty("tags").GetString(), AbcInstrumentalPrompt.LyricTags(abc));
            checkedCases++;
        }
        Assert.True(checkedCases >= 20);
    }

    [Fact]
    public void Section_label_rule_matches_the_reference()
    {
        foreach (JsonElement c in Data.Value.GetProperty("sections").EnumerateArray())
        {
            string abc = c.GetProperty("abc").GetString()!;
            Assert.Equal(c.GetProperty("refused").GetBoolean(), AbcInstrumentalPrompt.SectionProblem(abc) is not null);
        }
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData("", false)]
    [InlineData("  \n ", false)]
    [InlineData("[Intro]\n\n[Verse]\n", false)]
    [InlineData("[Verse]\nla la la\n", true)]
    [InlineData("[Verse]\n(softly)\n", true)]
    public void Sung_words_are_told_from_section_tags(string? lyrics, bool sung)
    {
        Assert.Equal(sung, AbcInstrumentalPrompt.HasSungWords(lyrics));
    }
}
