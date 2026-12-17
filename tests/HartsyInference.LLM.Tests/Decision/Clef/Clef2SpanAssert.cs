using System.Text.Json;
using HartsyInference.LLM.Decision.Clef;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>Compares an encoded record's question and option spans with the ones the release's python dumped (<c>question_span</c>, <c>option_spans</c>).</summary>
internal static class Clef2SpanAssert
{
    public static void Equal(JsonElement expected, ClefQuestionSpans actual)
    {
        string id = expected.GetProperty("id").GetString()!;
        Assert.Equal(id, actual.QuestionId);
        Assert.Equal(expected.GetProperty("option_ids").EnumerateArray().Select(static o => o.GetString()), actual.OptionIds);
        int[] question = [.. expected.GetProperty("question_span").EnumerateArray().Select(static e => e.GetInt32())];
        Assert.Equal((question[0], question[1]), actual.QuestionSpan);
        int[][] options = [.. expected.GetProperty("option_spans").EnumerateArray().Select(static s => s.EnumerateArray().Select(static e => e.GetInt32()).ToArray())];
        Assert.Equal(options.Length, actual.OptionSpans.Length);
        for (int o = 0; o < options.Length; o++)
        {
            Assert.True((options[o][0], options[o][1]) == actual.OptionSpans[o], $"{id} option {o}: expected [{options[o][0]}, {options[o][1]}), got [{actual.OptionSpans[o].Start}, {actual.OptionSpans[o].End}).");
        }
    }
}
