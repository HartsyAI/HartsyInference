using System.Text;
using System.Text.Json;

namespace HartsyInference.LLM.Decision;

/// <summary>The response body of <c>/v1/systemone</c> that every typed-decision model writes: <c>{"model":…,"answers":{…},"usage":{…}}</c>.</summary>
internal static class DecisionResponse
{
    /// <summary>Writes the envelope. <paramref name="writeAnswers"/> writes one property per question inside <c>answers</c> and returns the input tokens it read.</summary>
    internal static string Write(string? model, Func<Utf8JsonWriter, long> writeAnswers)
    {
        using MemoryStream stream = new();
        using (Utf8JsonWriter w = new(stream))
        {
            w.WriteStartObject();
            if (model is not null) w.WriteString("model", model);
            w.WritePropertyName("answers");
            w.WriteStartObject();
            long inputTokens = writeAnswers(w);
            w.WriteEndObject();
            w.WritePropertyName("usage");
            w.WriteStartObject();
            w.WriteNumber("input_tokens", inputTokens);
            w.WriteNumber("output_tokens", 0);
            w.WriteEndObject();
            w.WriteEndObject();
        }
        return Encoding.UTF8.GetString(stream.ToArray());
    }

    /// <summary>Writes <c>"probabilities": {key: value, …}</c> for the keys of one question, in order.</summary>
    internal static void WriteProbabilities(Utf8JsonWriter w, IReadOnlyList<string> keys, IReadOnlyList<double> values)
    {
        w.WritePropertyName("probabilities");
        w.WriteStartObject();
        for (int i = 0; i < keys.Count; i++) w.WriteNumber(keys[i], values[i]);
        w.WriteEndObject();
    }
}
