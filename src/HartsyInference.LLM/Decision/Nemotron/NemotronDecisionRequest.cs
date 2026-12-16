using System.Globalization;
using System.Text.Json;

namespace HartsyInference.LLM.Decision.Nemotron;

/// <summary>Validation of a <c>/v1/systemone</c> body, with the rules and messages of <c>decision_utils._questions</c> in the BF16 release.</summary>
internal static class NemotronDecisionRequest
{
    /// <summary>Checks the envelope and returns the questions in request order. <paramref name="state"/> is the request's <c>state</c> value.</summary>
    /// <exception cref="ArgumentException">The request is malformed.</exception>
    /// <exception cref="NotSupportedException">The request asks for an attention layout this runtime does not read.</exception>
    internal static NemotronDecisionQuestion[] Parse(JsonElement request, NemotronDecisionConfig config, out JsonElement state)
    {
        state = default;
        if (request.ValueKind != JsonValueKind.Object || !request.TryGetProperty("state", out state)
            || !request.TryGetProperty("questions", out JsonElement questions))
        {
            throw new ArgumentException("A decision request must contain state and questions");
        }
        CheckEnvelope(request);
        PythonJson.RejectDuplicateKeys(request);
        return ParseQuestions(questions, config);
    }

    private static void CheckEnvelope(JsonElement request)
    {
        foreach (JsonProperty p in request.EnumerateObject())
        {
            switch (p.Name)
            {
                case "state" or "questions" or "model":
                    break;
                case "assets":
                    if (p.Value.ValueKind != JsonValueKind.Object || p.Value.EnumerateObject().Any())
                        throw new ArgumentException("assets must be an empty object; this checkpoint accepts text decisions");
                    break;
                case "read_kwargs":
                    if (p.Value.ValueKind != JsonValueKind.Object) throw new ArgumentException("read_kwargs must be an object");
                    foreach (JsonProperty k in p.Value.EnumerateObject())
                    {
                        if (k.Name != "decision_attention_layout") throw new ArgumentException($"Unsupported read_kwargs field '{k.Name}'");
                        if (k.Value.ValueKind != JsonValueKind.String || k.Value.GetString() != NemotronDecisionConfig.OwnQuestionLayout)
                            throw new NotSupportedException($"decision_attention_layout {k.Value} is not supported: this runtime reads {NemotronDecisionConfig.OwnQuestionLayout} only.");
                    }
                    break;
                default:
                    throw new ArgumentException($"Unsupported request fields: ['{p.Name}']; this checkpoint accepts text decisions");
            }
        }
    }

    private static NemotronDecisionQuestion[] ParseQuestions(JsonElement questions, NemotronDecisionConfig config)
    {
        if (questions.ValueKind != JsonValueKind.Object) throw new ArgumentException($"questions must contain 1-{config.MaxQuestions} named questions");
        List<NemotronDecisionQuestion> parsed = [];
        foreach (JsonProperty p in questions.EnumerateObject())
        {
            parsed.Add(ParseQuestion(p.Name, p.Value, config));
        }
        if (parsed.Count == 0 || parsed.Count > config.MaxQuestions) throw new ArgumentException($"questions must contain 1-{config.MaxQuestions} named questions");
        return [.. parsed];
    }

    private static NemotronDecisionQuestion ParseQuestion(string name, JsonElement q, NemotronDecisionConfig config)
    {
        if (name.Length == 0 || q.ValueKind != JsonValueKind.Object) throw new ArgumentException("Each question needs a nonempty string name and an object value");
        string? type = q.TryGetProperty("type", out JsonElement t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
        if (type is not ("choice" or "noul" or "score") || !q.TryGetProperty("instructions", out JsonElement instructions))
            throw new ArgumentException($"{name}: type must be choice, noul, or score, and instructions is required");
        foreach (JsonProperty field in q.EnumerateObject())
        {
            if (field.Name is not ("type" or "instructions" or "criteria")) throw new ArgumentException($"{name}: unsupported question fields");
        }
        q.TryGetProperty("criteria", out JsonElement criteria);
        string[] options;
        JsonElement[] descriptions;
        if (type == "noul")
        {
            if (criteria.ValueKind is not (JsonValueKind.Undefined or JsonValueKind.Null)
                && (criteria.ValueKind != JsonValueKind.Object || criteria.EnumerateObject().Any(c => c.Name is not ("false" or "true"))))
            {
                throw new ArgumentException($"{name}: boolean criteria may only contain false and true");
            }
            options = config.NoulOptions;
            descriptions = [Described(criteria, "false", "No, the condition does not hold."), Described(criteria, "true", "Yes, the condition holds.")];
        }
        else if (type == "choice")
        {
            if (criteria.ValueKind != JsonValueKind.Object || criteria.EnumerateObject().Count() < 2)
                throw new ArgumentException($"{name}: criteria must contain at least two named choices");
            options = [.. criteria.EnumerateObject().Select(c => c.Name)];
            if (options.Any(string.IsNullOrEmpty)) throw new ArgumentException($"{name}: criteria must contain at least two named choices");
            descriptions = [.. criteria.EnumerateObject().Select(c => c.Value)];
        }
        else
        {
            if (criteria.ValueKind != JsonValueKind.Array || criteria.GetArrayLength() < 2)
                throw new ArgumentException($"{name}: criteria must contain at least two ordered levels");
            descriptions = [.. criteria.EnumerateArray()];
            options = [.. Enumerable.Range(0, descriptions.Length).Select(i => i.ToString(CultureInfo.InvariantCulture))];
        }
        if (options.Length > config.Labels[type].Length) throw new ArgumentException($"{name}: at most {config.Labels[type].Length} options are supported");
        if (options.Length > config.MaxCandidatesPerRead) throw new ArgumentException($"{name}: a question exceeds max_candidates_per_read");
        return new NemotronDecisionQuestion(name, type, instructions, options, descriptions);
    }

    private static JsonElement Described(JsonElement criteria, string key, string fallback)
    {
        if (criteria.ValueKind == JsonValueKind.Object && criteria.TryGetProperty(key, out JsonElement value)) return value;
        using JsonDocument doc = JsonDocument.Parse(JsonSerializer.Serialize(fallback));
        return doc.RootElement.Clone();
    }
}
