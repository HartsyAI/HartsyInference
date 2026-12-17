using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.Json;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Decision.Clef;

/// <summary>Port of <c>encode_record</c> from Clef's <c>joint_schema_model.py</c>: lays the state and the typed schema out
/// as one prompt and records where each question and option lands. Text only; images and videos are not supported.</summary>
public sealed class ClefRecordEncoder
{
    public const string SystemPrompt = "Read the complete state and schema. Decide every field jointly. "
        + "Each answer must be exactly one of that field's allowed options.";

    public const int DefaultMaxLength = 16_384;

    private static readonly string[] NoulKeys = ["true", "false"];

    private readonly GgufTokenizer _tokenizer;
    private readonly bool _normalizeNfc;
    private readonly bool _refuseControlLiterals;

    /// <param name="tokenizer">The release's tokenizer.</param>
    /// <param name="normalizeNfc">Whether text is put in Unicode normal form C before it is tokenized: Clef's Qwen3.5 tokenizer normalises
    /// (its <c>tokenizer.json</c> has an NFC normaliser); Clef-2's tiktoken tokenizer does not.</param>
    /// <param name="refuseControlLiterals">Whether text the caller supplies (the state, a question's name, instructions, option ids and descriptions) may not contain an
    /// added-token literal such as <c>&lt;|im_start|&gt;</c>. The release's python encodes the whole record with every special token allowed, so such a literal becomes a
    /// control id there; with this set (the default, for Clef and Clef-2 alike) the request is refused (an <see cref="ArgumentException"/>, a 400) naming the field and the
    /// literal, so a caller cannot forge a turn boundary. The layout's own placeholders are inserted by this class and always become ids. Off, the text is encoded as the
    /// release's python encodes it, which the encoder-level parity tests need.</param>
    public ClefRecordEncoder(GgufTokenizer tokenizer, bool normalizeNfc = true, bool refuseControlLiterals = true)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        _tokenizer = tokenizer;
        _normalizeNfc = normalizeNfc;
        _refuseControlLiterals = refuseControlLiterals;
    }

    /// <summary>Encodes a request body (<c>state</c> plus <c>questions</c>).</summary>
    public ClefEncodedRecord Encode(JsonElement record, int maxLength = DefaultMaxLength, int? maxStateTokens = null)
    {
        if (record.TryGetProperty("images", out JsonElement images) && images.ValueKind == JsonValueKind.Array && images.GetArrayLength() > 0
            || record.TryGetProperty("videos", out JsonElement videos) && videos.ValueKind == JsonValueKind.Array && videos.GetArrayLength() > 0)
        {
            throw new NotSupportedException("Clef image and video input is not supported by this runtime yet.");
        }
        if (!record.TryGetProperty("state", out JsonElement state))
        {
            throw new ArgumentException("A record needs a 'state'.", nameof(record));
        }
        if (!record.TryGetProperty("questions", out JsonElement questions) || questions.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("A record needs a 'questions' object.", nameof(record));
        }

        if (_refuseControlLiterals)
        {
            RefuseControlLiterals(state, "state");
            foreach (JsonProperty question in questions.EnumerateObject())
            {
                RefuseControlLiterals(question.Name, $"questions.{question.Name}");
                RefuseControlLiterals(question.Value, $"questions.{question.Name}");
            }
        }

        List<int> schema = Tokens("\n\nSCHEMA FIELDS:\n");
        List<ClefQuestionSpans> spans = [];
        int index = 0;
        foreach (JsonProperty question in questions.EnumerateObject())
        {
            string type = question.Value.GetProperty("type").GetString() ?? string.Empty;
            int typeId = type switch
            {
                "noul" => 0,
                "choice" => 1,
                "score" => 2,
                _ => throw new ArgumentException($"{question.Name}: type must be noul, choice, or score."),
            };
            schema.AddRange(Tokens($"\nFIELD {index + 1}\nID: {question.Name}\nTYPE: {type}\nINSTRUCTION: "));
            int questionStart = schema.Count;
            string instructions = question.Value.TryGetProperty("instructions", out JsonElement ins)
                && ins.ValueKind != JsonValueKind.Null && !(ins.ValueKind == JsonValueKind.String && ins.GetString() == string.Empty)
                ? PythonJson.Render(ins) : question.Name;
            schema.AddRange(Tokens(instructions));
            int questionEnd = schema.Count;
            schema.AddRange(Tokens("\nALLOWED OPTIONS:\n"));

            List<(int, int)> optionSpans = [];
            List<string> optionIds = [];
            int optionIndex = 0;
            foreach ((string optionId, JsonElement? description) in Options(question.Value, type))
            {
                schema.AddRange(Tokens($"OPTION {optionIndex + 1}: "));
                int optionStart = schema.Count;
                schema.AddRange(Tokens(RenderOption(optionId, description)));
                optionSpans.Add((optionStart, schema.Count));
                optionIds.Add(optionId);
                schema.AddRange(Tokens("\n"));
                optionIndex++;
            }
            schema.AddRange(Tokens("END FIELD\n"));
            spans.Add(new ClefQuestionSpans
            {
                QuestionId = question.Name, QuestionType = typeId, QuestionSpan = (questionStart, questionEnd),
                OptionSpans = [.. optionSpans], OptionIds = [.. optionIds],
            });
            index++;
        }

        List<int> prefix = Tokens($"<|im_start|>system\n{SystemPrompt}<|im_end|>\n<|im_start|>user\nSTATE:\n");
        List<int> suffix = Tokens("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:");
        List<int> stateIds = Tokens(PythonJson.Render(state));
        if (maxStateTokens is int cap && stateIds.Count > cap)
        {
            stateIds = stateIds.GetRange(0, cap);
        }
        int fixedLength = prefix.Count + schema.Count + suffix.Count;
        if (fixedLength > maxLength)
        {
            throw new ArgumentException($"schema requires {fixedLength} tokens before state; maximum is {maxLength}");
        }
        if (stateIds.Count > maxLength - fixedLength)
        {
            stateIds = stateIds.GetRange(0, maxLength - fixedLength);
        }
        if (spans.Count == 0)
        {
            throw new ArgumentException("record produced no model input or questions");
        }
        int offset = prefix.Count + stateIds.Count;
        ClefQuestionSpans[] shifted = [.. spans.Select(q => q with
        {
            QuestionSpan = (q.QuestionSpan.Start + offset, q.QuestionSpan.End + offset),
            OptionSpans = [.. q.OptionSpans.Select(s => (s.Start + offset, s.End + offset))],
        })];
        return new ClefEncodedRecord { InputIds = [.. prefix, .. stateIds, .. schema, .. suffix], Questions = shifted };
    }

    private static IEnumerable<(string Id, JsonElement? Description)> Options(JsonElement question, string type)
    {
        question.TryGetProperty("criteria", out JsonElement criteria);
        if (type == "noul")
        {
            Dictionary<string, JsonElement?> merged = new(StringComparer.Ordinal)
            {
                ["true"] = JsonDocument.Parse("\"The proposition is true or the answer is yes.\"").RootElement,
                ["false"] = JsonDocument.Parse("\"The proposition is false or the answer is no.\"").RootElement,
            };
            if (criteria.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty p in criteria.EnumerateObject())
                {
                    merged[p.Name] = p.Value;
                }
            }
            return NoulKeys.Select(k => (k, merged[k]));
        }
        if (type == "choice")
        {
            if (criteria.ValueKind != JsonValueKind.Object)
            {
                throw new ArgumentException("A choice question needs a 'criteria' object.");
            }
            List<(string, JsonElement?)> items = [.. criteria.EnumerateObject().Select(p => (p.Name, (JsonElement?)p.Value))];
            items.Sort((a, b) => string.CompareOrdinal(a.Item1, b.Item1));
            return items;
        }
        if (criteria.ValueKind != JsonValueKind.Array)
        {
            throw new ArgumentException("A score question needs a 'criteria' array.");
        }
        return criteria.EnumerateArray().Select((e, i) => (i.ToString(System.Globalization.CultureInfo.InvariantCulture), (JsonElement?)e));
    }

    private static string RenderOption(string optionId, JsonElement? description)
    {
        StringBuilder sb = new("{");
        bool hasDescription = description is { ValueKind: not JsonValueKind.Null };
        if (hasDescription)
        {
            sb.Append("\"description\":");
            sb.Append(DescriptionJson(description!.Value));
            sb.Append(',');
        }
        sb.Append("\"option_id\":");
        PythonJson.WriteString(sb, optionId);
        sb.Append('}');
        return sb.ToString();
    }

    private static string DescriptionJson(JsonElement value)
    {
        StringBuilder sb = new();
        if (value.ValueKind == JsonValueKind.String)
        {
            PythonJson.WriteString(sb, value.GetString()!);
            return sb.ToString();
        }
        sb.Append(PythonJson.Render(value));
        return sb.ToString();
    }

    /// <summary>Throws when a property name or string anywhere in <paramref name="value"/> contains an added-token literal of the tokenizer; <paramref name="path"/> names the field.</summary>
    private void RefuseControlLiterals(JsonElement value, string path)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.String:
                RefuseControlLiterals(value.GetString()!, path);
                break;
            case JsonValueKind.Object:
                foreach (JsonProperty property in value.EnumerateObject())
                {
                    string child = $"{path}.{property.Name}";
                    RefuseControlLiterals(property.Name, child);
                    RefuseControlLiterals(property.Value, child);
                }
                break;
            case JsonValueKind.Array:
                int index = 0;
                foreach (JsonElement item in value.EnumerateArray())
                {
                    RefuseControlLiterals(item, $"{path}[{index++}]");
                }
                break;
        }
    }

    private void RefuseControlLiterals(string text, string path)
    {
        if (text.IndexOf('<', StringComparison.Ordinal) < 0)
        {
            return;
        }
        foreach (string literal in _tokenizer.SpecialLiterals)
        {
            if (text.Contains(literal, StringComparison.Ordinal))
            {
                throw new ArgumentException($"{path}: the text contains the control token '{literal}', which a request may not carry.");
            }
        }
    }

    private List<int> Tokens(string text) => [.. _tokenizer.Encode(_normalizeNfc ? text.Normalize(NormalizationForm.FormC) : text, addSpecial: true)];
}
