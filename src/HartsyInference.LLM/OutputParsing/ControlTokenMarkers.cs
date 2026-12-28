using System.Text.Json;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.LLM.OutputParsing;

/// <summary>The control tokens a model frames its reply with: where reasoning opens and closes, where a tool call opens and closes (its body is one JSON object with <c>name</c> and
/// <c>arguments</c>), and which tokens end the turn. Read from a Hugging Face <c>tokenizer_config.json</c>'s <c>response_template</c>, so the parser follows the model's own file
/// rather than a type switch on <c>&lt;think&gt;</c>.</summary>
public sealed record ControlTokenMarkers
{
    /// <summary>Literal that opens a reasoning block.</summary>
    public required string ReasoningOpen { get; init; }

    /// <summary>Literal that closes a reasoning block.</summary>
    public required string ReasoningClose { get; init; }

    /// <summary>Literal that opens a tool call, or null in a reasoning-only format.</summary>
    public string? ToolCallOpen { get; init; }

    /// <summary>Literal that closes a tool call, or null in a reasoning-only format.</summary>
    public string? ToolCallClose { get; init; }

    /// <summary>Literals that end the reply.</summary>
    public required IReadOnlyList<string> Stops { get; init; }

    /// <summary>Reads <c>response_template</c> from a <c>tokenizer_config.json</c> text; null when the file has none.</summary>
    /// <exception cref="HartsyInferenceException">The template has a field layout this reader does not implement: a reasoning or tool-call field without both markers, a tool-call
    /// body that is not JSON, a transform other than a function wrapping the whole content, or a content field with no close marker.</exception>
    public static ControlTokenMarkers? FromTokenizerConfig(string json)
    {
        ArgumentNullException.ThrowIfNull(json);
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json);
        }
        catch (JsonException ex)
        {
            throw new HartsyInferenceException($"tokenizer_config.json is not valid JSON: {ex.Message}", ex);
        }
        using (document)
        {
            if (document.RootElement.ValueKind != JsonValueKind.Object
                || !document.RootElement.TryGetProperty("response_template", out JsonElement template) || template.ValueKind != JsonValueKind.Object)
                return null;
            if (!template.TryGetProperty("fields", out JsonElement fields) || fields.ValueKind != JsonValueKind.Object)
                throw new HartsyInferenceException("tokenizer_config.json response_template has no 'fields' object.");

            JsonElement reasoning = Field(fields, "reasoning_content");
            JsonElement calls = Field(fields, "tool_calls");
            JsonElement content = Field(fields, "content");
            Require(Text(reasoning, "content") == "text", "reasoning_content must be text");
            Require(Text(calls, "content") == "json", "tool_calls must be a JSON body");
            Require(calls.TryGetProperty("transform", out JsonElement transform) && Text(transform, "type") == "function" && Text(transform, "function") == "{content}",
                "tool_calls must wrap the whole JSON body as the function");
            Require(content.TryGetProperty("close", out JsonElement close), "the content field has no close marker");
            List<string> stops = [];
            if (close.ValueKind == JsonValueKind.String) stops.Add(close.GetString()!);
            else if (close.ValueKind == JsonValueKind.Array) stops.AddRange(close.EnumerateArray().Select(static e => e.ValueKind == JsonValueKind.String ? e.GetString()! : throw new HartsyInferenceException("response_template content close markers must be strings.")));
            else throw new HartsyInferenceException("response_template content close must be a string or an array of strings.");
            Require(stops.Count > 0, "the content field has no close marker");
            return new ControlTokenMarkers
            {
                ReasoningOpen = Text(reasoning, "open") ?? throw Missing("reasoning_content open"),
                ReasoningClose = Text(reasoning, "close") ?? throw Missing("reasoning_content close"),
                ToolCallOpen = Text(calls, "open") ?? throw Missing("tool_calls open"),
                ToolCallClose = Text(calls, "close") ?? throw Missing("tool_calls close"),
                Stops = stops,
            };
        }
    }

    private static JsonElement Field(JsonElement fields, string name) =>
        fields.TryGetProperty(name, out JsonElement field) && field.ValueKind == JsonValueKind.Object ? field : throw new HartsyInferenceException($"tokenizer_config.json response_template has no '{name}' field.");

    private static string? Text(JsonElement element, string name) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    private static HartsyInferenceException Missing(string what) => new($"tokenizer_config.json response_template: {what} marker is missing.");

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new HartsyInferenceException($"tokenizer_config.json response_template: {message}.");
    }
}
