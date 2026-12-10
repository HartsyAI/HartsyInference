using System.Buffers;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace HartsyInference.Diffusion.Prompting.Dialects;

/// <summary>Ideogram 4.6 dev's two JSON caption forms, the text-to-image caption and the instruction caption of an edit: the checks of the
/// reference's <c>caption_verifier.py</c>, and the text its magic prompt sends to and takes from the language model
/// (<c>lora_magic_prompt.py</c>, <c>magic_prompt.py</c>). The model was trained on one key order, so the order is checked too.</summary>
public static partial class Ideogram46Captions
{
    private const int MaxStyleColors = 16, MaxElementColors = 5, BoxLimit = 1000, MaxAspect = 6;
    private const string Instruction = "instruction_caption", Composition = "compositional_deconstruction", Style = "style_description";

    private static readonly string[] TopLevelKeys = ["high_level_description", Style, Composition];
    private static readonly string[] StyleKeys = ["aesthetics", "lighting", "photo", "art_style", "medium", "color_palette"];
    private static readonly string[] PhotoOrder = ["aesthetics", "lighting", "photo", "medium", "color_palette"];
    private static readonly string[] ArtOrder = ["aesthetics", "lighting", "medium", "art_style", "color_palette"];
    private static readonly string[] ObjectOrder = ["type", "bbox", "desc", "color_palette"];
    private static readonly string[] TextOrder = ["type", "bbox", "text", "desc", "color_palette"];
    private static readonly string[] InstructionOrder =
        ["high_level_instruction", "content_change_instructions", "content_that_stay_the_same", "style_change_instructions", "style_that_stay_the_same"];
    private static readonly string[] EntryOrder = ["type", "desc"];
    private static readonly JsonWriterOptions Minified = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>Whether a prompt is a JSON caption. Anything that does not start with a brace is natural language, which the model reads as is.</summary>
    public static bool IsJson(string prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        return prompt.AsSpan().TrimStart().StartsWith("{");
    }

    /// <summary>What is wrong with a JSON caption, one line per problem; empty when it follows the schema.</summary>
    public static IReadOnlyList<string> Verify(string json)
    {
        ArgumentNullException.ThrowIfNull(json);
        List<string> issues = [];
        if (NonAsciiEscape().IsMatch(json) && !json.AsSpan().ContainsAnyExceptInRange('\0', '\x7F'))
            issues.Add("the text writes non-ASCII characters as \\u escapes; write them literally, as the model was trained.");
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json);
        }
        catch (JsonException error)
        {
            issues.Add($"invalid JSON: {error.Message}");
            return issues;
        }
        using (document) VerifyRoot(document.RootElement, issues);
        return issues;
    }

    /// <summary>The user turn of both text-to-image calls: the aspect ratio, then the request or the brief.</summary>
    public static string TextToImageTurn(int width, int height, string text) => $"Aspect ratio: {AspectRatio(width, height)}\nPrompt: {text}";

    /// <summary>The text after the reference images of an edit call; the ratios are those of the original images.</summary>
    public static string EditTurn(string prompt, IReadOnlyList<(int Width, int Height)> references)
    {
        ArgumentNullException.ThrowIfNull(references);
        StringBuilder text = new("REFERENCE IMAGE ASPECT RATIOS:\n");
        for (int i = 0; i < references.Count; i++)
            text.Append("  image ").Append(i + 1).Append(": ").Append(AspectRatio(references[i].Width, references[i].Height)).Append('\n');
        return text.Append("\nUSER PROMPT:\n").Append(prompt).ToString();
    }

    /// <summary><c>width:height</c> in lowest terms, clamped to 1:6 and 6:1.</summary>
    public static string AspectRatio(int width, int height)
    {
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Image size must be positive, got {width}x{height}.");
        if (width > (long)MaxAspect * height) return $"{MaxAspect}:1";
        if (height > (long)MaxAspect * width) return $"1:{MaxAspect}";
        int divisor = (int)System.Numerics.BigInteger.GreatestCommonDivisor(width, height);
        return $"{width / divisor}:{height / divisor}";
    }

    /// <summary>The brief of the first text-to-image call, <c>{"aspect_ratio": ..., "prompt": ...}</c>.</summary>
    /// <exception cref="InvalidDataException">The response holds no brief.</exception>
    public static string ParseBrief(string response)
    {
        using JsonDocument? document = TryParse(WithoutFences(response));
        if (document?.RootElement is { ValueKind: JsonValueKind.Object } root && root.TryGetProperty("prompt", out JsonElement prompt)
            && prompt.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(prompt.GetString()))
        {
            return prompt.GetString()!;
        }
        throw new InvalidDataException($"The magic prompt returned no brief: {Head(response)}");
    }

    /// <summary>The caption of the second text-to-image call as the pipeline reads it: no aspect ratio, no boxes, each element's keys in order.</summary>
    /// <exception cref="InvalidDataException">The response is not a JSON object.</exception>
    public static string ParseCaption(string response)
    {
        using JsonDocument? document = TryParse(WithoutFences(response));
        if (document?.RootElement is not { ValueKind: JsonValueKind.Object } root)
            throw new InvalidDataException($"The magic prompt returned no JSON caption: {Head(response)}");
        return Write(writer =>
        {
            writer.WriteStartObject();
            foreach (JsonProperty property in root.EnumerateObject())
            {
                if (property.NameEquals("aspect_ratio")) continue;
                if (!property.NameEquals(Composition) || property.Value.ValueKind != JsonValueKind.Object)
                {
                    property.WriteTo(writer);
                    continue;
                }
                writer.WriteStartObject(Composition);
                foreach (JsonProperty part in property.Value.EnumerateObject())
                {
                    if (!part.NameEquals("elements") || part.Value.ValueKind != JsonValueKind.Array)
                    {
                        part.WriteTo(writer);
                        continue;
                    }
                    writer.WriteStartArray("elements");
                    foreach (JsonElement element in part.Value.EnumerateArray()) WriteElement(writer, element);
                    writer.WriteEndArray();
                }
                writer.WriteEndObject();
            }
            writer.WriteEndObject();
        });
    }

    /// <summary>The instruction caption of an edit call, its keys in order and nothing outside the schema. The canvas the model suggests is dropped.</summary>
    /// <exception cref="InvalidDataException">The response holds no instruction caption.</exception>
    public static string ParseInstruction(string response)
    {
        using JsonDocument? document = TryParse(WithoutFences(response));
        if (document?.RootElement is not { ValueKind: JsonValueKind.Object } root || !root.TryGetProperty(Instruction, out JsonElement caption)
            || caption.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException($"The magic prompt returned no instruction caption: {Head(response)}");
        }
        return Write(writer =>
        {
            writer.WriteStartObject();
            writer.WriteStartObject(Instruction);
            foreach (string key in InstructionOrder)
            {
                if (!caption.TryGetProperty(key, out JsonElement value)) continue;
                writer.WritePropertyName(key);
                if (value.ValueKind != JsonValueKind.Array)
                {
                    value.WriteTo(writer);
                    continue;
                }
                writer.WriteStartArray();
                foreach (JsonElement entry in value.EnumerateArray())
                {
                    if (entry.ValueKind == JsonValueKind.Object) WriteOrdered(writer, entry, EntryOrder, keepOthers: false);
                    else entry.WriteTo(writer);
                }
                writer.WriteEndArray();
            }
            writer.WriteEndObject();
            writer.WriteEndObject();
        });
    }

    private static void WriteElement(Utf8JsonWriter writer, JsonElement element)
    {
        if (element.ValueKind != JsonValueKind.Object)
        {
            element.WriteTo(writer);
            return;
        }
        WriteOrdered(writer, element, TextOrder, keepOthers: true, skip: "bbox");
    }

    private static void WriteOrdered(Utf8JsonWriter writer, JsonElement source, string[] order, bool keepOthers, string? skip = null)
    {
        writer.WriteStartObject();
        foreach (string key in order)
        {
            if (key == skip || !source.TryGetProperty(key, out JsonElement value)) continue;
            writer.WritePropertyName(key);
            value.WriteTo(writer);
        }
        if (keepOthers)
        {
            foreach (JsonProperty property in source.EnumerateObject())
            {
                if (property.Name != skip && !order.Contains(property.Name)) property.WriteTo(writer);
            }
        }
        writer.WriteEndObject();
    }

    private static string Write(Action<Utf8JsonWriter> body)
    {
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer, Minified)) body(writer);
        return WithLiteralCharacters(Encoding.UTF8.GetString(buffer.WrittenSpan));
    }

    /// <summary>Writes non-ASCII characters of <see cref="Utf8JsonWriter"/>'s output literally, as the captions were in training; other JSON may hold an escape
    /// this does not expect. .NET's most relaxed encoder still escapes some of them,
    /// every character outside the basic plane (emoji) included.</summary>
    private static string WithLiteralCharacters(string json)
    {
        if (!json.Contains("\\u", StringComparison.Ordinal)) return json;
        StringBuilder text = new(json.Length);
        for (int i = 0; i < json.Length; i++)
        {
            if (json[i] != '\\')
            {
                text.Append(json[i]);
            }
            else if (json[i + 1] == 'u' && int.Parse(json.AsSpan(i + 2, 4), System.Globalization.NumberStyles.HexNumber) is >= 0x80 and int code)
            {
                text.Append((char)code);
                i += 5;
            }
            else
            {
                // Any other escape stays, and its second character is not the start of one.
                text.Append(json[i]).Append(json[++i]);
            }
        }
        return text.ToString();
    }

    private static JsonDocument? TryParse(string json)
    {
        try
        {
            return JsonDocument.Parse(json);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    /// <summary>Drops a Markdown code fence around the answer.</summary>
    private static string WithoutFences(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        text = text.Trim();
        if (!text.StartsWith("```", StringComparison.Ordinal)) return text;
        List<string> lines = [.. text.Split('\n')[1..]];
        if (lines.Count > 0 && lines[^1].Trim() == "```") lines.RemoveAt(lines.Count - 1);
        return string.Join('\n', lines).Trim();
    }

    private static string Head(string text) => text.Length <= 500 ? text : text[..500];

    private static void VerifyRoot(JsonElement root, List<string> issues)
    {
        if (root.ValueKind != JsonValueKind.Object)
        {
            issues.Add($"root: expected a JSON object, got {root.ValueKind}.");
            return;
        }
        if (root.TryGetProperty(Instruction, out JsonElement instruction))
        {
            RejectUnknown(root, [Instruction], "root", issues);
            VerifyInstruction(instruction, issues);
            return;
        }
        RejectUnknown(root, TopLevelKeys, "root", issues);
        if (root.TryGetProperty("high_level_description", out JsonElement description)) RequireString(description, "high_level_description", issues);
        if (root.TryGetProperty(Style, out JsonElement style)) VerifyStyle(style, issues);
        if (root.TryGetProperty(Composition, out JsonElement composition)) VerifyComposition(composition, issues);
        else issues.Add($"root: '{Composition}' must exist.");
    }

    private static void VerifyInstruction(JsonElement caption, List<string> issues)
    {
        if (!RequireObject(caption, Instruction, issues) || !RequireKeys(caption, InstructionOrder, Instruction, issues)) return;
        RequireOrder(caption, InstructionOrder, Instruction, issues);
        RequireString(caption.GetProperty(InstructionOrder[0]), $"{Instruction}.{InstructionOrder[0]}", issues);
        foreach (string key in InstructionOrder.Skip(1))
        {
            JsonElement entries = caption.GetProperty(key);
            if (entries.ValueKind != JsonValueKind.Array)
            {
                issues.Add($"{Instruction}.{key}: expected a list.");
                continue;
            }
            int index = 0;
            foreach (JsonElement entry in entries.EnumerateArray())
            {
                string path = $"{Instruction}.{key}[{index++}]";
                if (!RequireObject(entry, path, issues) || !RequireKeys(entry, EntryOrder, path, issues)) continue;
                RequireOrder(entry, EntryOrder, path, issues);
                foreach (string field in EntryOrder) RequireString(entry.GetProperty(field), $"{path}.{field}", issues);
            }
        }
    }

    private static void VerifyStyle(JsonElement style, List<string> issues)
    {
        if (!RequireObject(style, Style, issues)) return;
        RejectUnknown(style, StyleKeys, Style, issues);
        bool photo = style.TryGetProperty("photo", out _), art = style.TryGetProperty("art_style", out _);
        if (photo == art)
        {
            issues.Add($"{Style}: expected exactly one of 'photo' and 'art_style'.");
            return;
        }
        RequireOrder(style, Present(style, photo ? PhotoOrder : ArtOrder, "color_palette"), Style, issues);
        if (style.TryGetProperty("color_palette", out JsonElement palette)) VerifyPalette(palette, $"{Style}.color_palette", MaxStyleColors, issues);
    }

    private static void VerifyComposition(JsonElement composition, List<string> issues)
    {
        if (!RequireObject(composition, Composition, issues)) return;
        if (!composition.TryGetProperty("background", out JsonElement background))
        {
            issues.Add($"{Composition}: 'background' must exist.");
            return;
        }
        if (!RequireString(background, $"{Composition}.background", issues)) return;
        if (!composition.TryGetProperty("elements", out JsonElement elements))
        {
            issues.Add($"{Composition}: 'elements' must exist.");
            return;
        }
        RequireOrder(composition, ["background", "elements"], Composition, issues);
        if (elements.ValueKind != JsonValueKind.Array)
        {
            issues.Add($"{Composition}.elements: expected a list.");
            return;
        }
        int index = 0;
        foreach (JsonElement element in elements.EnumerateArray()) VerifyElement(element, $"elements[{index++}]", issues);
    }

    private static void VerifyElement(JsonElement element, string path, List<string> issues)
    {
        if (!RequireObject(element, path, issues)) return;
        RejectUnknown(element, TextOrder, path, issues);
        if (!element.TryGetProperty("type", out JsonElement type))
        {
            issues.Add($"{path}: 'type' must exist.");
            return;
        }
        string? kind = type.ValueKind == JsonValueKind.String ? type.GetString() : null;
        if (kind is not ("obj" or "text"))
        {
            issues.Add($"{path}: 'type' must be 'obj' or 'text'.");
            return;
        }
        RequireOrder(element, Present(element, kind == "text" ? TextOrder : ObjectOrder, "bbox", "color_palette"), path, issues);
        if (element.TryGetProperty("bbox", out JsonElement box)) VerifyBox(box, $"{path}.bbox", issues);
        if (element.TryGetProperty("color_palette", out JsonElement palette)) VerifyPalette(palette, $"{path}.color_palette", MaxElementColors, issues);
    }

    private static void VerifyPalette(JsonElement palette, string path, int limit, List<string> issues)
    {
        if (palette.ValueKind != JsonValueKind.Array)
        {
            issues.Add($"{path}: expected a list.");
            return;
        }
        int count = palette.GetArrayLength();
        if (count > limit)
        {
            issues.Add($"{path}: {count} colors, expected at most {limit}.");
            return;
        }
        int index = 0;
        foreach (JsonElement color in palette.EnumerateArray())
        {
            if (color.ValueKind != JsonValueKind.String || !HexColor().IsMatch(color.GetString()!))
                issues.Add($"{path}[{index}]: {color.GetRawText()} is not an uppercase #RRGGBB color.");
            index++;
        }
    }

    private static void VerifyBox(JsonElement box, string path, List<string> issues)
    {
        if (box.ValueKind != JsonValueKind.Array || box.GetArrayLength() != 4)
        {
            issues.Add($"{path}: expected [ymin, xmin, ymax, xmax].");
            return;
        }
        long[] values = new long[4];
        for (int i = 0; i < 4; i++)
        {
            // A fraction or an exponent makes it a float, even with a whole value.
            if (box[i].ValueKind != JsonValueKind.Number || !box[i].TryGetInt64(out values[i]) || box[i].GetRawText().AsSpan().ContainsAny('.', 'e', 'E'))
            {
                issues.Add($"{path}: all values must be whole numbers.");
                return;
            }
        }
        if (values.Any(v => v < 0 || v > BoxLimit)) issues.Add($"{path}: values must be in [0, {BoxLimit}].");
        if (values[0] > values[2]) issues.Add($"{path}: ymin ({values[0]}) > ymax ({values[2]}).");
        if (values[1] > values[3]) issues.Add($"{path}: xmin ({values[1]}) > xmax ({values[3]}).");
    }

    /// <summary><paramref name="order"/> without the <paramref name="optional"/> keys the object does not have.</summary>
    private static string[] Present(JsonElement source, string[] order, params string[] optional) =>
        [.. order.Where(key => !optional.Contains(key) || source.TryGetProperty(key, out _))];

    private static void RequireOrder(JsonElement source, string[] order, string path, List<string> issues)
    {
        string[] present = [.. source.EnumerateObject().Select(p => p.Name).Where(order.Contains)];
        if (!present.SequenceEqual(order)) issues.Add($"{path}: keys are [{string.Join(", ", present)}], expected [{string.Join(", ", order)}] in that order.");
        string[] extra = [.. source.EnumerateObject().Select(p => p.Name).Where(name => !order.Contains(name))];
        if (extra.Length > 0) issues.Add($"{path}: [{string.Join(", ", extra)}] not allowed here.");
    }

    private static void RejectUnknown(JsonElement source, string[] known, string path, List<string> issues)
    {
        string[] unknown = [.. source.EnumerateObject().Select(p => p.Name).Where(name => !known.Contains(name))];
        if (unknown.Length > 0) issues.Add($"{path}: unknown keys [{string.Join(", ", unknown)}].");
    }

    private static bool RequireKeys(JsonElement source, string[] keys, string path, List<string> issues)
    {
        string[] missing = [.. keys.Where(key => !source.TryGetProperty(key, out _))];
        if (missing.Length > 0) issues.Add($"{path}: [{string.Join(", ", missing)}] must exist.");
        return missing.Length == 0;
    }

    private static bool RequireObject(JsonElement value, string path, List<string> issues)
    {
        if (value.ValueKind == JsonValueKind.Object) return true;
        issues.Add($"{path}: expected an object.");
        return false;
    }

    private static bool RequireString(JsonElement value, string path, List<string> issues)
    {
        if (value.ValueKind == JsonValueKind.String) return true;
        issues.Add($"{path}: expected a string, got {value.ValueKind}.");
        return false;
    }

    [GeneratedRegex(@"\\u(?:00[89a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F]{2}|[1-9a-fA-F][0-9a-fA-F]{3})")]
    private static partial Regex NonAsciiEscape();

    [GeneratedRegex(@"^#[0-9A-F]{6}\z")]
    private static partial Regex HexColor();
}
