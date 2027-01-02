using System.Text;
using System.Text.Json;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Cli.Dispatch;

/// <summary>The conversation <c>text --messages-file</c> reads: a JSON array of OpenAI-style chat messages, or an object <c>{ "messages":
/// [...], "tools": [...] }</c>.
/// A message has a <c>role</c> (<c>system</c>, <c>user</c>, <c>assistant</c> or <c>tool</c>) and <c>content</c> as a string or an array
/// of <c>text</c> and
/// <c>image_url</c> parts; an assistant turn may carry <c>tool_calls</c> and a tool turn its <c>tool_call_id</c> and <c>name</c>. An
/// image URL is a <c>data:</c> URI or a
/// PNG or BMP path, relative to the file. Anything else is refused by name.</summary>
internal static class MessagesFile
{
    /// <summary>The conversation in <paramref name="rawPath"/>, with <paramref name="finalUserText"/> appended as one more user turn when
    /// it is not empty.</summary>
    /// <exception cref="FileNotFoundException">The file, or an image it names, does not exist.</exception>
    /// <exception cref="ArgumentException">The file is not a conversation this command can send.</exception>
    internal static (IReadOnlyList<TextMessage> Messages, IReadOnlyList<ToolDefinition>? Tools) Load(string rawPath, string? finalUserText)
    {
        string path = ResolvePath(rawPath);
        if (!File.Exists(path))
            throw new FileNotFoundException($"Messages file not found: {path}");
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(File.ReadAllText(path));
        }
        catch (JsonException ex)
        {
            throw new ArgumentException($"Messages file '{path}' is not valid JSON: {ex.Message}", ex);
        }
        using (document)
        {
            string baseDirectory = Path.GetDirectoryName(path) ?? "";
            JsonElement root = document.RootElement;
            JsonElement array = root;
            List<ToolDefinition>? tools = null;
            if (root.ValueKind == JsonValueKind.Object)
            {
                array = root.TryGetProperty("messages",
                    out JsonElement m) ? m : throw new ArgumentException($"Messages file '{path}' is an object without a 'messages' array.");
                if (root.TryGetProperty("tools", out JsonElement toolArray) && toolArray.ValueKind != JsonValueKind.Null)
                    tools = ReadTools(toolArray, path);
            }
            if (array.ValueKind != JsonValueKind.Array)
                throw new ArgumentException($"Messages file '{path}' must hold an array of messages, or an object with a 'messages' array.");
            List<TextMessage> messages = [];
            int index = 0;
            foreach (JsonElement message in array.EnumerateArray())
                messages.Add(ReadMessage(message, index++, baseDirectory, path));
            if (!string.IsNullOrWhiteSpace(finalUserText))
                messages.Add(new TextMessage { Role = TextRole.User, Content = finalUserText });
            if (messages.Count == 0)
                throw new ArgumentException($"Messages file '{path}' holds no messages.");
            if (messages[^1].Role is not (TextRole.User or TextRole.Tool))
                throw new ArgumentException($"The conversation in '{path}' ends with the {messages[^1].Role.ToString().ToLowerInvariant()} " +
                    $"role's turn; it must end with a user or tool turn for the model to answer.");
            return (messages, tools);
        }
    }

    /// <summary>The full path a <c>--messages-file</c> value names, with surrounding whitespace and quotes removed.</summary>
    internal static string ResolvePath(string rawPath) => Path.GetFullPath(rawPath.Trim().Trim('"'));

    private static TextMessage ReadMessage(JsonElement message, int index, string baseDirectory, string path)
    {
        if (message.ValueKind != JsonValueKind.Object)
            throw new ArgumentException($"Message {index} in '{path}' is not an object.");
        string role = Str(message, "role") ?? throw new ArgumentException($"Message {index} in '{path}' has no 'role'.");
        TextRole parsed = role switch
        {
            // "developer" is OpenAI's newer name for the system role, as on the API's chat route.
            "system" or "developer" => TextRole.System,
            "user" => TextRole.User,
            "assistant" => TextRole.Assistant,
            "tool" => TextRole.Tool,
            _ => throw new ArgumentException($"Message {index} in '{path}' has role '{role}'; use system, developer, user, assistant or tool."),
        };
        StringBuilder text = new();
        List<ImageData> images = [];
        List<int> offsets = [];
        if (message.TryGetProperty("content", out JsonElement content))
        {
            if (content.ValueKind == JsonValueKind.String)
                text.Append(content.GetString());
            else if (content.ValueKind == JsonValueKind.Array)
                ReadParts(content, index, baseDirectory, path, text, images, offsets);
            else if (content.ValueKind != JsonValueKind.Null)
                throw new ArgumentException($"Message {index} in '{path}' has 'content' that is neither a string nor an array of parts.");
        }
        List<NativeToolCall>? calls = null;
        if (message.TryGetProperty("tool_calls", out JsonElement toolCalls) && toolCalls.ValueKind == JsonValueKind.Array)
            calls = [.. toolCalls.EnumerateArray().Select(call => ReadToolCall(call, index, path))];
        return new TextMessage
        {
            Role = parsed,
            Content = text.ToString(),
            Images = images.Count > 0 ? images : null,
            ImageTextOffsets = offsets.Count > 0 ? offsets : null,
            ToolCalls = calls is { Count: > 0 } ? calls : null,
            ToolCallId = Str(message, "tool_call_id"),
            Name = Str(message, "name"),
            ReasoningContent = Str(message, "reasoning_content"),
        };
    }

    private static void ReadParts(JsonElement parts, int index, string baseDirectory, string path, StringBuilder text,
        List<ImageData> images, List<int> offsets)
    {
        foreach (JsonElement part in parts.EnumerateArray())
        {
            string? type = Str(part, "type");
            if (type == "text")
                text.Append(Str(part, "text") ?? throw new ArgumentException($"A text part of message {index} in '{path}' has no 'text'."));
            else if (type == "image_url")
            {
                images.Add(ReadImage(part, index, baseDirectory, path));
                offsets.Add(text.Length);
            }
            else
                throw new ArgumentException($"A content part of message {index} in '{path}' has type '{type}'; the CLI reads 'text' and " +
                    $"'image_url' parts (attach one video with --video).");
        }
    }

    private static ImageData ReadImage(JsonElement part, int index, string baseDirectory, string path)
    {
        string url = part.TryGetProperty("image_url", out JsonElement image)
            ? (image.ValueKind == JsonValueKind.String ? image.GetString() : Str(image, "url")) ?? ""
            : "";
        if (url.Length == 0)
            throw new ArgumentException($"An image_url part of message {index} in '{path}' has no url.");
        if (url.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            int comma = url.IndexOf(',');
            if (comma < 0 || !url[..comma].EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException($"An image data URI in message {index} of '{path}' must be base64: data:<type>;base64,<data>.");
            return ImageDataCodec.DecodeBase64UprightWithAlpha(url[(comma + 1)..]);
        }
        if (url.Contains("://", StringComparison.Ordinal))
            throw new ArgumentException($"The image url '{url}' in message {index} of '{path}' is remote; the CLI reads a data: URI or a file path.");
        string file = Path.GetFullPath(Path.Combine(baseDirectory, url));
        if (!File.Exists(file))
            throw new FileNotFoundException($"Input image not found: {file}");
        (byte[] rgb, int width, int height) = ImageIo.DecodeFile(file);
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    private static NativeToolCall ReadToolCall(JsonElement call, int index, string path)
    {
        JsonElement function = call.TryGetProperty("function",
            out JsonElement f) ? f : throw new ArgumentException($"A tool call of message {index} in '{path}' has no 'function'.");
        string name = Str(function, "name") ?? throw new ArgumentException($"A tool call of message {index} in '{path}' has no function name.");
        // OpenAI carries the arguments as a JSON string; an object is taken as written.
        string arguments = function.TryGetProperty("arguments", out JsonElement a)
            ? (a.ValueKind == JsonValueKind.String ? a.GetString() : a.GetRawText()) ?? "{}"
            : "{}";
        return new NativeToolCall { Id = Str(call, "id") ?? "", Name = name, Arguments = arguments.Length == 0 ? "{}" : arguments };
    }

    private static List<ToolDefinition> ReadTools(JsonElement tools, string path)
    {
        if (tools.ValueKind != JsonValueKind.Array)
            throw new ArgumentException($"'tools' in '{path}' must be an array of OpenAI function tools.");
        List<ToolDefinition> result = [];
        foreach (JsonElement tool in tools.EnumerateArray())
        {
            JsonElement function = tool.TryGetProperty("function",
                out JsonElement f) ? f : throw new ArgumentException($"A tool in '{path}' has no 'function'.");
            result.Add(new ToolDefinition
            {
                Name = Str(function, "name") ?? throw new ArgumentException($"A tool in '{path}' has no function name."),
                Description = Str(function, "description") ?? "",
                JsonSchema = function.TryGetProperty("parameters", out JsonElement parameters) ? parameters.GetRawText() : "{}",
            });
        }
        return result;
    }

    private static string? Str(JsonElement element, string name) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name,
            out JsonElement value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
}
