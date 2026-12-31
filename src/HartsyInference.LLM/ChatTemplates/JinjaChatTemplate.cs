using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.ChatTemplates;

/// <summary>Drives an <see cref="IChatTemplate"/> from a model's own Jinja <c>chat_template</c> (GGUF metadata / <c>tokenizer_config.json</c>) via <see cref="JinjaEngine"/>, giving non-Qwen models (Llama-3, Mistral, Phi, Gemma, DeepSeek) their correct prompt format instead of a hardcoded one.</summary>
public sealed class JinjaChatTemplate : IChatTemplate
{
    private readonly JinjaEngine _engine;
    private readonly string _toolRole;
    private readonly bool _prependBos;
    private readonly bool _renderImageBlocks;

    public string Name => "jinja";

    /// <inheritdoc/>
    public string? Source { get; }

    /// <inheritdoc/>
    public ControlTokenMarkers? ResponseMarkers { get; }

    /// <summary>Compiles the model's chat-template source.</summary>
    /// <param name="chatTemplate">The Jinja source.</param>
    /// <param name="prependBos">Starts every encoded prompt with exactly one tokenizer BOS, adding it when the render does not begin with
    /// it: the GGUF <c>add_bos_token</c> contract as llama.cpp applies it, whether or not the template writes <c>bos_token</c>.</param>
    /// <param name="hfWhitespace">Renders with transformers' <c>trim_blocks</c> and <c>lstrip_blocks</c>, which a template written for the Hugging Face environment relies on.</param>
    /// <param name="renderImageBlocks">Renders a turn with an <see cref="ImageBlock"/> as the content list its template reads (text items and image items).
    /// Off by default: every other template keeps the plain content string, so a turn's image blocks do not change its prompt.</param>
    public JinjaChatTemplate(string chatTemplate, bool prependBos = false, bool hfWhitespace = false, bool renderImageBlocks = false, ControlTokenMarkers? responseMarkers = null)
    {
        ArgumentNullException.ThrowIfNull(chatTemplate);
        _engine = new JinjaEngine(chatTemplate, hfWhitespace);
        Source = chatTemplate;
        _prependBos = prependBos;
        _renderImageBlocks = renderImageBlocks;
        ResponseMarkers = responseMarkers;
        // GLM-4-0414 answers tool results under an "observation" role; a "tool" turn would be silently dropped by its template.
        // Only a template whose parsed expressions compare the role to "observation" is remapped (a comment, text or string literal
        // naming it is not an expression), and a template that also compares the role to "tool" keeps the tool role.
        _toolRole = _engine.ComparesRoleTo("observation") && !_engine.ComparesRoleTo("tool") ? "observation" : "tool";
    }

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking = null)
        => Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools: null);

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(messages);

        string rendered;
        try
        {
            try
            {
                rendered = Render(tokenizer, messages, addGenerationPrompt, enableThinking, tools);
            }
            catch (ChatTemplateRaiseException)
            {
                // The template rejected the message structure — almost always a model (Mistral, Gemma, …)
                // whose template has no system role and/or demands strict user/assistant alternation. Fold any
                // system content into the first user turn and merge consecutive same-role turns, then retry once.
                // Matches what llama.cpp/Ollama do for system-less templates. If it still fails, surface the
                // original error (a genuine template problem, not a structure one).
                rendered = Render(tokenizer, NormalizeForStrictTemplate(messages), addGenerationPrompt, enableThinking, tools);
            }
        }
        catch (Exception ex) when (ex is not ChatTemplateRaiseException)
        {
            // Same tolerance GgufLanguageModel.BuildTemplate applies at compile time (some templates use
            // constructs the engine doesn't support yet) — a construct that only shows up on a real conversation
            // shape can still fail at render time even though the template compiled fine in isolation. Degrade
            // to ChatML rather than failing the whole generation; if the tokenizer has no ChatML control tokens
            // either, that Encode call throws its own clear error instead of this one.
            Console.Error.WriteLine($"[WRN] GGUF: chat template failed to render ({ex.Message}); falling back to ChatML for this request.");
            return WithBos(tokenizer, new ChatMlTemplate().Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools));
        }
        // The template emits the bos_token literal itself, so don't double-add specials beyond literal matching.
        // Message content is escaped against the tokenizer's control literals, so only the template's own literals become ids here.
        return WithBos(tokenizer, SpecialLiteralEscaper.EncodeRendered(rendered, tokenizer));
    }

    /// <summary>The text this template renders after a user turn's content, with the generation prompt (for a Qwen-style template: the
    /// im_end and assistant header, then whatever think prefix it writes for <paramref name="enableThinking"/>). Rendered from the loaded
    /// template, so a model's own switch decides the prefix rather than a constant in the caller.</summary>
    public string TurnTailAfterUser(ILlmTokenizer tokenizer, bool? enableThinking)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        const string sentinel = "QWERTY_TURN_TAIL_SENTINEL";
        string text = Render(tokenizer, [new ChatMessage("user", sentinel)], addGenerationPrompt: true, enableThinking, null);
        int at = text.LastIndexOf(sentinel, StringComparison.Ordinal);
        if (at < 0) throw new InvalidOperationException("The chat template did not render the user content.");
        return text[(at + sentinel.Length)..];
    }

    /// <summary>How the prompt for <paramref name="messages"/> ends: reasoning is open when the generation prompt the template appends
    /// writes a <c>&lt;think&gt;</c> it does not close (Dory, Nemotron and Qwen3-Thinking prefill one), so the completion starts inside the
    /// think block. Only the appended tail is read, because message content keeps its reasoning markers literal.</summary>
    /// <remarks>Content when the tokenizer lacks either marker as a control token, when the template does not render, or when the render
    /// without the generation prompt is not a prefix of the render with it.</remarks>
    /// <param name="reasoningMarkers">The open and close think literals this template writes; null for the <c>&lt;think&gt;</c> and <c>&lt;/think&gt;</c> pair.</param>
    public ParserInitialState ResolveParserState(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools, IReadOnlyList<string>? reasoningMarkers = null)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(messages);
        IReadOnlyList<string> markers = reasoningMarkers ?? SpecialLiteralEscaper.ReasoningMarkers;
        string open = markers[0];
        string close = markers[1];
        if (tokenizer.AddedTokenId(open) is null || tokenizer.AddedTokenId(close) is null) return new ParserInitialState(false);
        string withPrompt, withoutPrompt;
        try
        {
            withPrompt = Render(tokenizer, messages, addGenerationPrompt: true, enableThinking, tools);
            withoutPrompt = Render(tokenizer, messages, addGenerationPrompt: false, enableThinking, tools);
        }
        catch (Exception ex) when (ex is ChatTemplateRaiseException or FormatException or InvalidOperationException
            or NotSupportedException or ArgumentException)
        {
            // Encode retries and falls back on its own; a prompt this render cannot produce is parsed as plain content.
            return new ParserInitialState(false);
        }
        if (!withPrompt.StartsWith(withoutPrompt, StringComparison.Ordinal)) return new ParserInitialState(false);
        ReadOnlySpan<char> tail = withPrompt.AsSpan(withoutPrompt.Length);
        return new ParserInitialState(tail.LastIndexOf(open, StringComparison.Ordinal) > tail.LastIndexOf(close, StringComparison.Ordinal));
    }

    /// <summary>The prompt <paramref name="ids"/> starting with exactly one BOS when this template was built with <c>prependBos</c>.</summary>
    private int[] WithBos(ILlmTokenizer tokenizer, int[] ids)
        => _prependBos && tokenizer.BosId is int bos && (ids.Length == 0 || ids[0] != bos) ? [bos, .. ids] : ids;

    /// <summary>Renders a model-specific effort without retrying rejected inputs as a system-less conversation or falling back to ChatML.</summary>
    internal int[] EncodeWithEffort(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt,
        bool? enableThinking, IReadOnlyList<ToolSpec>? tools, double? effort)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(messages);
        string rendered = Render(tokenizer, messages, addGenerationPrompt, enableThinking, tools, effort);
        return WithBos(tokenizer, SpecialLiteralEscaper.EncodeRendered(rendered, tokenizer));
    }

    /// <summary>Renders the conversation through the model's Jinja template; an unset <paramref name="enableThinking"/> leaves <c>enable_thinking</c> undefined so <c>{% if enable_thinking is defined %}</c> branches fall through to the template's own default instead of being forced off.</summary>
    private string Render(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools, double? effort = null)
    {
        List<object?> msgList = new(messages.Count);
        foreach (ChatMessage m in messages)
            msgList.Add(MessageValue(m, tokenizer.SpecialLiterals));

        Dictionary<string, object?> context = new()
        {
            ["messages"] = msgList,
            ["add_generation_prompt"] = addGenerationPrompt,
            ["bos_token"] = tokenizer.BosToken ?? string.Empty,
            ["eos_token"] = tokenizer.EosToken ?? string.Empty,
            // Null rather than an empty list when nothing is offered: templates branch on `tools is not none`.
            ["tools"] = ToolsValue(tools, tokenizer.SpecialLiterals),
            ["documents"] = null,
        };
        if (enableThinking.HasValue)
            context["enable_thinking"] = enableThinking.Value;
        if (effort.HasValue)
            context["reasoning_effort"] = effort.Value;
        return _engine.Render(context);
    }

    /// <summary>The OpenAI-shaped message dictionary Hugging Face templates expect: <c>tool_calls[i].function.{name,arguments}</c> with arguments as a parsed object when they are JSON, plus <c>tool_call_id</c>, <c>name</c> and <c>reasoning_content</c> when set.</summary>
    // With render-image-blocks on, a turn with images renders its body as the content list the template reads: a text item per text block and an
    // image item per image block. Otherwise, or without an image block, the body is the plain string, as it always was.
    private object? ContentValue(ChatMessage m, IReadOnlyList<string> literals)
    {
        if (!_renderImageBlocks || m.Blocks is not { Count: > 0 } blocks || !blocks.Any(static b => b is ImageBlock))
            return SpecialLiteralEscaper.Escape(m.Content, literals);
        List<object?> items = new(blocks.Count);
        foreach (ContentBlock block in blocks)
        {
            items.Add(block switch
            {
                TextBlock text => new Dictionary<string, object?> { ["type"] = "text", ["text"] = SpecialLiteralEscaper.Escape(text.Text, literals) },
                ImageBlock => new Dictionary<string, object?> { ["type"] = "image" },
                _ => throw new NotSupportedException($"The Jinja templates do not render a {block.GetType().Name} in a message body."),
            });
        }
        return items;
    }

    private Dictionary<string, object?> MessageValue(ChatMessage m, IReadOnlyList<string> literals)
    {
        // Every string here came from the conversation (the user, a tool result or the model), so each one is escaped against the control literals.
        string role = m.Role == ToolRoleName ? _toolRole : m.Role;
        Dictionary<string, object?> value = new() { ["role"] = role, ["content"] = ContentValue(m, literals) };
        if (m.ToolCalls is { Count: > 0 })
        {
            List<object?> calls = new(m.ToolCalls.Count);
            foreach (ChatToolCall call in m.ToolCalls)
            {
                calls.Add(new Dictionary<string, object?>
                {
                    ["id"] = SpecialLiteralEscaper.Escape(call.Id, literals),
                    ["type"] = "function",
                    ["function"] = new Dictionary<string, object?>
                    {
                        ["name"] = SpecialLiteralEscaper.Escape(call.Name, literals),
                        // Escaped before parsing: the swapped character is valid inside a JSON string, so keys and values are both covered.
                        ["arguments"] = ArgumentsValue(SpecialLiteralEscaper.Escape(call.ArgumentsJson, literals)),
                    },
                });
            }
            value["tool_calls"] = calls;
        }
        if (m.ToolCallId is not null) value["tool_call_id"] = SpecialLiteralEscaper.Escape(m.ToolCallId, literals);
        if (m.Name is not null) value["name"] = SpecialLiteralEscaper.Escape(m.Name, literals);
        if (m.ReasoningContent is not null) value["reasoning_content"] = SpecialLiteralEscaper.Escape(m.ReasoningContent, literals);
        return value;
    }

    /// <summary>The role a tool result carries in a conversation (see <see cref="ChatMessage.Role"/>).</summary>
    private const string ToolRoleName = "tool";

    /// <summary>The parsed tool definitions, with every string in them (names, descriptions, schema keys and values) escaped like message content: tool metadata can come from outside the caller's control too.</summary>
    private static List<object?>? ToolsValue(IReadOnlyList<ToolSpec>? tools, IReadOnlyList<string> literals)
    {
        if (tools is not { Count: > 0 }) return null;
        List<object?> value = new(tools.Count);
        foreach (ToolSpec tool in tools) value.Add(EscapeGraph(Values.ParseJson(tool.Json), literals));
        return value;
    }

    /// <summary>Escapes every string, including dictionary keys, in a parsed JSON value graph.</summary>
    private static object? EscapeGraph(object? node, IReadOnlyList<string> literals)
    {
        switch (node)
        {
            case string s:
                return SpecialLiteralEscaper.Escape(s, literals);
            case List<object?> list:
                for (int i = 0; i < list.Count; i++) list[i] = EscapeGraph(list[i], literals);
                return list;
            case Dictionary<string, object?> dict:
                Dictionary<string, object?> escaped = new(dict.Count);
                foreach (KeyValuePair<string, object?> kv in dict)
                    escaped[SpecialLiteralEscaper.Escape(kv.Key, literals)] = EscapeGraph(kv.Value, literals);
                return escaped;
            default:
                return node;
        }
    }

    private static object? ArgumentsValue(string argumentsJson)
    {
        try
        {
            return Values.ParseJson(argumentsJson);
        }
        catch (JsonException)
        {
            // Not JSON: templates render a string argument verbatim through their `arguments is string` branch.
            return argumentsJson;
        }
    }

    /// <summary>Rewrites a conversation into the shape a system-less, strictly-alternating template accepts: system content folded into the first user turn, consecutive same-role turns merged (always merges, even if already valid).</summary>
    private static List<ChatMessage> NormalizeForStrictTemplate(IReadOnlyList<ChatMessage> messages)
    {
        // Pull system content aside (preserving order) and keep the rest.
        StringBuilder system = new();
        List<ChatMessage> rest = [];
        foreach (ChatMessage m in messages)
        {
            if (string.Equals(m.Role, "system", StringComparison.OrdinalIgnoreCase))
            {
                if (!string.IsNullOrEmpty(m.Content))
                {
                    if (system.Length > 0) system.Append("\n\n");
                    system.Append(m.Content);
                }
            }
            else
            {
                rest.Add(m);
            }
        }

        // Merge consecutive same-role turns so the sequence strictly alternates.
        List<ChatMessage> merged = [];
        foreach (ChatMessage m in rest)
        {
            if (merged.Count > 0 && string.Equals(merged[^1].Role, m.Role, StringComparison.OrdinalIgnoreCase))
            {
                string joined = string.IsNullOrEmpty(merged[^1].Content) ? (m.Content ?? "")
                    : string.IsNullOrEmpty(m.Content) ? merged[^1].Content
                    : merged[^1].Content + "\n\n" + m.Content;
                merged[^1] = merged[^1] with { Content = joined };
            }
            else
            {
                merged.Add(m);
            }
        }

        // Fold system content into the first user turn (or prepend one if the convo doesn't start with user).
        if (system.Length > 0)
        {
            if (merged.Count > 0 && string.Equals(merged[0].Role, "user", StringComparison.OrdinalIgnoreCase))
            {
                string content = string.IsNullOrEmpty(merged[0].Content) ? system.ToString()
                    : system + "\n\n" + merged[0].Content;
                merged[0] = merged[0] with { Content = content };
            }
            else
            {
                merged.Insert(0, ChatMessage.User(system.ToString()));
            }
        }
        return merged;
    }
}
