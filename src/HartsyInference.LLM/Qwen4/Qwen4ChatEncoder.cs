using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// The Qwen4 chat protocol, the subset phase 4 builds: system, user and assistant turns (assistant with reasoning and
/// content), reasoning effort, and the generation prompt. Port of <c>encoding_qwen4.py</c> at transformers c7dbc44, which
/// tokenizes each segment on its own. Scaffolding segments recognise control tokens; data segments never do, so user
/// text cannot inject a turn. Tools, tool results and <c>preserve_thinking=false</c> are refused by name.
/// </summary>
public static class Qwen4ChatEncoder
{
    /// <summary>The pre-tokenizer of the Qwen4 BPE (tiktoken's <c>pat_str</c>, in .NET regex syntax).</summary>
    public const string PreTokenPattern =
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)" +
        @"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+" +
        @"|\p{N}" +
        @"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*" +
        @"|\s*[\r\n]+" +
        @"|\s+(?!\S)" +
        @"|\s+";

    /// <summary>The control tokens the subset uses (the reference's known specials), as (literal, id).</summary>
    public static readonly (string Token, int Id)[] Specials =
    [
        ("<|endoftext|>", 248044),
        ("<|im_start|>", 248045),
        ("<|im_end|>", 248046),
        ("<think>", 248068),
        ("</think>", 248069),
    ];

    private const string ImStart = "<|im_start|>", ImEnd = "<|im_end|>", ThinkOpen = "<think>", ThinkClose = "</think>";

    private static readonly string[] Efforts = ["xhigh", "high", "low", "off"];

    /// <summary>The three control ids an image run is framed by: <c>&lt;|vision_start|&gt;</c>, the placeholder, <c>&lt;|vision_end|&gt;</c>.</summary>
    public readonly record struct VisionLayout(int VisionStart, int ImagePad, int VisionEnd);

    /// <summary>One piece of a message's content: a text run (<paramref name="Text"/> set), or an image of <paramref name="ImageTokens"/> placeholders.</summary>
    public readonly record struct Piece(string? Text, int ImageTokens = 0);

    /// <summary>One message of the subset. <paramref name="Reasoning"/> is the assistant's reasoning, when it has any. <paramref name="Pieces"/>, when set,
    /// replaces <paramref name="Content"/> and interleaves text and image runs (user turns only).</summary>
    public sealed record Message(string Role, string? Content, string? Reasoning = null, IReadOnlyList<Piece>? Pieces = null);

    /// <summary>A rendered segment: its text, and whether control tokens in it are recognised. <paramref name="RawIds"/>, when set, is the segment's
    /// token ids as they are (an image run's placeholders), and <paramref name="Text"/> is then only for the rendered text.</summary>
    public readonly record struct Segment(string Text, bool AllowSpecial, int[]? RawIds = null);

    /// <summary>Builds the segments of a conversation, as <c>Qwen4ChatEncoder.encode</c> does for this subset.</summary>
    /// <param name="vision">The image control ids, when the conversation may carry images; null refuses image pieces.</param>
    /// <exception cref="NotSupportedException">Tools, tool results, or an unbuilt option were asked for.</exception>
    public static IReadOnlyList<Segment> Encode(IReadOnlyList<Message> messages, string reasoningEffort = "high", bool addGenerationPrompt = false,
        bool preserveThinking = true, bool hasTools = false, VisionLayout? vision = null)
    {
        ArgumentNullException.ThrowIfNull(messages);
        if (hasTools) throw new NotSupportedException("Tools are not built in the phase 4 chat encoder.");
        if (!preserveThinking) throw new NotSupportedException("preserve_thinking=false is not built in the phase 4 chat encoder.");
        if (Array.IndexOf(Efforts, reasoningEffort) < 0)
            throw new ArgumentException($"Unsupported reasoning_effort '{reasoningEffort}'.", nameof(reasoningEffort));

        List<Segment> segs = [];
        // The reference inserts the effort instruction as a leading system turn for every effort level.
        Message[] all = [new Message("system", $"Reasoning effort is set to {reasoningEffort}."), .. messages];
        foreach (Message m in all)
        {
            string role = m.Role == "developer" ? "system" : m.Role;   // the reference maps developer to system first
            switch (role)
            {
                case "system":
                case "user":
                    Sp(segs, $"{ImStart}{role}\n");
                    if (m.Pieces is null)
                        Dt(segs, m.Content ?? "");
                    else
                    {
                        if (role != "user") throw new NotSupportedException("Images are built in user turns only.");
                        foreach (Piece p in m.Pieces)
                        {
                            if (p.Text is not null) { Dt(segs, p.Text); continue; }
                            if (vision is not { } v) throw new NotSupportedException("This conversation has no vision layout, so an image piece is refused.");
                            if (p.ImageTokens < 1) throw new ArgumentException("An image run needs at least one placeholder.", nameof(messages));
                            Raw(segs, [v.VisionStart, .. Enumerable.Repeat(v.ImagePad, p.ImageTokens), v.VisionEnd]);
                        }
                    }
                    Sp(segs, $"{ImEnd}\n");
                    break;
                case "assistant":
                    // An assistant turn renders its Content only, so pieces (images) would be dropped silently: refuse them by name.
                    if (m.Pieces is not null && m.Pieces.Any(p => p.Text is null))
                        throw new NotSupportedException("Qwen4 image input is built in user turns only; an assistant image piece is refused by name.");
                    RenderAssistant(segs, m);
                    break;
                case "tool":
                    throw new NotSupportedException("Tool results are not built in the phase 4 chat encoder.");
                default:
                    throw new ArgumentException($"Unsupported message role '{role}'.", nameof(messages));
            }
        }

        if (addGenerationPrompt)
        {
            Sp(segs, $"{ImStart}assistant\n");
            Sp(segs, ThinkOpen);
            if (reasoningEffort == "off") Sp(segs, ThinkClose);
        }
        return segs;
    }

    /// <summary>The rendered text, the concatenation of the segments.</summary>
    public static string RenderText(IReadOnlyList<Segment> segments) => string.Concat(segments.Select(s => s.Text));

    /// <summary>Token ids of a conversation: each segment is tokenized on its own, as the reference does.</summary>
    public static int[] Tokenize(IReadOnlyList<Segment> segments, ILlmTokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        List<int> ids = [];
        foreach (Segment s in segments) ids.AddRange(TokenizeSegment(s, tokenizer));
        return [.. ids];
    }

    private static void RenderAssistant(List<Segment> segs, Message m)
    {
        Sp(segs, $"{ImStart}assistant\n");
        string content = PyStrip(m.Content ?? "");
        string reasoning = PyStrip(m.Reasoning ?? "");
        Sp(segs, ThinkOpen);
        Dt(segs, reasoning);
        Sp(segs, ThinkClose);
        Dt(segs, content);
        Sp(segs, ImEnd);
        Sp(segs, "\n");
    }

    /// <summary>Python's <c>str.strip()</c>: whitespace per <c>str.isspace</c>, which includes U+001C to U+001F (.NET does not).</summary>
    private static string PyStrip(string text)
    {
        static bool IsSpace(char c) => char.IsWhiteSpace(c) || (c >= '' && c <= '');
        int start = 0, end = text.Length;
        while (start < end && IsSpace(text[start])) start++;
        while (end > start && IsSpace(text[end - 1])) end--;
        return text[start..end];
    }

    private static void Sp(List<Segment> segs, string text)
    {
        if (text.Length > 0) segs.Add(new Segment(text, AllowSpecial: true));
    }

    private static void Dt(List<Segment> segs, string text)
    {
        if (text.Length > 0) segs.Add(new Segment(text, AllowSpecial: false));
    }

    private static void Raw(List<Segment> segs, int[] ids) => segs.Add(new Segment("", AllowSpecial: false, RawIds: ids));

    private static int[] TokenizeSegment(Segment s, ILlmTokenizer tokenizer)
    {
        if (s.RawIds is not null) return s.RawIds;
        if (!s.AllowSpecial) return tokenizer.EncodeOrdinary(s.Text);
        // Scaffolding: a control token is its id; the text between control tokens is ordinary.
        List<int> ids = [];
        int i = 0;
        while (i < s.Text.Length)
        {
            (string Token, int Id)? hit = null;
            foreach ((string token, int id) in Specials)
            {
                if (string.CompareOrdinal(s.Text, i, token, 0, token.Length) == 0) { hit = (token, id); break; }
            }
            if (hit is { } h)
            {
                ids.Add(h.Id);
                i += h.Token.Length;
                continue;
            }
            int next = i + 1;
            while (next < s.Text.Length && !StartsWithSpecial(s.Text, next)) next++;
            ids.AddRange(tokenizer.EncodeOrdinary(s.Text[i..next]));
            i = next;
        }
        return [.. ids];
    }

    private static bool StartsWithSpecial(string text, int at)
    {
        foreach ((string token, _) in Specials)
            if (string.CompareOrdinal(text, at, token, 0, token.Length) == 0) return true;
        return false;
    }
}
