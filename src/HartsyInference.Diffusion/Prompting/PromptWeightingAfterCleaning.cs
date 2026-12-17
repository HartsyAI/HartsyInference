using System.Collections.Generic;
using System.Text;

namespace HartsyInference.Diffusion.Prompting;

/// <summary>Parses the emphasis grammar of a prompt that is cleaned first, for a model whose upstream cleans the text
/// (ftfy, HTML unescape, whitespace) before tokenizing. Only the parentheses, backslashes and colons the user typed act
/// as grammar; those the cleaning makes (full-width <c>（ ）＼：</c> through NFKC, <c>&amp;#40;</c> through HTML
/// unescape) reach the tokenizer as plain text, as they do upstream.</summary>
public static class PromptWeightingAfterCleaning
{
    // Plane-16 private-use code points, which no cleaning step changes: the first four stand for typed grammar
    // characters while the text is cleaned, the next four for grammar characters the cleaning made.
    private const int TypedBase = 0x10FF00;
    private const int LiteralBase = 0x10FF10;
    private const string GrammarCharacters = "()\\:";

    /// <summary><paramref name="clean"/> on the whole prompt, then <see cref="PromptWeighting.Parse"/>, with the
    /// grammar taken only from what the user typed.</summary>
    public static IReadOnlyList<WeightedSpan> Parse(string prompt, Func<string, string> clean)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(clean);
        string cleaned = clean(Replace(prompt, GrammarCharacters, TypedBase));
        string marked = Replace(cleaned, GrammarCharacters, LiteralBase);
        string grammar = Restore(marked, TypedBase);
        IReadOnlyList<WeightedSpan> spans = PromptWeighting.Parse(grammar);
        List<WeightedSpan> result = new List<WeightedSpan>(spans.Count);
        foreach (WeightedSpan span in spans)
        {
            result.Add(span with { Text = Restore(span.Text, LiteralBase) });
        }
        return result;
    }

    private static string Replace(string text, string characters, int sentinelBase)
    {
        StringBuilder sb = new StringBuilder(text.Length);
        foreach (char c in text)
        {
            int index = characters.IndexOf(c);
            if (index < 0)
            {
                sb.Append(c);
            }
            else
            {
                sb.Append(char.ConvertFromUtf32(sentinelBase + index));
            }
        }
        return sb.ToString();
    }

    private static string Restore(string text, int sentinelBase)
    {
        string first = char.ConvertFromUtf32(sentinelBase);
        if (text.IndexOf(first[0]) < 0)
        {
            return text;
        }
        StringBuilder sb = new StringBuilder(text.Length);
        for (int i = 0; i < text.Length; i++)
        {
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length)
            {
                int codePoint = char.ConvertToUtf32(text[i], text[i + 1]);
                int index = codePoint - sentinelBase;
                if (index >= 0 && index < GrammarCharacters.Length)
                {
                    sb.Append(GrammarCharacters[index]);
                    i++;
                    continue;
                }
            }
            sb.Append(text[i]);
        }
        return sb.ToString();
    }
}
