namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Encodes request text so that none of the tokenizer's control literals (<c>&lt;|im_end|&gt;</c>, <c>&lt;think&gt;</c>, <c>&lt;SPECIAL_100&gt;</c> ...) becomes a
/// control token, the way <c>apply_chat_template(sanitize_control_tokens=True)</c> of transformers does: the text is cut at every literal, the longest literal first
/// and the leftmost match winning, and each piece, the literal itself included, is encoded as plain text on its own. Pieces are encoded separately, so a merge never
/// crosses a cut; encoding the whole text in one run gives different ids whenever a literal sits next to text that would merge with it.</summary>
public static class SpecialSplitEncoder
{
    /// <summary>The ids of <paramref name="text"/> as plain text, cut at every literal in <see cref="ILlmTokenizer.SpecialLiterals"/>. Text without a literal is one
    /// <see cref="ILlmTokenizer.EncodeOrdinary"/> run.</summary>
    public static int[] EncodeAsText(ILlmTokenizer tokenizer, string text)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(text);
        IReadOnlyList<string> literals = tokenizer.SpecialLiterals;
        if (literals.Count == 0 || text.Length == 0) return tokenizer.EncodeOrdinary(text);
        List<int> ids = new(text.Length / 3 + 8);
        int start = 0;
        int i = 0;
        while (i < text.Length)
        {
            string? literal = LiteralAt(text, i, literals);
            if (literal is null)
            {
                i++;
                continue;
            }
            Append(tokenizer, text.AsSpan(start, i - start), ids);
            Append(tokenizer, literal, ids);
            i += literal.Length;
            start = i;
        }
        Append(tokenizer, text.AsSpan(start), ids);
        return [.. ids];
    }

    /// <summary>The longest literal that starts at <paramref name="at"/> (<paramref name="literals"/> are ordered longest first), or null.</summary>
    private static string? LiteralAt(string text, int at, IReadOnlyList<string> literals)
    {
        foreach (string literal in literals)
        {
            if (literal.Length > 0 && string.CompareOrdinal(text, at, literal, 0, literal.Length) == 0) return literal;
        }
        return null;
    }

    private static void Append(ILlmTokenizer tokenizer, ReadOnlySpan<char> piece, List<int> ids)
    {
        if (!piece.IsEmpty) ids.AddRange(tokenizer.EncodeOrdinary(piece.ToString()));
    }
}
