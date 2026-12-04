using System.Text;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>The Intent tokenizer as upstream calls it: <c>tokenizer(text, add_special_tokens=False)</c> (added tokens such as <c>&lt;wait&gt;</c>
/// and <c>&lt;|video_pad|&gt;</c> are split out of the text), character offsets per token, and
/// <c>decode(..., skip_special_tokens=False)</c>.</summary>
/// <remarks>Offsets are derived from each token's bytes: a token covers the characters its bytes fall in, so the two tokens of a character
/// split across byte-level pieces both cover that character, as Hugging Face's offset mapping does. Offsets are UTF-16 indices.</remarks>
public sealed class DuoIntentTokens
{
    /// <summary>Wraps <paramref name="tokenizer"/>, which must report token bytes (<see cref="ILlmTokenizer.TokenBytes"/>).</summary>
    public DuoIntentTokens(ILlmTokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        if (tokenizer.TokenBytes(0, includeSpecial: true) is null)
            throw new ArgumentException("The Intent needs a tokenizer that reports token bytes, for offsets and decoding.", nameof(tokenizer));
        Tokenizer = tokenizer;
    }

    /// <summary>The wrapped tokenizer.</summary>
    public ILlmTokenizer Tokenizer { get; }

    /// <summary>The id of a protocol token (<c>&lt;wait&gt;</c>, <c>&lt;|im_end|&gt;</c>), which must encode to exactly one id.</summary>
    /// <exception cref="InvalidDataException">The literal is not one token.</exception>
    public int Id(string literal)
    {
        int[] ids = Encode(literal);
        return ids.Length == 1 ? ids[0] : throw new InvalidDataException($"'{literal}' encodes to {ids.Length} tokens, not one.");
    }

    /// <summary>Encodes text with added tokens recognised (upstream's <c>add_special_tokens=False</c> encode).</summary>
    public int[] Encode(string text) => Tokenizer.Encode(text, addSpecial: true);

    /// <summary>Encodes text and returns each token's character span <c>[Start, End)</c> in <paramref name="text"/>.</summary>
    /// <exception cref="InvalidDataException">The tokens' bytes do not spell the text (a normalising tokenizer).</exception>
    /// <exception cref="NotSupportedException">The text is not in Unicode NFC: the tokenizer composes it first, and mapping offsets back
    /// through that is not implemented.</exception>
    public (int[] Ids, (int Start, int End)[] Offsets) EncodeWithOffsets(string text)
    {
        if (!text.IsNormalized(NormalizationForm.FormC))
            throw new NotSupportedException("Intent text with decomposed characters (not Unicode NFC) has no token offsets here; compose it first.");
        int[] ids = Encode(text);
        byte[] utf8 = Encoding.UTF8.GetBytes(text);
        int[] charOfByte = new int[utf8.Length];
        int b = 0;
        for (int c = 0; c < text.Length; c++)
        {
            int width = char.IsHighSurrogate(text[c]) && c + 1 < text.Length ? 2 : 1;
            int bytes = Encoding.UTF8.GetByteCount(text.AsSpan(c, width));
            for (int k = 0; k < bytes; k++) charOfByte[b++] = c;
            c += width - 1;
        }
        (int, int)[] offsets = new (int, int)[ids.Length];
        int at = 0;
        for (int i = 0; i < ids.Length; i++)
        {
            byte[] piece = Tokenizer.TokenBytes(ids[i], includeSpecial: true) ?? [];
            if (piece.Length == 0 || at + piece.Length > utf8.Length || !piece.AsSpan().SequenceEqual(utf8.AsSpan(at, piece.Length)))
                throw new InvalidDataException("The tokenizer's pieces do not spell the input text, so offsets cannot be derived.");
            int first = charOfByte[at], last = charOfByte[at + piece.Length - 1];
            int end = last + (char.IsHighSurrogate(text[last]) ? 2 : 1);
            offsets[i] = (first, end);
            at += piece.Length;
        }
        if (at != utf8.Length) throw new InvalidDataException("The tokenizer's pieces do not cover the input text.");
        return (ids, offsets);
    }

    /// <summary>Decodes with special tokens kept (upstream's <c>skip_special_tokens=False, clean_up_tokenization_spaces=False</c>).</summary>
    public string Decode(IEnumerable<int> ids)
    {
        List<byte> bytes = [];
        foreach (int id in ids) bytes.AddRange(Tokenizer.TokenBytes(id, includeSpecial: true) ?? []);
        return Encoding.UTF8.GetString([.. bytes]);
    }
}
