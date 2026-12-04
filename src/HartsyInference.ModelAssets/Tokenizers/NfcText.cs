using System.Text;

namespace HartsyInference.ModelAssets.Tokenizers;

/// <summary>Unicode NFC for tokenizer input that may hold lone surrogates, which <see cref="string.Normalize(NormalizationForm)"/> and
/// <see cref="string.IsNormalized(NormalizationForm)"/> refuse with an exception.</summary>
/// <remarks>A lone surrogate becomes U+FFFD first: the byte-level encoder already turned it into U+FFFD's bytes before NFC was applied, so
/// text that encoded before still encodes the same way.</remarks>
public static class NfcText
{
    /// <summary>The text composed to NFC, lone surrogates replaced by U+FFFD.</summary>
    public static string Compose(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        string valid = ReplaceLoneSurrogates(text);
        return valid.IsNormalized(NormalizationForm.FormC) ? valid : valid.Normalize(NormalizationForm.FormC);
    }

    /// <summary>Whether composing changes anything other than lone surrogates.</summary>
    public static bool IsComposed(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return ReplaceLoneSurrogates(text).IsNormalized(NormalizationForm.FormC);
    }

    /// <summary>The text with every unpaired surrogate replaced by U+FFFD; the same instance when there is none.</summary>
    public static string ReplaceLoneSurrogates(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        StringBuilder? fixedText = null;
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            bool paired = char.IsHighSurrogate(c) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]);
            if (paired)
            {
                fixedText?.Append(c).Append(text[i + 1]);
                i++;
                continue;
            }
            if (char.IsSurrogate(c))
            {
                fixedText ??= new StringBuilder(text.Length).Append(text, 0, i);
                fixedText.Append('�');
                continue;
            }
            fixedText?.Append(c);
        }
        return fixedText?.ToString() ?? text;
    }
}
