using System.Text;
using System.Text.RegularExpressions;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The prompt text of the ACE Music V1 Flash language model, byte for byte as upstream's <c>lm/contract.py</c> writes it: the model continues this text, so a
/// changed space changes the song.</summary>
/// <remarks>Ported from github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
public static partial class AceFlashPrompt
{
    /// <summary>The description and the lyrics with their headings are cut at this many characters, as in training.</summary>
    public const int MaxUserCharacters = 4096;

    private const string System = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
    private const string Instrumental = "[Instrumental]";
    private const string InvisibleMarks = "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069";

    /// <summary>The whole chat prompt up to the assistant's turn. <paramref name="score"/> tells the model to write a score before the
    /// music.</summary>
    public static string Chat(string caption, string? lyrics, bool score) =>
        $"<|im_start|>system\n{System}<|im_end|>\n<|im_start|>user\n{User(caption, lyrics)}\n\n# Reference\nnone\n"
        + $"use_abc: {(score ? "true" : "false")}<|im_end|>\n<|im_start|>assistant\n";

    /// <summary>The description and the lyrics under their headings, cut at <see cref="MaxUserCharacters"/>.</summary>
    /// <exception cref="ArgumentException">The description is empty.</exception>
    public static string User(string caption, string? lyrics)
    {
        string text = Compose(caption, lyrics);
        return text[..CutIndex(text)];
    }

    /// <summary>True when the description and lyrics are longer than the model reads, so the end of the lyrics is lost.</summary>
    public static bool IsCut(string caption, string? lyrics)
    {
        string text = Compose(caption, lyrics);
        return CutIndex(text) < text.Length;
    }

    private static string Compose(string caption, string? lyrics)
    {
        ArgumentNullException.ThrowIfNull(caption);
        string description = caption.TrimStart('\ufeff').Trim();
        if (description.Length == 0) throw new ArgumentException("A song needs a description of its style.", nameof(caption));
        string words = string.Join('\n', Lines((lyrics ?? "").TrimStart('\ufeff')).Select(line => line.Trim()));
        return $"# Caption\n{description}\n\n# Lyric\n{(IsInstrumental(words) ? Instrumental : words)}\n";
    }

    /// <summary>True when the text holds nothing to sing: only blank lines, section tags and time stamps.</summary>
    public static bool IsInstrumental(string? lyrics)
    {
        foreach (string line in Lines(lyrics ?? ""))
        {
            string text = line.Trim().Trim(InvisibleMarks.ToCharArray()).Trim();
            if (text.Length > 0 && !WildcardTag().IsMatch(text) && !TagsOnly().IsMatch(text)) return false;
        }
        return true;
    }

    /// <summary>The lines of a text as Python's <c>splitlines</c> splits it: every line boundary Unicode names, and no empty line after a final one.</summary>
    private static List<string> Lines(string text)
    {
        List<string> lines = [];
        StringBuilder line = new();
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c is '\n' or '\r' or '\v' or '\f' or '\u001c' or '\u001d' or '\u001e' or '\u0085' or '\u2028' or '\u2029')
            {
                if (c == '\r' && i + 1 < text.Length && text[i + 1] == '\n') i++;
                lines.Add(line.ToString());
                line.Clear();
                continue;
            }
            line.Append(c);
        }
        if (line.Length > 0) lines.Add(line.ToString());
        return lines;
    }

    /// <summary>Where <see cref="MaxUserCharacters"/> code points of the text end.</summary>
    private static int CutIndex(string text)
    {
        int index = 0;
        for (int count = 0; index < text.Length && count < MaxUserCharacters; count++)
        {
            index += char.IsSurrogatePair(text, index) ? 2 : 1;
        }
        return index;
    }

    [GeneratedRegex(@"\A\[\s*\*\s*\]\z", RegexOptions.CultureInvariant)]
    private static partial Regex WildcardTag();

    [GeneratedRegex(@"\A(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+\z", RegexOptions.CultureInvariant)]
    private static partial Regex TagsOnly();
}
