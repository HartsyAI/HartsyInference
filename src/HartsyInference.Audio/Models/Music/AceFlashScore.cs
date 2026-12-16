using System.Text.RegularExpressions;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The score that the ACE Music V1 Flash language model writes in ABC notation between a song's plan and its music tokens.</summary>
/// <remarks>Ported from <c>acemusic/lm/stages.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit
/// 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
internal static partial class AceFlashScore
{
    /// <summary>What opens and ends the score in the model's text. Neither is a token of its own.</summary>
    internal const string Start = "<abc>", End = "</abc>";

    /// <summary>The score through its last complete bar, or null when it has none with a note or a rest.</summary>
    internal static string? CompleteBars(string text)
    {
        Match key = KeyLine().Match(text);
        if (!key.Success) return null;
        int body = key.Index + key.Length;
        // Comments and quoted chord names can hold bar characters.
        string notation = NotNotation().Replace(text[body..], match => new string(' ', match.Length));
        Match? bar = BarLine().Matches(notation).LastOrDefault();
        if (bar is null) return null;
        int end = bar.Index + bar.Length;
        return notation.AsSpan(0, end).ContainsAny("ABCDEFGabcdefgzZ") ? text[..(body + end)] : null;
    }

    [GeneratedRegex(@"^K:[^\n]*\n", RegexOptions.Multiline | RegexOptions.CultureInvariant)]
    private static partial Regex KeyLine();

    [GeneratedRegex("""^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*""", RegexOptions.Multiline | RegexOptions.CultureInvariant)]
    private static partial Regex NotNotation();

    [GeneratedRegex(@"\|(?:\||\]|:)?|:\|", RegexOptions.CultureInvariant)]
    private static partial Regex BarLine();
}
