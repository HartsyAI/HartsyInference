using System.Text.RegularExpressions;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The two texts that condition the flow stage of ACE Music V1 Flash, in the form it was trained with.</summary>
/// <remarks>Follows <c>acemusic/lm/conditions.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
/// <param name="Prompt">The instruction, the caption and the song's metadata.</param>
/// <param name="Lyrics">The language code and the lyrics.</param>
public sealed partial record AceFlashCondition(string Prompt, string Lyrics)
{
    /// <summary>What the language line says for a song without sung words.</summary>
    private const string NoWords = "zxx";

    private const string Missing = "N/A";

    /// <summary>The condition of a song: what its plan says, with the request's caption when the plan has none.</summary>
    public static AceFlashCondition From(AceFlashPlan plan, double duration, string caption, string lyrics)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(caption);
        ArgumentNullException.ThrowIfNull(lyrics);
        string time = Meta(plan.TimeSignature);
        if (time != Missing && time.Replace("time signature", "", StringComparison.Ordinal).Trim() is var bare) time = bare.Length == 0 ? Missing : bare;
        string described = plan.Caption is { Length: > 0 } planned ? planned : caption;
        return new AceFlashCondition(
            $"# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{described}\n\n# Metas\n- bpm: {Meta(plan.Bpm)}\n"
            + $"- timesignature: {time}\n- keyscale: {Meta(plan.KeyScale)}\n- duration: {(long)Math.Ceiling(duration)} seconds\n<|endoftext|>\n",
            $"# Languages\n{Language(plan.Language, lyrics)}\n\n# Lyric\n{lyrics}<|endoftext|>\n");
    }

    /// <summary>The language line: <c>zxx</c> when nothing is sung, else the plan's first code. A plan without one gets <c>en</c>, as in ComfyUI; upstream runs a language
    /// identifier over the lyrics there.</summary>
    internal static string Language(string? planned, string lyrics)
    {
        if (string.IsNullOrWhiteSpace(Tag().Replace(lyrics, " "))) return NoWords;
        string first = (planned ?? "").Split(',')[0].Trim();
        return first is "" or "unknown" or "und" or NoWords or "None" or "none" or "null" or Missing ? "en" : first;
    }

    private static string Meta(string? value)
    {
        string text = (value ?? "").Trim();
        return text is "" or "-1" or "None" or "none" or "null" ? Missing : text;
    }

    [GeneratedRegex(@"\[[^\]]*\]")]
    private static partial Regex Tag();
}
