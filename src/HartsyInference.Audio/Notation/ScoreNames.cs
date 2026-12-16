namespace HartsyInference.Audio.Notation;

/// <summary>Strict reading of the option words callers pass for voices and overlap policies: the exact names only, never a number or a list.</summary>
public static class ScoreNames
{
    /// <summary>Reads <c>vocal</c> or <c>ins</c>, in any case.</summary>
    public static bool TryVoice(string? value, out ScoreVoiceName voice)
    {
        voice = ScoreVoiceName.Vocal;
        if (string.Equals(value, "vocal", StringComparison.OrdinalIgnoreCase)) return true;
        if (!string.Equals(value, "ins", StringComparison.OrdinalIgnoreCase)) return false;
        voice = ScoreVoiceName.Ins;
        return true;
    }

    /// <summary>Reads <c>vocal</c> or <c>error</c>, in any case.</summary>
    public static bool TryOverlap(string? value, out OverlapPolicy overlap)
    {
        overlap = OverlapPolicy.Vocal;
        if (string.Equals(value, "vocal", StringComparison.OrdinalIgnoreCase)) return true;
        if (!string.Equals(value, "error", StringComparison.OrdinalIgnoreCase)) return false;
        overlap = OverlapPolicy.Error;
        return true;
    }
}
