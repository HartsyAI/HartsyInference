namespace HartsyInference.Audio.Notation;

/// <summary>Matches the tokens of a music line: a quoted chord, an inline key, or a note or rest with its marks.</summary>
internal static class AbcTokenizer
{
    /// <summary>Accidental of a note token as written: none, or one of the five marks.</summary>
    internal const int NoAccidental = int.MinValue;

    /// <summary>Tries to read a token at <paramref name="pos"/>, looking no further than <paramref name="limit"/>.</summary>
    internal static bool TryMatch(string s, int pos, int limit, out AbcToken token)
    {
        token = default;
        char c = s[pos];
        if (c == '"')
        {
            int close = pos + 1;
            while (close < limit && s[close] != '"' && s[close] != '\n') close++;
            if (close >= limit || s[close] != '"') return false;
            token = new AbcToken(AbcTokenKind.Chord, pos, close + 1, pos + 1, close, NoAccidental, '\0', 0, 0, 0, 0, false);
            return true;
        }
        if (c == '[')
        {
            if (pos + 3 >= limit || s[pos + 1] != 'K' || s[pos + 2] != ':') return false;
            int close = pos + 3;
            while (close < limit && s[close] != ']' && s[close] != '\n') close++;
            if (close >= limit || s[close] != ']' || close == pos + 3) return false;
            token = new AbcToken(AbcTokenKind.Key, pos, close + 1, pos + 3, close, NoAccidental, '\0', 0, 0, 0, 0, false);
            return true;
        }
        int cursor = pos;
        int accidental = NoAccidental;
        if (c == '^' || c == '_')
        {
            bool doubled = cursor + 1 < limit && s[cursor + 1] == c;
            accidental = c == '^' ? (doubled ? 2 : 1) : (doubled ? -2 : -1);
            cursor += doubled ? 2 : 1;
        }
        else if (c == '=')
        {
            accidental = 0;
            cursor++;
        }
        if (cursor >= limit || !IsNoteLetter(s[cursor])) return false;
        char note = s[cursor++];
        int octaveStart = cursor;
        while (cursor < limit && (s[cursor] == ',' || s[cursor] == '\'')) cursor++;
        int durationStart = cursor;
        while (cursor < limit && s[cursor] >= '0' && s[cursor] <= '9') cursor++;
        int durationEnd = cursor;
        bool tie = cursor < limit && s[cursor] == '-';
        if (tie) cursor++;
        token = new AbcToken(AbcTokenKind.Note, pos, cursor, pos, cursor, accidental, note, octaveStart, durationStart, durationStart, durationEnd, tie);
        return true;
    }

    private static bool IsNoteLetter(char c) => (c >= 'A' && c <= 'G') || (c >= 'a' && c <= 'g') || c == 'z';
}
