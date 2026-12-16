namespace HartsyInference.Audio.Notation;

/// <summary>What kind of element a music-line token is.</summary>
internal enum AbcTokenKind
{
    Chord,
    Key,
    Note,
}

/// <summary>One token of a music line. Offsets index the text it was matched in.</summary>
internal readonly record struct AbcToken(
    AbcTokenKind Kind, int Start, int End, int TextStart, int TextEnd, int Accidental, char Note, int OctaveStart, int OctaveEnd,
    int DurationStart, int DurationEnd, bool Tie);
