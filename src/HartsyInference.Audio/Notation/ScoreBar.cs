namespace HartsyInference.Audio.Notation;

/// <summary>One bar of one voice. A compressed <c>Z3</c> is three bars that share one range.</summary>
public readonly record struct ScoreBar(long Start, long Length, int Numerator, int Denominator, SourceRange Range)
{
    /// <summary>Whether two bars have the same place and meter, wherever they are written.</summary>
    public bool SameGrid(ScoreBar other)
        => Start == other.Start && Length == other.Length && Numerator == other.Numerator && Denominator == other.Denominator;
}
