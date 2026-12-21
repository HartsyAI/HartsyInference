using HartsyInference.Core.Exceptions;

namespace HartsyInference.Audio.Notation;

/// <summary>A score the reader refuses. Line and column count from 1.</summary>
public sealed class AbcScoreException : HartsyInferenceException
{
    /// <summary>Creates the exception for the problem at a place.</summary>
    public AbcScoreException(ScoreProblem problem)
        : base($"Line {problem.Line}, column {problem.Column}: {problem.Message}")
    {
        Line = problem.Line;
        Column = problem.Column;
        Problem = problem.Message;
    }

    /// <summary>The line of the problem, from 1.</summary>
    public int Line { get; }

    /// <summary>The column of the problem, from 1.</summary>
    public int Column { get; }

    /// <summary>The problem without its place.</summary>
    public string Problem { get; }
}
