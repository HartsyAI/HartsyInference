namespace HartsyInference.Engine.Services;

/// <summary>Output geometry, source rate, emitted frames, incomplete trailing group size and effective seed.</summary>
public sealed record LoxiEditResult(int Width, int Height, double Fps, int Frames, int TrailingFrames, int Seed);
