namespace HartsyInference.Engine.Requests;

/// <summary>A half-open interval on the first reference video's playback timeline. The original audio is copied by default.</summary>
public sealed record VideoEditRange(double StartSeconds, double EndSeconds, bool PreserveAudio = true);
