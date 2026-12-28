namespace HartsyInference.Engine.Services;

/// <summary>Information about the completed silent WearAct clip and its effective seed.</summary>
public sealed record WearActResult(int Width, int Height, double Fps, int Frames, int Seed);
