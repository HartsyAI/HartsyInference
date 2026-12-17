namespace HartsyInference.ModelAssets.Json;

/// <summary>An integer literal kept as its digits, so a value past 64 bits survives like Python's <c>int</c>.</summary>
public readonly record struct PyInt(string Digits);
