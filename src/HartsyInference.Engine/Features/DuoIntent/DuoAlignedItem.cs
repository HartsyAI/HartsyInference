namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>One word (or phrase) of the user's transcript with its forced-alignment times, in milliseconds from the recording's start.</summary>
public readonly record struct DuoAlignedItem(string Text, double StartMs, double EndMs);
