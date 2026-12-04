namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>One ChatML message of the Intent conversation.</summary>
public readonly record struct DuoIntentMessage(string Role, string Content);
