namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>One request's user side: the speech tokens (for the gate), each chunk's token ids and text, and each chunk's video.</summary>
public sealed record DuoIntentRequest(IReadOnlyList<DuoUserToken> Tokens, IReadOnlyList<int[]> BodyIds, IReadOnlyList<string> BodyTexts,
    IReadOnlyList<DuoIntentVisual> Visuals);
