namespace HartsyInference.Voice.Turns.Fish;

/// <summary>One 320 ms decision before and after event smoothing and turn validation.</summary>
/// <param name="Raw">The highest of the eight turn logits.</param>
/// <param name="Aggregated">The event after two-window scoring and duplicate suppression.</param>
/// <param name="Decoded">The event to deliver to the conversation.</param>
/// <param name="ResetPrefix">When present, start a new model context with this background token on the next window.</param>
public readonly record struct FishTurnDecision(FishTurnToken Raw, FishTurnToken Aggregated, FishTurnToken Decoded,
    FishTurnToken? ResetPrefix);
