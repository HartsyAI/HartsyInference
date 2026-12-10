namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>One finished Qwen3-VL reply.</summary>
/// <param name="Tokens">The generated token ids, without the end-of-turn token.</param>
/// <param name="HitTokenLimit">True when generation stopped at the token limit rather than at the end of the turn.</param>
public sealed record Qwen3VlGeneration(string Text, IReadOnlyList<int> Tokens, int PromptTokens, bool HitTokenLimit);
