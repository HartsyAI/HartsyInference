namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>A point in a <see cref="Qwen3VlDecodeSession"/>'s stream: the tokens it held and the rotary position its next text token took.</summary>
/// <param name="Length">Tokens held.</param>
/// <param name="Position">The next text token's rotary position.</param>
public readonly record struct Qwen3VlSessionMark(int Length, int Position);
