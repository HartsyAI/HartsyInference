namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>A point in a <see cref="Qwen3VlDecodeSession"/>'s stream: the tokens it held and the rotary position its next text token took.</summary>
/// <param name="Length">Tokens held.</param>
/// <param name="Position">The next text token's rotary position.</param>
/// <param name="Epoch">The session's history epoch when the mark was taken; a rewind or reset starts a new one, so a mark from before it no
/// longer names this stream's tokens and is refused.</param>
public readonly record struct Qwen3VlSessionMark(int Length, int Position, long Epoch = 0);
