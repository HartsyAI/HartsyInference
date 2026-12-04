namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>Size limits and the hidden-state capture of a <see cref="Qwen3VlDecodeSession"/>.</summary>
/// <param name="InitialCapacity">Tokens the KV cache starts with; it doubles as the session grows.</param>
/// <param name="MaxTokens">The most tokens the session holds before it refuses to grow.</param>
/// <param name="CaptureHiddenState">When set, the session keeps every token's hidden state at this transformers
/// <c>hidden_states</c> index <c>k</c> (1 to the layer count): the raw output of decoder layer <c>k - 1</c>, after its deepstack
/// addition and before the final norm. Duo's Intent reads <c>k = 50</c>. At <c>k</c> = the layer count this is the raw last layer, not
/// transformers' <c>hidden_states[-1]</c>, which is final-normed.</param>
public sealed record Qwen3VlSessionOptions(int InitialCapacity = 1024, int MaxTokens = 32768, int? CaptureHiddenState = null);
