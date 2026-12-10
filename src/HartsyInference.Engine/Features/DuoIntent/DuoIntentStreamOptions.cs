namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>Limits of a <see cref="DuoIntentStream"/>.</summary>
/// <param name="MaxNewTokens">Most tokens decoded per chunk (upstream 128).</param>
/// <param name="MaxIntentTokens">Most tokens the conversation holds (upstream: the model's <c>max_position_embeddings</c>, 262,144).</param>
public sealed record DuoIntentStreamOptions(int MaxNewTokens = 128, int MaxIntentTokens = 262_144);
