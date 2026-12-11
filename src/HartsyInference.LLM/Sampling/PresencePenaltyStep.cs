namespace HartsyInference.LLM.Sampling;

/// <summary>Subtracts <paramref name="penalty"/> once from the logit of every token already in the history, however often it occurs: the
/// OpenAI and vLLM <c>presence_penalty</c> over the generated tokens. Zero leaves logits unchanged.</summary>
public sealed class PresencePenaltyStep(float penalty) : ISamplerStep
{
    private readonly float _penalty = penalty;
    private readonly HashSet<int> _seen = [];
    private int _read;

    /// <inheritdoc/>
    /// <remarks>A chain lives for one generation, so the history only grows and each entry is read once.</remarks>
    public void Apply(Span<float> logits, IReadOnlyList<int> history)
    {
        if (_penalty == 0f)
            return;
        for (; _read < history.Count; _read++) _seen.Add(history[_read]);
        foreach (int token in _seen)
        {
            if ((uint)token < (uint)logits.Length) logits[token] -= _penalty;
        }
    }
}
