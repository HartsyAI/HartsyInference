namespace HartsyInference.LLM.Sampling;

/// <summary>llama.cpp's presence and frequency penalties: a token that occurs <c>count</c> times in the penalty window loses <c>count *
/// frequency + presence</c> from its
/// logit, once per distinct token. It runs after <see cref="RepetitionPenaltyStep"/>, as llama.cpp's single penalties sampler applies the
/// repetition penalty and then this
/// subtraction to each token.</summary>
/// <remarks>The window and the counts are the same as the repetition penalty's: the last <c>lastN</c> entries of the history the chain is
/// given (the generated tokens, not the
/// prompt). One instance serves one generation from one thread, so the count array is sized once and reused.</remarks>
public sealed class CountPenaltyStep(float presence, float frequency, int lastN = -1) : ISamplerStep
{
    private readonly float _presence = presence;
    private readonly float _frequency = frequency;
    private readonly int _lastN = lastN;
    private int[] _counts = [];

    /// <inheritdoc/>
    public void Apply(Span<float> logits, IReadOnlyList<int> history)
    {
        if ((_presence == 0.0f && _frequency == 0.0f) || _lastN == 0)
        {
            return;
        }
        if (_counts.Length < logits.Length)
        {
            _counts = new int[logits.Length];
        }
        int start = PenaltyWindow.Start(history.Count, _lastN);
        for (int i = start; i < history.Count; i++)
        {
            int token = history[i];
            if ((uint)token < (uint)logits.Length)
            {
                _counts[token]++;
            }
        }
        // The second pass reads and clears each count, so a token seen several times is penalized once and the array is zero again for the next call.
        for (int i = start; i < history.Count; i++)
        {
            int token = history[i];
            if ((uint)token >= (uint)logits.Length || _counts[token] == 0)
            {
                continue;
            }
            logits[token] -= _counts[token] * _frequency + _presence;
            _counts[token] = 0;
        }
    }
}
