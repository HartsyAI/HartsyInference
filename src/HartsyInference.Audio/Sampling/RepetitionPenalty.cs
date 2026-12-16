namespace HartsyInference.Audio.Sampling;

/// <summary>HuggingFace-style repetition penalty applied to a logit buffer before sampling. Free-running AR
/// TTS LMs run unconditioned (no reference voice) drift into degenerate loops / trailing babble; penalizing
/// recently-emitted token ids suppresses that tail. Callers pre-shape the logit buffer per
/// <see cref="NucleusSampler"/>'s contract. A penalty of 1.0 is a no-op.</summary>
public static class RepetitionPenalty
{
    /// <summary>Divides the logit of each recently-emitted token by <paramref name="penalty"/> when positive,
    /// multiplies when negative (the HF <c>RepetitionPenaltyLogitsProcessor</c> rule). No-op when
    /// <paramref name="penalty"/> ≤ 1.</summary>
    public static void Apply(Span<float> logits, ReadOnlySpan<int> recent, float penalty)
    {
        if (penalty <= 1f) return;
        for (int i = 0; i < recent.Length; i++)
        {
            int id = recent[i];
            if ((uint)id >= (uint)logits.Length) continue;
            float v = logits[id];
            logits[id] = v > 0 ? v / penalty : v * penalty;
        }
    }

    /// <summary>The windowed form: a token's logit is penalized once for every time it is among the last <paramref name="window"/> tokens of <paramref name="history"/>
    /// (<c>penalty^count</c>). Masked (non-finite) logits stay as they are.</summary>
    /// <param name="history">Ids emitted so far, oldest first.</param>
    /// <param name="baseId">The id that <c>scores[0]</c> stands for; ids outside the scores are skipped.</param>
    public static void ApplyWindow(Span<float> scores, ReadOnlySpan<int> history, int window, float penalty, int baseId)
    {
        if (penalty == 1f || history.IsEmpty) return;
        ReadOnlySpan<int> recent = history.Length > window ? history[^window..] : history;

        // Count occurrences, then penalise once per distinct id — penalty^count, not penalty applied count times,
        // which for a non-integer penalty is the same thing but avoids compounding float error.
        Dictionary<int, int> counts = new(recent.Length);
        for (int i = 0; i < recent.Length; i++)
        {
            int id = recent[i] - baseId;
            if ((uint)id >= (uint)scores.Length) continue;
            counts[id] = counts.TryGetValue(id, out int c) ? c + 1 : 1;
        }
        foreach ((int id, int count) in counts)
        {
            float alpha = MathF.Pow(penalty, count);
            float v = scores[id];
            if (!float.IsFinite(v)) continue;
            scores[id] = v < 0 ? v * alpha : v / alpha;
        }
    }
}
