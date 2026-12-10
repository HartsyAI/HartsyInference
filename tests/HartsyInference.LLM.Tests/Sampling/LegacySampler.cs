using HartsyInference.LLM.Sampling;

namespace HartsyInference.LLM.Tests.Sampling;

/// <summary>The sampler chain as it was before the vectorized and partial-selection rewrite (scalar loops, comparison sort), kept so a test can check the new chain draws the same tokens.</summary>
internal sealed class LegacySampler(SamplingOptions options)
{
    private const float CandidateEps = 1e-6f;
    private readonly SamplingOptions _options = options;
    private readonly RepetitionPenaltyStep? _repetition = options.RepetitionPenalty != 1.0f ? new RepetitionPenaltyStep(options.RepetitionPenalty) : null;
    private uint _rng = options.Seed == 0 ? 0x9E3779B9u : Seed(options.Seed);

    private static uint Seed(ulong seed)
    {
        uint state = (uint)(seed ^ (seed >> 32));
        return state == 0 ? 0x9E3779B9u : state;
    }

    public int Next(float[] logits, IReadOnlyList<int> history)
    {
        Filter(logits, history);
        if (_options.Greedy) return Argmax(logits);
        return Draw(logits);
    }

    public void Filter(float[] logits, IReadOnlyList<int> history)
    {
        _repetition?.Apply(logits, history);
        if (_options.Temperature != 1.0f && _options.Temperature > 0.0f)
        {
            float inv = 1.0f / _options.Temperature;
            for (int i = 0; i < logits.Length; i++) logits[i] *= inv;
        }
        if (_options.TopK > 0) TopK(logits, _options.TopK);
        if (_options.TopP < 1.0f) TopP(logits, _options.TopP);
        if (_options.MinP > 0.0f) MinP(logits, _options.MinP);
    }

    private int Draw(float[] logits)
    {
        float[] probs = new float[logits.Length];
        Softmax(logits, probs);
        float sum = 0.0f;
        for (int i = 0; i < probs.Length; i++) sum += probs[i];
        if (sum <= 0.0f) return Argmax(logits);
        float r = NextFloat() * sum;
        float acc = 0.0f;
        int last = -1;
        for (int i = 0; i < probs.Length; i++)
        {
            if (probs[i] <= 0.0f) continue;
            last = i;
            acc += probs[i];
            if (r <= acc) return i;
        }
        return last >= 0 ? last : Argmax(logits);
    }

    private float NextFloat()
    {
        uint state = _rng;
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        _rng = state;
        return (state >> 8) * (1.0f / 16777216.0f);
    }

    private static int Argmax(float[] logits)
    {
        int best = 0;
        float bestValue = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bestValue) { bestValue = logits[i]; best = i; }
        }
        return best;
    }

    private static void Softmax(float[] logits, float[] probs)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++) if (logits[i] > max) max = logits[i];
        double sum = 0.0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (float.IsNegativeInfinity(logits[i])) { probs[i] = 0.0f; continue; }
            float e = MathF.Exp(logits[i] - max);
            probs[i] = e;
            sum += e;
        }
        if (sum <= 0.0) return;
        float inv = (float)(1.0 / sum);
        for (int i = 0; i < logits.Length; i++) probs[i] *= inv;
    }

    private static void TopK(float[] logits, int k)
    {
        if (k >= logits.Length) return;
        float[] sorted = (float[])logits.Clone();
        Array.Sort(sorted);
        Array.Reverse(sorted);
        float threshold = sorted[k - 1];
        int kept = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] >= threshold && kept < k) kept++;
            else logits[i] = float.NegativeInfinity;
        }
    }

    private static void TopP(float[] logits, float p)
    {
        int count = logits.Length;
        float[] probs = new float[count];
        Softmax(logits, probs);
        float[] candidateProbs = new float[count];
        int[] candidateIndices = new int[count];
        int candidateCount = 0;
        float candidateSum = 0.0f;
        for (int i = 0; i < count; i++)
        {
            if (probs[i] > CandidateEps)
            {
                candidateProbs[candidateCount] = probs[i];
                candidateIndices[candidateCount] = i;
                candidateCount++;
                candidateSum += probs[i];
            }
        }
        if (candidateCount > 0 && candidateSum >= p)
        {
            SortDescending(candidateProbs, candidateIndices, candidateCount);
            float cumulative = 0.0f;
            int keep = 0;
            bool reached = false;
            for (int rank = 0; rank < candidateCount; rank++)
            {
                cumulative += candidateProbs[rank];
                keep = rank + 1;
                if (cumulative >= p) { reached = true; break; }
            }
            if (reached)
            {
                for (int i = 0; i < count; i++) if (probs[i] <= CandidateEps) logits[i] = float.NegativeInfinity;
                for (int rank = keep; rank < candidateCount; rank++) logits[candidateIndices[rank]] = float.NegativeInfinity;
                return;
            }
        }
        int[] order = new int[count];
        for (int i = 0; i < count; i++) order[i] = i;
        SortDescending(probs, order, count);
        float full = 0.0f;
        int fullKeep = 0;
        for (int rank = 0; rank < count; rank++)
        {
            full += probs[rank];
            fullKeep = rank + 1;
            if (full >= p) break;
        }
        for (int rank = fullKeep; rank < count; rank++) logits[order[rank]] = float.NegativeInfinity;
    }

    private static void SortDescending(float[] values, int[] order, int count)
    {
        for (int i = 0; i < count; i++) values[i] = -values[i];
        Array.Sort(values, order, 0, count);
        for (int i = 0; i < count; i++) values[i] = -values[i];
    }

    private static void MinP(float[] logits, float minP)
    {
        float[] probs = new float[logits.Length];
        Softmax(logits, probs);
        float max = 0.0f;
        for (int i = 0; i < probs.Length; i++) if (probs[i] > max) max = probs[i];
        float threshold = minP * max;
        for (int i = 0; i < probs.Length; i++) if (probs[i] < threshold) logits[i] = float.NegativeInfinity;
    }
}
