using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;

namespace HartsyInference.LLM.Sampling;

/// <summary>Nucleus filter: keeps the smallest set of highest-probability tokens whose cumulative softmax mass reaches p, masking the rest to negative infinity. Values of <paramref name="p"/> at or above 1.0 disable the filter at apply time.</summary>
/// <remarks>One instance lives for exactly one generation (see <see cref="SamplerChain.FromOptions"/>), so its scratch buffers are sized once and reused every token.
///
/// <para>The kept set is read off a descending walk of the probabilities, summed left to right in float. Only a prefix of that order is ever needed, so
/// <see cref="Apply"/> sorts just the tokens above a probability floor, trying a high floor first (a trained model's nucleus is a few hundred tokens) and a lower one each
/// time the walk over the sorted block ends below <c>p</c>. Every token above a floor ranks ahead of every token at or below it, so a block's walk is the same
/// prefix, with the same sums, as the walk over a full sort. When even the lowest floor cannot reach <c>p</c> (a flat tail), the whole vocabulary is sorted, by radix
/// on the float bits.</para></remarks>
public sealed class TopPStep(float p) : ISamplerStep
{
    // Descending probability floors; the last is the original candidate floor.
    private static readonly float[] Floors = [1e-3f, 1e-4f, 1e-5f, 1e-6f];

    // The floor's candidate mass is summed in vector order, which can differ from the walk's order in the last bits; an attempt is worth making above this fraction of p.
    private const float AttemptFraction = 0.9999f;

    private readonly float _p = p;
    private float[]? _probs;
    private int[]? _order;
    private float[]? _candidateProbs;
    private int[]? _candidateIndices;

    /// <inheritdoc/>
    public void Apply(Span<float> logits, IReadOnlyList<int> history)
    {
        if (_p >= 1.0f)
        {
            return;
        }
        // The radix sort orders tied probabilities by index; when a tie straddles the cut the kept set depends on that order, so the comparison sort decides it.
        if (!Select(logits, allowRadix: true))
        {
            Select(logits, allowRadix: false);
        }
    }

    /// <summary>Masks <paramref name="logits"/> to the nucleus; false (nothing masked) when a radix sort left a tied probability on both sides of the cut.</summary>
    private bool Select(Span<float> logits, bool allowRadix)
    {
        int count = logits.Length;
        if (_probs is null || _probs.Length != count)
        {
            _probs = new float[count];
            _order = new int[count];
            _candidateProbs = new float[count];
            _candidateIndices = new int[count];
        }
        float[] probs = _probs;
        SamplerMath.Softmax(logits, probs);

        foreach (float floor in Floors)
        {
            if (SamplerMath.SumAbove(probs, floor) < _p * AttemptFraction)
            {
                continue;
            }
            KeepResult result = TryKeepAbove(logits, probs, floor, allowRadix);
            if (result != KeepResult.Missed)
            {
                return result == KeepResult.Kept;
            }
        }

        // Fallback: even the lowest floor's candidates cannot reach p, so the nucleus is most of the vocabulary and the whole of it is sorted.
        int[] order = _order!;
        for (int i = 0; i < count; i++)
        {
            order[i] = i;
        }
        SamplerMath.SortDescendingByValue(probs, order, count, allowRadix);
        float fullCumulative = 0.0f;
        int fullKeep = 0;
        for (int rank = 0; rank < count; rank++)
        {
            fullCumulative += probs[rank];
            fullKeep = rank + 1;
            if (fullCumulative >= _p)
            {
                break;
            }
        }
        if (allowRadix && fullKeep < count && probs[fullKeep] == probs[fullKeep - 1])
        {
            return false;
        }
        for (int rank = fullKeep; rank < count; rank++)
        {
            logits[order[rank]] = float.NegativeInfinity;
        }
        return true;
    }

    /// <summary>Sorts the tokens whose probability is above <paramref name="floor"/> and, when their descending walk reaches p, masks everything else; false leaves <paramref name="logits"/> untouched.</summary>
    private KeepResult TryKeepAbove(Span<float> logits, float[] probs, float floor, bool allowRadix)
    {
        float[] candidateProbs = _candidateProbs!;
        int[] candidateIndices = _candidateIndices!;
        int candidateCount = Collect(probs, floor, candidateProbs, candidateIndices);
        if (candidateCount == 0)
        {
            return KeepResult.Missed;
        }
        SamplerMath.SortDescendingByValue(candidateProbs, candidateIndices, candidateCount, allowRadix);
        float cumulative = 0.0f;
        int keep = 0;
        bool reachedP = false;
        for (int rank = 0; rank < candidateCount; rank++)
        {
            cumulative += candidateProbs[rank];
            keep = rank + 1;
            if (cumulative >= _p)
            {
                reachedP = true;
                break;
            }
        }
        if (!reachedP)
        {
            return KeepResult.Missed;
        }
        if (allowRadix && keep < candidateCount && candidateProbs[keep] == candidateProbs[keep - 1])
        {
            return KeepResult.TiedAtCut;
        }
        // A NaN probability is left unmasked, as it always was: NaN logits mean sampling is already broken upstream.
        SamplerMath.MaskAtOrBelow(logits, probs, floor);
        for (int rank = keep; rank < candidateCount; rank++)
        {
            logits[candidateIndices[rank]] = float.NegativeInfinity;
        }
        return KeepResult.Kept;
    }

    private enum KeepResult { Missed, Kept, TiedAtCut }

    /// <summary>Copies every probability above <paramref name="floor"/> and its index, in index order, skipping vectors with none.</summary>
    private static int Collect(float[] probs, float floor, float[] candidateProbs, int[] candidateIndices)
    {
        int width = Vector<float>.Count;
        int found = 0;
        Vector<float> limit = new(floor);
        ReadOnlySpan<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(probs);
        for (int v = 0; v < vectors.Length; v++)
        {
            if (!Vector.GreaterThanAny(vectors[v], limit))
            {
                continue;
            }
            int start = v * width;
            for (int lane = 0; lane < width; lane++)
            {
                float pr = probs[start + lane];
                if (pr > floor)
                {
                    candidateProbs[found] = pr;
                    candidateIndices[found] = start + lane;
                    found++;
                }
            }
        }
        for (int i = vectors.Length * width; i < probs.Length; i++)
        {
            if (probs[i] > floor)
            {
                candidateProbs[found] = probs[i];
                candidateIndices[found] = i;
                found++;
            }
        }
        return found;
    }
}
