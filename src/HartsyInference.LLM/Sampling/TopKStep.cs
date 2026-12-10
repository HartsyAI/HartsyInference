using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;

namespace HartsyInference.LLM.Sampling;

/// <summary>Keeps the k highest logits and masks the remainder to negative infinity. Values of <paramref name="k"/> at or below 0 disable the filter at apply time.</summary>
/// <remarks>One instance lives for exactly one generation (see <see cref="TopPStep"/>'s remarks), so the scratch buffer is sized once and reused every token.</remarks>
public sealed class TopKStep(int k) : ISamplerStep
{
    private readonly int _k = k;
    private float[]? _top;

    /// <inheritdoc/>
    public void Apply(Span<float> logits, IReadOnlyList<int> history)
    {
        if (_k <= 0 || _k >= logits.Length)
        {
            return;
        }
        // The k-th largest value, found with a bounded descending buffer: one pass, and an insertion only when a value beats the
        // current k-th (a few hundred times over a vocabulary-sized scan). The threshold is the same value a full sort would give.
        float threshold = KthLargest(logits);
        int kept = float.IsNegativeInfinity(threshold) ? int.MaxValue : MaskBelow(logits, threshold);
        if (kept <= _k && kept != int.MaxValue)
        {
            return;
        }
        // Tokens at exactly the threshold can exceed k when there are ties; cap survivors at k, lowest index first.
        kept = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] >= threshold && kept < _k)
            {
                kept++;
            }
            else
            {
                logits[i] = float.NegativeInfinity;
            }
        }
    }

    /// <summary>Masks every logit below <paramref name="threshold"/> (and every NaN) and returns how many remain.</summary>
    private static int MaskBelow(Span<float> logits, float threshold)
    {
        int width = Vector<float>.Count;
        Vector<float> limit = new(threshold);
        Vector<float> ninf = new(float.NegativeInfinity);
        Span<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(logits);
        Vector<int> survivors = Vector<int>.Zero;
        for (int v = 0; v < vectors.Length; v++)
        {
            Vector<int> keep = Vector.GreaterThanOrEqual(vectors[v], limit);
            survivors += keep;
            vectors[v] = Vector.ConditionalSelect(keep, vectors[v], ninf);
        }
        int kept = -Vector.Sum(survivors);
        for (int i = vectors.Length * width; i < logits.Length; i++)
        {
            if (logits[i] >= threshold)
            {
                kept++;
            }
            else
            {
                logits[i] = float.NegativeInfinity;
            }
        }
        return kept;
    }

    /// <summary>The <c>_k</c>-th largest value of <paramref name="logits"/> (NaN counts as the smallest, as <see cref="Array.Sort(Array)"/> orders it).</summary>
    private float KthLargest(ReadOnlySpan<float> logits)
    {
        float[] top = _top ??= new float[_k];
        int filled = 0;
        int i = 0;
        for (; i < logits.Length && filled < _k; i++)
        {
            Insert(top, ref filled, logits[i]);
        }
        int width = Vector<float>.Count;
        if (filled == _k)
        {
            Vector<float> limit = new(top[_k - 1]);
            for (; i + width <= logits.Length; i += width)
            {
                if (!Vector.GreaterThanAny(new Vector<float>(logits.Slice(i, width)), limit))
                {
                    continue;
                }
                for (int lane = 0; lane < width; lane++)
                {
                    Insert(top, ref filled, logits[i + lane]);
                }
                limit = new Vector<float>(top[_k - 1]);
            }
        }
        for (; i < logits.Length; i++)
        {
            Insert(top, ref filled, logits[i]);
        }
        return filled == 0 ? float.NegativeInfinity : top[filled - 1];
    }

    private void Insert(float[] top, ref int filled, float v)
    {
        if (float.IsNaN(v))
        {
            return;
        }
        if (filled == _k)
        {
            if (!(v > top[_k - 1]))
            {
                return;
            }
            filled--;   // the new value displaces the current k-th
        }
        int at = filled++;
        while (at > 0 && top[at - 1] < v)
        {
            top[at] = top[at - 1];
            at--;
        }
        top[at] = v;
    }
}
