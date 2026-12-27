using System;
using System.Numerics;
using System.Runtime.InteropServices;

namespace HartsyInference.LLM.Sampling;

/// <summary>Shared numeric helpers for sampler steps: a numerically stable softmax that respects masked (negative-infinity) logits, vectorized scans over a vocabulary-sized span, and a descending argsort.</summary>
internal static class SamplerMath
{
    // Below this many entries a comparison sort beats the radix passes' fixed costs.
    internal const int RadixMinimum = 1024;
    private const uint ExponentMask = 0x7F800000u;

    [ThreadStatic] private static uint[]? _keysA;
    [ThreadStatic] private static uint[]? _keysB;
    [ThreadStatic] private static int[]? _orderB;

    /// <summary>The largest non-NaN value, or negative infinity when there is none: the scalar <c>v &gt; max</c> scan, vectorized.</summary>
    public static float Max(ReadOnlySpan<float> values)
    {
        int width = Vector<float>.Count;
        int i = 0;
        float max = float.NegativeInfinity;
        if (values.Length >= width)
        {
            Vector<float> best = new(float.NegativeInfinity);
            ReadOnlySpan<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(values);
            foreach (Vector<float> v in vectors)
            {
                best = Vector.ConditionalSelect(Vector.GreaterThan(v, best), v, best);
            }
            for (int lane = 0; lane < width; lane++)
            {
                if (best[lane] > max) max = best[lane];
            }
            i = vectors.Length * width;
        }
        for (; i < values.Length; i++)
        {
            if (values[i] > max) max = values[i];
        }
        return max;
    }

    /// <summary>Multiplies every element by <paramref name="factor"/> in place (an exact per-element product, so identical to a scalar loop).</summary>
    public static void Scale(Span<float> values, float factor)
    {
        int width = Vector<float>.Count;
        int i = 0;
        if (values.Length >= width)
        {
            Vector<float> f = new(factor);
            Span<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(values);
            for (int v = 0; v < vectors.Length; v++) vectors[v] *= f;
            i = vectors.Length * width;
        }
        for (; i < values.Length; i++) values[i] *= factor;
    }

    /// <summary>Sets every element of <paramref name="target"/> to negative infinity where <paramref name="probe"/> is at or below <paramref name="limit"/>; a NaN probe leaves the element alone.</summary>
    public static void MaskAtOrBelow(Span<float> target, ReadOnlySpan<float> probe, float limit)
    {
        int width = Vector<float>.Count;
        int i = 0;
        if (target.Length >= width)
        {
            Vector<float> lim = new(limit);
            Vector<float> ninf = new(float.NegativeInfinity);
            Span<Vector<float>> t = MemoryMarshal.Cast<float, Vector<float>>(target);
            ReadOnlySpan<Vector<float>> p = MemoryMarshal.Cast<float, Vector<float>>(probe);
            for (int v = 0; v < t.Length; v++)
            {
                t[v] = Vector.ConditionalSelect(Vector.LessThanOrEqual(p[v], lim), ninf, t[v]);
            }
            i = t.Length * width;
        }
        for (; i < target.Length; i++)
        {
            if (probe[i] <= limit) target[i] = float.NegativeInfinity;
        }
    }

    /// <summary>Sum of the elements greater than <paramref name="limit"/>, in no fixed order: for deciding whether a candidate set is worth building, not for a draw.</summary>
    public static float SumAbove(ReadOnlySpan<float> values, float limit)
    {
        int width = Vector<float>.Count;
        int i = 0;
        float sum = 0.0f;
        if (values.Length >= width)
        {
            Vector<float> lim = new(limit);
            Vector<float> acc = Vector<float>.Zero;
            ReadOnlySpan<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(values);
            foreach (Vector<float> v in vectors)
            {
                acc += Vector.ConditionalSelect(Vector.GreaterThan(v, lim), v, Vector<float>.Zero);
            }
            sum = Vector.Sum(acc);
            i = vectors.Length * width;
        }
        for (; i < values.Length; i++)
        {
            if (values[i] > limit) sum += values[i];
        }
        return sum;
    }

    /// <summary>Sequential float sum of <paramref name="values"/>, bit-identical to a scalar left-to-right loop: a block of zeros adds nothing, so it is skipped.</summary>
    public static float SumSequential(ReadOnlySpan<float> values)
    {
        int width = Vector<float>.Count;
        int i = 0;
        float sum = 0.0f;
        ReadOnlySpan<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(values);
        for (int v = 0; v < vectors.Length; v++)
        {
            if (Vector.EqualsAll(vectors[v], Vector<float>.Zero)) continue;
            int start = v * width;
            for (int lane = 0; lane < width; lane++) sum += values[start + lane];
        }
        for (i = vectors.Length * width; i < values.Length; i++) sum += values[i];
        return sum;
    }

    /// <summary>The first index holding the largest value (a NaN never wins; a NaN at index 0 leaves the answer at 0): the scalar strict-greater scan, vectorized.</summary>
    public static int ArgMax(ReadOnlySpan<float> values)
    {
        if (float.IsNaN(values[0])) return 0;
        float max = Max(values);
        int at = values.IndexOf(max);
        return at < 0 ? 0 : at;
    }

    /// <summary>Writes the softmax of <paramref name="logits"/> into <paramref name="probs"/>; entries at negative infinity contribute zero probability.</summary>
    public static void Softmax(ReadOnlySpan<float> logits, Span<float> probs)
    {
        int count = logits.Length;
        float max = Max(logits);
        double sum = 0.0;
        for (int i = 0; i < count; i++)
        {
            float logit = logits[i];
            if (float.IsNegativeInfinity(logit))
            {
                probs[i] = 0.0f;
                continue;
            }
            float e = MathF.Exp(logit - max);
            probs[i] = e;
            sum += e;
        }
        if (sum <= 0.0)
        {
            return;
        }
        Scale(probs[..count], (float)(1.0 / sum));
    }

    /// <summary>Sorts <paramref name="values"/>[0, <paramref name="count"/>) into descending order in place and permutes
    /// <paramref name="order"/>[0, <paramref name="count"/>) with it: afterwards <c>order[rank]</c> is the identity that was at the position of the rank-th largest value.</summary>
    /// <remarks>Both buffers are caller-owned and at least <paramref name="count"/> long; <paramref name="order"/> is not initialized here, so a caller sorting a
    /// compacted subset passes each element's original index in place. Ties land in either order. A large run of non-negative values (a probability vector)
    /// takes a three-pass radix sort over the float bits (ties in input order, so a caller whose result depends on the order of tied values asks for <paramref name="allowRadix"/> false); anything else sorts by comparison on the negated keys.</remarks>
    public static void SortDescendingByValue(float[] values, int[] order, int count, bool allowRadix = true)
    {
        if (allowRadix && count >= RadixMinimum && TryRadixSortDescending(values, order, count))
        {
            return;
        }
        for (int i = 0; i < count; i++)
        {
            values[i] = -values[i];
        }
        Array.Sort(values, order, 0, count);
        for (int i = 0; i < count; i++)
        {
            values[i] = -values[i];
        }
    }

    private static bool TryRadixSortDescending(float[] values, int[] order, int count)
    {
        uint[] keysA = _keysA is { } a && a.Length >= count ? a : (_keysA = new uint[count]);
        uint[] keysB = _keysB is { } b && b.Length >= count ? b : (_keysB = new uint[count]);
        int[] orderB = _orderB is { } o && o.Length >= count ? o : (_orderB = new int[count]);
        // Ascending order on the complemented bits is descending order on the value, for non-negative floats.
        for (int i = 0; i < count; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(values[i]);
            if ((bits & 0x80000000u) != 0 || (bits & ExponentMask) == ExponentMask && (bits & 0x007FFFFFu) != 0)
            {
                return false;
            }
            keysA[i] = ~bits;
        }
        Span<int> histogram = stackalloc int[2048];
        uint[] keysFrom = keysA, keysTo = keysB;
        int[] orderFrom = order, orderTo = orderB;
        for (int pass = 0; pass < 3; pass++)
        {
            int shift = pass * 11;
            histogram.Clear();
            for (int i = 0; i < count; i++) histogram[(int)((keysFrom[i] >> shift) & 0x7FF)]++;
            int running = 0;
            for (int d = 0; d < 2048; d++)
            {
                int c = histogram[d];
                histogram[d] = running;
                running += c;
            }
            for (int i = 0; i < count; i++)
            {
                uint key = keysFrom[i];
                int at = histogram[(int)((key >> shift) & 0x7FF)]++;
                keysTo[at] = key;
                orderTo[at] = orderFrom[i];
            }
            (keysFrom, keysTo) = (keysTo, keysFrom);
            (orderFrom, orderTo) = (orderTo, orderFrom);
        }
        // Three passes end in the scratch arrays; the caller's buffers get the result.
        for (int i = 0; i < count; i++)
        {
            values[i] = BitConverter.UInt32BitsToSingle(~keysFrom[i]);
        }
        if (!ReferenceEquals(orderFrom, order)) Array.Copy(orderFrom, order, count);
        return true;
    }
}
