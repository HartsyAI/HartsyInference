// Transcribed and modified from OpenCV 4.10.0 (Apache-2.0 and the Intel licence header); see NOTICE in this folder.
using System.Runtime.CompilerServices;

namespace HartsyInference.Core.Imaging;

/// <summary><c>cv::kmeans</c> with <c>KMEANS_PP_CENTERS</c>, one attempt and an iteration-count criterion, transcribed from
/// <c>core/src/kmeans.cpp</c> @ 4.10.0 with the same float and double steps and the same draws from <see cref="OpenCvRng"/>, so
/// GrabCut's colour-model initialisation matches OpenCV's.</summary>
public static class OpenCvKMeans
{
    private const int PlusPlusTrials = 3;
    private const double FltEpsilon = 1.1920928955078125e-07;

    /// <summary>Clusters <paramref name="data"/> (<c>N x dims</c>, row-major) into <paramref name="k"/> groups. Fills
    /// <paramref name="labels"/> (N) and <paramref name="centers"/> (<c>k x dims</c>); returns the compactness.</summary>
    /// <param name="maxIterations">The criterion's <c>maxCount</c>; clamped to [2, 100] as OpenCV does.</param>
    public static double Cluster(ReadOnlySpan<float> data, int dims, int k, int maxIterations, OpenCvRng rng, Span<int> labels,
        Span<float> centers)
    {
        ArgumentNullException.ThrowIfNull(rng);
        if (dims < 1 || data.Length % dims != 0)
            throw new ArgumentException($"{data.Length} values are not rows of {dims}.", nameof(data));
        int n = data.Length / dims;
        if (k < 1 || n < k)
            throw new ArgumentOutOfRangeException(nameof(k), k, $"kmeans needs 1 <= k <= {n} samples.");
        if (labels.Length != n || centers.Length != k * dims)
            throw new ArgumentException("labels must hold N values and centers k x dims.");
        double epsilon = FltEpsilon * FltEpsilon;
        int maxCount = k == 1 ? 2 : Math.Min(Math.Max(maxIterations, 2), 100);
        float[] current = new float[k * dims], old = new float[k * dims];
        int[] counters = new int[k];
        double compactness;
        for (int iter = 0; ;)
        {
            double maxShift = iter == 0 ? double.MaxValue : 0.0;
            (current, old) = (old, current);
            if (iter == 0)
            {
                PlusPlusCenters(data, dims, n, k, rng, current);
            }
            else
            {
                Array.Clear(current);
                Array.Clear(counters);
                for (int i = 0; i < n; i++)
                {
                    int c = labels[i];
                    for (int j = 0; j < dims; j++)
                        current[c * dims + j] += data[i * dims + j];
                    counters[c]++;
                }
                for (int c = 0; c < k; c++)
                {
                    if (counters[c] == 0)
                        RefillEmpty(data, dims, n, k, c, current, counters, labels);
                }
                for (int c = 0; c < k; c++)
                {
                    float scale = 1f / counters[c];
                    for (int j = 0; j < dims; j++)
                        current[c * dims + j] *= scale;
                    if (iter > 0)
                    {
                        double dist = 0;
                        for (int j = 0; j < dims; j++)
                        {
                            double t = current[c * dims + j] - old[c * dims + j];
                            dist += t * t;
                        }
                        maxShift = Math.Max(maxShift, dist);
                    }
                }
            }
            if (++iter == maxCount || maxShift <= epsilon)
            {
                // Like OpenCV, the last pass only measures: re-assigning could empty a cluster.
                compactness = 0;
                for (int i = 0; i < n; i++)
                    compactness += NormL2Sqr(data.Slice(i * dims, dims), current.AsSpan(labels[i] * dims, dims));
                break;
            }
            if (dims == 3)
            {
                AssignRgb(data, n, k, current, labels);
                continue;
            }
            for (int i = 0; i < n; i++)
            {
                ReadOnlySpan<float> sample = data.Slice(i * dims, dims);
                int best = 0;
                double minDist = double.MaxValue;
                for (int c = 0; c < k; c++)
                {
                    double dist = NormL2Sqr(sample, current.AsSpan(c * dims, dims));
                    if (minDist > dist)
                    {
                        minDist = dist;
                        best = c;
                    }
                }
                labels[i] = best;
            }
        }
        current.CopyTo(centers);
        return compactness;
    }

    /// <summary><c>hal::normL2Sqr_</c> for short rows: a float sum of squared float differences, in order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float NormL2Sqr(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float d = 0f;
        for (int j = 0; j < a.Length; j++)
        {
            float t = a[j] - b[j];
            d += t * t;
        }
        return d;
    }

    /// <summary>The label pass for 3-channel samples: the same float sums as <see cref="NormL2Sqr"/> (0 + t0² is t0² exactly).</summary>
    private static void AssignRgb(ReadOnlySpan<float> data, int n, int k, float[] centers, Span<int> labels)
    {
        for (int i = 0, at = 0; i < n; i++, at += 3)
        {
            float s0 = data[at], s1 = data[at + 1], s2 = data[at + 2];
            int best = 0;
            double minDist = double.MaxValue;
            for (int c = 0, ct = 0; c < k; c++, ct += 3)
            {
                float t0 = s0 - centers[ct], t1 = s1 - centers[ct + 1], t2 = s2 - centers[ct + 2];
                float d = t0 * t0;
                d += t1 * t1;
                d += t2 * t2;
                if (minDist > d)
                {
                    minDist = d;
                    best = c;
                }
            }
            labels[i] = best;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Rgb(ReadOnlySpan<float> data, int i, int j)
    {
        float t0 = data[i] - data[j], t1 = data[i + 1] - data[j + 1], t2 = data[i + 2] - data[j + 2];
        float d = t0 * t0;
        d += t1 * t1;
        return d + t2 * t2;
    }

    private static void PlusPlusCenters(ReadOnlySpan<float> data, int dims, int n, int k, OpenCvRng rng, float[] centers)
    {
        int[] chosen = new int[k];
        float[] dist = new float[n], tdist = new float[n], tdist2 = new float[n];
        double sum0 = 0;
        chosen[0] = (int)(rng.Next() % (uint)n);
        ReadOnlySpan<float> first = data.Slice(chosen[0] * dims, dims);
        for (int i = 0; i < n; i++)
        {
            dist[i] = NormL2Sqr(data.Slice(i * dims, dims), first);
            sum0 += dist[i];
        }
        for (int c = 1; c < k; c++)
        {
            double bestSum = double.MaxValue;
            int bestCenter = -1;
            for (int trial = 0; trial < PlusPlusTrials; trial++)
            {
                double p = rng.NextDouble() * sum0;
                int ci = 0;
                for (; ci < n - 1; ci++)
                {
                    p -= dist[ci];
                    if (p <= 0)
                        break;
                }
                if (dims == 3)
                {
                    for (int i = 0; i < n; i++)
                        tdist2[i] = Math.Min(Rgb(data, i * 3, ci * 3), dist[i]);
                }
                else
                {
                    ReadOnlySpan<float> candidate = data.Slice(ci * dims, dims);
                    for (int i = 0; i < n; i++)
                        tdist2[i] = Math.Min(NormL2Sqr(data.Slice(i * dims, dims), candidate), dist[i]);
                }
                double s = 0;
                for (int i = 0; i < n; i++)
                    s += tdist2[i];
                if (s < bestSum)
                {
                    bestSum = s;
                    bestCenter = ci;
                    (tdist, tdist2) = (tdist2, tdist);
                }
            }
            if (bestCenter < 0)
                throw new InvalidOperationException("kmeans: can't update cluster center (check input for huge or NaN values).");
            chosen[c] = bestCenter;
            sum0 = bestSum;
            (dist, tdist) = (tdist, dist);
        }
        for (int c = 0; c < k; c++)
            data.Slice(chosen[c] * dims, dims).CopyTo(centers.AsSpan(c * dims, dims));
    }

    /// <summary>OpenCV's empty-cluster rule: move the point farthest from the biggest cluster's mean into the empty one.</summary>
    private static void RefillEmpty(ReadOnlySpan<float> data, int dims, int n, int k, int empty, float[] centers, int[] counters,
        Span<int> labels)
    {
        int biggest = 0;
        for (int c = 1; c < k; c++)
        {
            if (counters[biggest] < counters[c])
                biggest = c;
        }
        float[] normalized = new float[dims];
        float scale = 1f / counters[biggest];
        for (int j = 0; j < dims; j++)
            normalized[j] = centers[biggest * dims + j] * scale;
        double maxDist = 0;
        int farthest = -1;
        for (int i = 0; i < n; i++)
        {
            if (labels[i] != biggest)
                continue;
            double dist = NormL2Sqr(data.Slice(i * dims, dims), normalized);
            if (maxDist <= dist)
            {
                maxDist = dist;
                farthest = i;
            }
        }
        counters[biggest]--;
        counters[empty]++;
        labels[farthest] = empty;
        for (int j = 0; j < dims; j++)
        {
            centers[biggest * dims + j] -= data[farthest * dims + j];
            centers[empty * dims + j] += data[farthest * dims + j];
        }
    }
}
