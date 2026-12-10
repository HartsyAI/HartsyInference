namespace HartsyInference.Core.Numerics;

/// <summary>Fixed-bucket latency histogram, recorded without allocation.</summary>
/// <remarks>The default buckets, for the lateness of a periodic thread, are bounded above (in microseconds) at 50, 100, 200, 500, 1000, 2000,
/// 5000, 10000, 20000 and 50000, with an eleventh bucket for everything later; a caller timing slower stages gives its own bounds.
/// <see cref="Record"/> is written for exactly one thread and touches nothing but its own counters; a percentile read from another thread while
/// it is recording is a diagnostic snapshot, not a transaction. Percentiles are reported as the upper bound of the bucket that reaches them, so
/// "p99 = 2000" means the 99th percentile was at most two milliseconds; when the percentile lands in the open-ended bucket the maximum observed
/// value is reported instead.</remarks>
public sealed class LatencyHistogram
{
    /// <summary>Number of buckets with the default bounds, including the open-ended last one.</summary>
    public const int BucketCount = 11;

    private const long NsPerMicrosecond = 1_000L;

    private static readonly long[] _defaultUpperBoundsUs = [50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000];

    private readonly long[] _upperBoundsUs;
    private readonly long[] _counts;
    private long _count;
    private long _sumNs;
    private long _maxNs;

    /// <summary>A histogram with the default lateness bounds (50 µs to 50 ms).</summary>
    public LatencyHistogram()
        : this(_defaultUpperBoundsUs)
    {
    }

    /// <summary>A histogram whose buckets end at <paramref name="upperBoundsUs"/> (microseconds, strictly increasing), plus an open-ended
    /// last bucket.</summary>
    public LatencyHistogram(IReadOnlyList<long> upperBoundsUs)
    {
        ArgumentNullException.ThrowIfNull(upperBoundsUs);
        if (upperBoundsUs.Count == 0)
        {
            throw new ArgumentException("A histogram needs at least one bucket bound.", nameof(upperBoundsUs));
        }
        for (int i = 0; i < upperBoundsUs.Count; i++)
        {
            if (upperBoundsUs[i] <= 0 || (i > 0 && upperBoundsUs[i] <= upperBoundsUs[i - 1]))
            {
                throw new ArgumentException("Bucket bounds are positive and strictly increasing.", nameof(upperBoundsUs));
            }
        }
        _upperBoundsUs = [.. upperBoundsUs];
        _counts = new long[_upperBoundsUs.Length + 1];
    }

    /// <summary>Samples recorded since construction or the last <see cref="Reset"/>.</summary>
    public long Count => Volatile.Read(ref _count);

    /// <summary>Largest value recorded, in nanoseconds.</summary>
    public long MaxNs => Volatile.Read(ref _maxNs);

    /// <summary>Records one value; negative values count as zero.</summary>
    public void Record(long valueNs)
    {
        if (valueNs < 0)
        {
            valueNs = 0;
        }
        int bucket = 0;
        while (bucket < _upperBoundsUs.Length && valueNs > _upperBoundsUs[bucket] * NsPerMicrosecond)
        {
            bucket++;
        }
        _counts[bucket]++;
        _sumNs += valueNs;
        if (valueNs > _maxNs)
        {
            _maxNs = valueNs;
        }
        Volatile.Write(ref _count, _count + 1);
    }

    /// <summary>Upper bound in microseconds of the bucket that reaches <paramref name="fraction"/> (0..1] of the samples; the maximum for the open-ended bucket, zero when empty.</summary>
    public long PercentileUs(double fraction)
    {
        if (fraction <= 0 || fraction > 1 || double.IsNaN(fraction))
        {
            throw new ArgumentOutOfRangeException(nameof(fraction), fraction, "fraction must be in (0, 1]");
        }
        long total = Volatile.Read(ref _count);
        if (total == 0)
        {
            return 0;
        }
        long rank = (long)Math.Ceiling(fraction * total);
        long cumulative = 0;
        for (int bucket = 0; bucket < _upperBoundsUs.Length; bucket++)
        {
            cumulative += _counts[bucket];
            if (cumulative >= rank)
            {
                return _upperBoundsUs[bucket];
            }
        }
        return _maxNs / NsPerMicrosecond;
    }

    /// <summary>Each bucket's upper bound in microseconds (null for the open-ended last one) and its count at this moment.</summary>
    public IReadOnlyList<(long? UpperBoundUs, long Count)> Buckets()
    {
        (long?, long)[] buckets = new (long?, long)[_counts.Length];
        for (int bucket = 0; bucket < _counts.Length; bucket++)
        {
            buckets[bucket] = (bucket < _upperBoundsUs.Length ? _upperBoundsUs[bucket] : null, Volatile.Read(ref _counts[bucket]));
        }
        return buckets;
    }

    /// <summary>Count, mean, p50, p99 and max at this moment.</summary>
    public Summary Snapshot()
    {
        long total = Volatile.Read(ref _count);
        long meanUs = total == 0 ? 0 : _sumNs / total / NsPerMicrosecond;
        return new Summary(total, meanUs, PercentileUs(0.50), PercentileUs(0.99), _maxNs / NsPerMicrosecond);
    }

    /// <summary>Clears every counter. Call it from the recording thread, or while that thread is stopped; it is not
    /// safe against a concurrent <see cref="Record"/>.</summary>
    public void Reset()
    {
        Array.Clear(_counts);
        _sumNs = 0;
        _maxNs = 0;
        Volatile.Write(ref _count, 0);
    }

    /// <summary>One reading of the histogram, all times in microseconds.</summary>
    public readonly record struct Summary(long Count, long MeanUs, long P50Us, long P99Us, long MaxUs);
}
