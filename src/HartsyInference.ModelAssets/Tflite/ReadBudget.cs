namespace HartsyInference.ModelAssets.Tflite;

/// <summary>The bytes a <see cref="FlatBufferView"/> may still materialize while the file is parsed. Once sealed,
/// reads are free: after parsing, each accessor call reads one bounded field, so only the parse can be inflated.
/// </summary>
internal sealed class ReadBudget(long limit)
{
    private long _used;
    private int _sealed;

    public long Limit { get; } = limit;

    public bool TryTake(long bytes)
    {
        if (Volatile.Read(ref _sealed) != 0)
        {
            return true;
        }
        long used = Interlocked.Add(ref _used, bytes);
        return used <= Limit;
    }

    /// <summary>Ends the parse; later reads are not charged.</summary>
    public void Seal() => Volatile.Write(ref _sealed, 1);
}
