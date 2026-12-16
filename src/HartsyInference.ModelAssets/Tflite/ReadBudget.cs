namespace HartsyInference.ModelAssets.Tflite;

/// <summary>The bytes a <see cref="FlatBufferView"/> may still materialize.</summary>
internal sealed class ReadBudget(long limit)
{
    private long _used;

    public long Limit { get; } = limit;

    public bool TryTake(long bytes)
    {
        long used = Interlocked.Add(ref _used, bytes);
        return used <= Limit;
    }
}
