namespace HartsyInference.Engine.Placement;

/// <summary>A layer split keeps the full prefill workspace on every device but copies only its own KV
/// layers when shrinking a prefix. Prefill and retention are disjoint. The stage reserve already includes
/// prefill, so just the excess belongs to the variable cost of each candidate layer interval.</summary>
internal readonly record struct StageRetention(long CopyPerLayer, long Prefill)
{
    internal static StageRetention For(long copyBytes, long prefill, int layers) =>
        copyBytes <= prefill ? default : new(checked(copyBytes + layers - 1) / layers, prefill);

    internal long Extra(int count) => Math.Max(0, checked(count * CopyPerLayer - Prefill));

    /// <summary>The device limits use separate maxima. A host commit limit applies to simultaneous
    /// allocations across all devices, so remove the excess from summing different phase maxima.</summary>
    internal static long DisjointBytes(TextPlacement plan, int layers, long prefill, long copy)
    {
        if (copy <= prefill || plan.Stages is not { Count: > 1 } stages) return 0;
        StageRetention retention = For(copy, prefill, layers);
        checked
        {
            long sum = 0;
            foreach (LlmStagePlan stage in stages)
                sum += retention.Extra(stage.EndLayer - stage.StartLayer);
            return sum - Math.Max(0, retention.CopyPerLayer * layers - prefill * stages.Count);
        }
    }

    internal long Interval(long[] prefix, int start, int end) => checked(prefix[end] - prefix[start] + Extra(end - start));
}
