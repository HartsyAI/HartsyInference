using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Placement;

/// <summary>The generic text pipeline allocates one fixed KV cache on the stages that already own its layers.</summary>
internal readonly record struct TransformerContext(long Limit, int Layers, int PlannedRows, long KvPerRow,
    long PrefillPerToken, long PlannedPrefill)
{
    /// <summary>Recalculate the upload window for each new prompt on a warm offloaded model.</summary>
    internal RoutedExpertWindow ExpertWindow { get; init; }

    /// <summary>Full-model shrink copy cost used to reconstruct the original cold stage totals.</summary>
    internal long PlannedRetentionCopyBytes { get; init; }

    /// <summary>Matches TextGenerationPipeline.Generate and AcquireCache, including the final row and a fresh prefix allocation.</summary>
    internal static int Capacity(TextRequest request, int prompt, long limit, int configured)
    {
        long tokens = (long)prompt + (request.ForcedTokenIds?.Count ?? request.MaxTokens);
        int hint = request.PrefixCacheCapacityHint ?? 0;
        long ceiling = configured > 0 ? Math.Min(limit, configured) : limit;
        if (tokens > ceiling)
            throw new ArgumentException($"The prompt and reply need {tokens:N0} context tokens. Limit is {ceiling:N0}.");
        if (configured > 0 && hint > configured)
            throw new ArgumentException($"The prefix cache requests {hint:N0} rows. The configured context is {configured:N0} tokens.");
        if (tokens >= int.MaxValue) throw new ArgumentException("The requested sequence cannot fit the fixed cache row count.");
        return Math.Max((int)tokens + 1, hint);
    }

    /// <summary>Extra bytes beyond a fresh cache while TextGenerationPipeline.Retain copies a shorter
    /// prefix. A stop or cancellation can commit any length from the end of prefill through the final
    /// token. Retain discards an over-budget target before copying, and never copies into an equal size.</summary>
    internal long RetentionCopyBytes(TextRequest? request, int rows, int prompt, int headroom, long maxBytes, long retained = 0)
    {
        if (request?.PrefixCacheKey is not { Length: > 0 } || KvPerRow <= 0 || maxBytes < KvPerRow) return 0;
        long minimum = (long)prompt + Math.Max(0, headroom);
        long maximum = Math.Min(maxBytes / KvPerRow, minimum + (request.ForcedTokenIds?.Count ?? request.MaxTokens));
        long CopyRows(long capacity)
        {
            long target = Math.Min(capacity - 1, maximum);
            return target >= minimum ? target : 0;
        }

        // A cache already large enough can be reused in place instead. Its bytes are resident and
        // it needs only the copy, so charge just the excess over the fresh allocation budget.
        long extra = Math.Max(CopyRows(rows), CopyRows(retained / KvPerRow) - rows);
        return checked(extra * KvPerRow);
    }

    /// <summary>KV follows the actual cuts; prefill workspace is used independently on each stage.</summary>
    internal long StageBytes(TextPlacement plan, int index, int rows, long prefill, long retentionCopyBytes = 0)
    {
        checked
        {
            long kv = rows * KvPerRow;
            if (plan.Stages is { } stages)
            {
                int count = stages[index].EndLayer - stages[index].StartLayer;
                kv = (kv + Layers - 1) / Layers * count;
                return kv + prefill + StageRetention.For(retentionCopyBytes, prefill, Layers).Extra(count);
            }
            return kv + Math.Max(prefill, retentionCopyBytes);
        }
    }
}
