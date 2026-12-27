using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Placement;

/// <summary>The generic text pipeline allocates one fixed KV cache on the stages that already own its layers.</summary>
internal readonly record struct TransformerContext(long Limit, int Layers, int PlannedRows, long KvPerRow,
    long PrefillPerToken, long PlannedPrefill)
{
    /// <summary>Recalculate the upload window for each new prompt on a warm offloaded model.</summary>
    internal RoutedExpertWindow ExpertWindow { get; init; }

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

    /// <summary>KV follows the actual cuts; prefill workspace is used independently on each stage.</summary>
    internal long StageBytes(TextPlacement plan, int index, int rows, long prefill)
    {
        checked
        {
            long kv = rows * KvPerRow;
            if (plan.Stages is { } stages)
            {
                int count = stages[index].EndLayer - stages[index].StartLayer;
                kv = (kv + Layers - 1) / Layers * count;
            }
            return kv + prefill;
        }
    }
}
