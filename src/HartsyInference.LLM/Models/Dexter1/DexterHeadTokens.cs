namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Where the learned head tokens sit at the end of the prefix: the status tokens first, then the tokens the pointer head
/// and the step expert read (shared, or one each).</summary>
/// <param name="Total">Head tokens in the prefix.</param>
/// <param name="StatusCount">Rows the status head reads.</param>
/// <param name="StatusFromEnd">Distance of the first status row from the end of the prefix.</param>
/// <param name="ActionCount">Rows each of the pointer head and the step expert reads.</param>
/// <param name="PointerFromEnd">Distance of the first pointer row from the end of the prefix.</param>
/// <param name="IntentFromEnd">Distance of the first step-expert row from the end of the prefix.</param>
public readonly record struct DexterHeadTokens(int Total, int StatusCount, int StatusFromEnd, int ActionCount, int PointerFromEnd, int IntentFromEnd)
{
    /// <summary>The layout for <paramref name="statusCount"/> status tokens and either <paramref name="sharedActionCount"/> shared action
    /// tokens or, when null, one pointer token followed by one intent token.</summary>
    public static DexterHeadTokens Create(int statusCount, int? sharedActionCount)
    {
        if (statusCount < 1 || sharedActionCount is < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(statusCount), "Head token counts must be positive.");
        }
        if (sharedActionCount is int shared)
        {
            int total = statusCount + shared;
            return new DexterHeadTokens(total, statusCount, total, shared, shared, shared);
        }
        int all = statusCount + 2;
        return new DexterHeadTokens(all, statusCount, all, 1, 2, 1);
    }
}
