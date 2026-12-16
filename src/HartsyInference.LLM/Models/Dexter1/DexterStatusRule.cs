namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Turns the status probabilities into a verdict once one of them crosses its threshold.</summary>
public static class DexterStatusRule
{
    /// <summary>The status that crossed, the larger of the two when both did, or null while neither did.</summary>
    public static DexterTaskStatus? Crossed(ReadOnlySpan<float> probabilities, float completeThreshold, float impossibleThreshold)
    {
        if (probabilities.Length != 3)
        {
            throw new ArgumentException("Status probabilities are [in progress, complete, impossible].", nameof(probabilities));
        }
        float complete = probabilities[(int)DexterTaskStatus.Complete], impossible = probabilities[(int)DexterTaskStatus.Impossible];
        bool crossesComplete = complete >= completeThreshold, crossesImpossible = impossible >= impossibleThreshold;
        if (crossesComplete && (!crossesImpossible || complete >= impossible))
        {
            return DexterTaskStatus.Complete;
        }
        return crossesImpossible ? DexterTaskStatus.Impossible : null;
    }
}
