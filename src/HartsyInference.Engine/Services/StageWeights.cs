namespace HartsyInference.Engine.Services;

/// <summary>The arithmetic of a staged run: a table of stages with relative weights turns a position inside one stage into a <see cref="StepPreview"/> whose overall fraction does not reset between stages.</summary>
internal static class StageWeights
{
    /// <summary>Fills the stage, its position and the overall fraction of <paramref name="fallback"/>. A stage that is not in the table leaves <paramref name="fallback"/> unchanged. A <paramref name="stageSteps"/> of 0 counts the stage as done.</summary>
    public static StepPreview Weighted(IReadOnlyList<(string Name, double Weight)> stages, string? stage, int stageStep, int stageSteps, StepPreview fallback)
    {
        int index = -1;
        double total = 0;
        double before = 0;
        for (int i = 0; i < stages.Count; i++)
        {
            if (index < 0 && stages[i].Name == stage)
            {
                index = i;
                before = total;
            }
            total += stages[i].Weight;
        }
        if (index < 0)
            return fallback;
        double within = stageSteps > 0 ? Math.Clamp((double)stageStep / stageSteps, 0, 1) : 1;
        return fallback with
        {
            StageIndex = index + 1,
            StageCount = stages.Count,
            OverallFraction = (float)Math.Clamp((before + stages[index].Weight * within) / total, 0, 1),
        };
    }
}
