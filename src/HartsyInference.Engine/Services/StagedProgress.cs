namespace HartsyInference.Engine.Services;

/// <summary>A run's progress reporter: ticks named by stage become <see cref="StepPreview"/>s over a fixed stage table. The fraction never moves backwards, so a stage that stops before its budget (an autoregressive pass ending early) is followed by a jump forward, and <see cref="Complete"/> ends the run at 1.0. A tick allocates nothing beyond the struct and touches no device.</summary>
internal sealed class StagedProgress
{
    private const int UnknownTotalHalfLife = 256;

    private readonly IReadOnlyList<(string Name, double Weight)> _stages;
    private readonly IProgress<StepPreview>? _sink;
    private float _last;

    /// <summary>Creates a reporter over <paramref name="stages"/>; ticks go to <paramref name="sink"/>, or nowhere when it is null.</summary>
    public StagedProgress(IReadOnlyList<(string Name, double Weight)> stages, IProgress<StepPreview>? sink)
    {
        ArgumentNullException.ThrowIfNull(stages);
        _stages = stages;
        _sink = sink;
    }

    /// <summary>The stages this run reports, in order.</summary>
    public IReadOnlyList<(string Name, double Weight)> Stages => _stages;

    /// <summary>Reports step <paramref name="done"/> of <paramref name="total"/> inside <paramref name="stage"/>.</summary>
    public void Report(string stage, int done, int total)
    {
        if (_sink is null)
            return;
        StepPreview plain = new() { Step = done, TotalSteps = total, Stage = stage };
        // An unknown total (0) counts up toward the end of the stage and never reaches it until the next stage or Complete.
        int span = total > 0 ? total : done + UnknownTotalHalfLife;
        Emit(StageWeights.Weighted(_stages, stage, done, span, plain));
    }

    /// <summary>Ends the run: a final tick at 1.0 on the last stage.</summary>
    public void Complete()
    {
        if (_sink is null || _stages.Count == 0)
            return;
        StepPreview last = new()
        {
            Step = 1,
            TotalSteps = 1,
            Stage = _stages[^1].Name,
            StageIndex = _stages.Count,
            StageCount = _stages.Count,
            OverallFraction = 1f,
        };
        _last = 1f;
        _sink.Report(last);
    }

    private void Emit(StepPreview tick)
    {
        if (tick.OverallFraction is float fraction)
        {
            _last = Math.Max(_last, fraction);
            tick = tick with { OverallFraction = _last };
        }
        _sink!.Report(tick);
    }
}
