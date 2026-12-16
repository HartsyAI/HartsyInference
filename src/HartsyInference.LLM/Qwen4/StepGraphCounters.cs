namespace HartsyInference.LLM.Qwen4;

/// <summary>What a Qwen4 trunk's decode step graphs did since the model was built (<see cref="Qwen4Model.StepGraphStats"/>).</summary>
public sealed class StepGraphCounters
{
    /// <summary>One-token steps whose every segment launched from a graph.</summary>
    public long GraphSteps { get; internal set; }

    /// <summary>One-token steps on the graph path with at least one segment run eagerly (warm-up, not capturable, failed capture).</summary>
    public long PartialSteps { get; internal set; }

    /// <summary>One-token text steps that did not take the graph path at all (knob off, a backend without device positions, an earlier
    /// failed capture, an out-of-memory back-off, a position an image moved off the row index).</summary>
    public long EagerSteps { get; internal set; }

    /// <summary>The <see cref="EagerSteps"/> whose position an earlier image moved off the row index: the graph places its row at the row
    /// index, so these run eagerly with their M-RoPE positions spelled out.</summary>
    public long PositionOffsetSteps { get; internal set; }

    /// <summary>Segment runs that were eager on the graph path.</summary>
    public long EagerSegments { get; internal set; }

    /// <summary>First captures of a segment.</summary>
    public long Captures { get; internal set; }

    /// <summary>Captures that replaced a segment's graph because a buffer it reads moved.</summary>
    public long Recaptures { get; internal set; }

    /// <summary>Captures that ran out of device memory: the graphs were released and the steps ran eagerly for a back-off.</summary>
    public long OutOfMemoryBackoffs { get; internal set; }

    /// <summary>Kernel launches outside the graphs in the last step run wholly from graphs; -1 before one ran or when not counted.</summary>
    public long OutsideLaunchesPerGraphStep { get; internal set; } = -1;

    /// <summary>Host wall time of the steps run wholly from graphs, in <see cref="System.Diagnostics.Stopwatch"/> ticks: the whole step from
    /// its preparation to its returned rows, the preparation (positions, room, selection inputs), the hand-off reads between stages, and
    /// the final read (the output head and its readback).</summary>
    public long StepTicks { get; internal set; }

    /// <inheritdoc cref="StepTicks"/>
    public long PrepareTicks { get; internal set; }

    /// <inheritdoc cref="StepTicks"/>
    public long HandOffTicks { get; internal set; }

    /// <inheritdoc cref="StepTicks"/>
    public long FinalReadTicks { get; internal set; }

    private string PerStep(long ticks) => GraphSteps == 0
        ? "-"
        : (ticks * 1e6 / System.Diagnostics.Stopwatch.Frequency / GraphSteps).ToString("F0", System.Globalization.CultureInfo.InvariantCulture);

    /// <inheritdoc />
    public override string ToString() =>
        $"graph steps {GraphSteps}, partial {PartialSteps}, eager {EagerSteps} ({PositionOffsetSteps} after an image); eager segments {EagerSegments}, captures {Captures}, "
        + $"re-captures {Recaptures}, out-of-memory back-offs {OutOfMemoryBackoffs}; "
        + $"launches outside graphs per graph step {OutsideLaunchesPerGraphStep}; host us per graph step: whole {PerStep(StepTicks)}, "
        + $"prepare {PerStep(PrepareTicks)}, hand-off reads {PerStep(HandOffTicks)}, final read {PerStep(FinalReadTicks)}";
}
