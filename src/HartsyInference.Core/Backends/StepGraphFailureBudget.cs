namespace HartsyInference.Core.Backends;

/// <summary>Counts one step-graph owner's failed captures, so a failure disables capture only once it repeats; and, for an owner that runs
/// eagerly when a capture runs out of device memory, the steps it waits before capturing again.</summary>
/// <remarks>A capture can fail for a reason outside its owner: on a blocking compute stream, any use of the legacy stream
/// in the same context, such as another engine's synchronous copy on the same GPU, invalidates it. That failure is
/// transient; a capture-illegal op in the owner's own step fails every time and still ends in eager for good. Running out of
/// device memory is not counted: memory held elsewhere for a while (an image tower, another request) says nothing about the step.</remarks>
public sealed class StepGraphFailureBudget
{
    /// <summary>Failed captures after which the owner stops capturing.</summary>
    public const int MaxFailures = 3;

    /// <summary>Steps the first back-off after an out-of-memory capture lasts; each further one in a row doubles, up to
    /// <see cref="MaxBackoffSteps"/>.</summary>
    public const int InitialBackoffSteps = 16;

    /// <summary>The longest back-off, in steps.</summary>
    public const int MaxBackoffSteps = 1024;

    private int _failures;
    private int _backoffLeft;
    private int _nextBackoff = InitialBackoffSteps;

    /// <summary>True once the owner has stopped capturing for good; it runs eagerly from then on.</summary>
    public bool Exhausted => _failures >= MaxFailures;

    /// <summary>Records one failed capture; true once the owner should stop capturing for good.</summary>
    public bool RecordFailure() => ++_failures >= MaxFailures;

    /// <summary>Records a capture that ran out of device memory: no failure is counted, and the owner waits the returned number of steps
    /// before capturing again.</summary>
    public int RecordOutOfMemory()
    {
        _backoffLeft = _nextBackoff;
        _nextBackoff = Math.Min(_nextBackoff * 2, MaxBackoffSteps);
        return _backoffLeft;
    }

    /// <summary>Records a capture that succeeded: the next out-of-memory back-off starts short again.</summary>
    public void RecordCaptured() => _nextBackoff = InitialBackoffSteps;

    /// <summary>Called once per step: true while a back-off lasts, and the step counts toward its end.</summary>
    public bool TakeBackoffStep()
    {
        if (_backoffLeft == 0) return false;
        _backoffLeft--;
        return true;
    }
}
