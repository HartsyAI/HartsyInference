using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;

namespace HartsyInference.Core.Backends;

/// <summary>Captures a step graph for an owner that can run the step eagerly instead, so a refused capture never fails the request.</summary>
/// <remarks>A capture that throws (other than out-of-memory) or returns null counts as a failure against the owner's
/// <see cref="StepGraphFailureBudget"/>. Once the budget is exhausted the owner stops trying, and the step runs eagerly
/// from then on. A capture that runs out of device memory is not counted: the step runs eagerly and the owner waits a back-off
/// (<see cref="StepGraphFailureBudget.RecordOutOfMemory"/>) before capturing again, as a capture refused for that reason did before
/// the error was typed. Host out-of-memory is not handled here and propagates.</remarks>
public static class StepGraphCapture
{
    /// <summary>True for running out of memory, host or device.</summary>
    public static bool IsOutOfMemory(Exception ex)
    {
        if (ex is OutOfMemoryException or OutOfVramException or OutOfHostMemoryException) return true;
        if (ex is AggregateException aggregate)
        {
            foreach (Exception inner in aggregate.InnerExceptions)
                if (IsOutOfMemory(inner)) return true;
        }
        return false;
    }

    /// <summary>True for running out of device memory (<see cref="OutOfVramException"/>, alone or inside an aggregate) and not host memory, the
    /// failure an owner that can release its graphs and run eagerly waits out (<see cref="StepGraphFailureBudget.RecordOutOfMemory"/>) rather
    /// than fail on.</summary>
    public static bool IsDeviceOutOfMemory(Exception ex) => HasDeviceOutOfMemory(ex) && !HasHostOutOfMemory(ex);

    private static bool HasDeviceOutOfMemory(Exception ex) =>
        ex is OutOfVramException || (ex is AggregateException aggregate && aggregate.InnerExceptions.Any(HasDeviceOutOfMemory));

    private static bool HasHostOutOfMemory(Exception ex) =>
        ex is OutOfMemoryException or OutOfHostMemoryException
        || (ex is AggregateException aggregate && aggregate.InnerExceptions.Any(HasHostOutOfMemory));

    /// <summary>
    /// Captures <paramref name="record"/> through <paramref name="backend"/>. Returns the graph handle, or null when the step
    /// must run eagerly: the capture was refused, invalidated or ran out of device memory, the budget is already exhausted, or a
    /// back-off after an out-of-memory is still running (no attempt is made then).
    /// </summary>
    public static object? TryCapture(IBackend backend, Action record, StepGraphFailureBudget budget, string owner)
    {
        if (budget.Exhausted || budget.TakeBackoffStep()) return null;
        object? graph = null;
        bool threw = false;
        try
        {
            graph = backend.CaptureGraph(record);
        }
        catch (Exception ex) when (IsDeviceOutOfMemory(ex))
        {
            int steps = budget.RecordOutOfMemory();
            Logs.Warning($"{owner}: step graph ran out of device memory capturing ({ex.Message}); this step runs eagerly and the next {steps} "
                + "captures are skipped.");
            return null;
        }
        catch (Exception ex) when (!IsOutOfMemory(ex))
        {
            threw = true;
            Logs.Warning($"{owner}: step graph did not capture ({ex.Message}); this step runs eagerly.");
        }
        if (graph is null)
        {
            if (!threw) Logs.Warning($"{owner}: the backend declined the step graph; this step runs eagerly.");
            RecordFailure(budget, owner);
            return null;
        }
        budget.RecordCaptured();
        return graph;
    }

    /// <summary>Records one failed capture for <paramref name="owner"/>; logs once when the budget runs out. True once the owner should stop
    /// capturing.</summary>
    public static bool RecordFailure(StepGraphFailureBudget budget, string owner)
    {
        if (!budget.RecordFailure()) return false;
        Logs.Warning($"{owner}: step graph refused {StepGraphFailureBudget.MaxFailures} times; this owner runs eagerly from here on.");
        return true;
    }
}
