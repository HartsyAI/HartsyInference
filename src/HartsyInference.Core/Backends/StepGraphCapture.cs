using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;

namespace HartsyInference.Core.Backends;

/// <summary>Captures a step graph for an owner that can run the step eagerly instead, so a refused capture never fails the request.</summary>
/// <remarks>A capture that throws (other than out-of-memory) or returns null counts as a failure against the owner's
/// <see cref="StepGraphFailureBudget"/>. Once the budget is exhausted the owner stops trying, and the step runs eagerly
/// from then on. Out-of-memory is not handled here: eager execution needs the same memory, so it still propagates.</remarks>
public static class StepGraphCapture
{
    /// <summary>True for the failures that stay fatal, because eager execution would need the same memory.</summary>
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

    /// <summary>True for running out of device memory (<see cref="OutOfVramException"/>, alone or inside an aggregate), the failure an owner that
    /// can release its graphs and run eagerly may wait out (<see cref="StepGraphFailureBudget.RecordOutOfMemory"/>) rather than fail on.</summary>
    public static bool IsDeviceOutOfMemory(Exception ex)
    {
        if (ex is OutOfVramException) return true;
        if (ex is AggregateException aggregate)
        {
            foreach (Exception inner in aggregate.InnerExceptions)
                if (IsDeviceOutOfMemory(inner)) return true;
        }
        return false;
    }

    /// <summary>
    /// Captures <paramref name="record"/> through <paramref name="backend"/>. Returns the graph handle, or null when the step
    /// must run eagerly: the capture was refused or invalidated, or the budget is already exhausted (no attempt is made then).
    /// </summary>
    public static object? TryCapture(IBackend backend, Action record, StepGraphFailureBudget budget, string owner)
    {
        if (budget.Exhausted) return null;
        object? graph = null;
        bool threw = false;
        try
        {
            graph = backend.CaptureGraph(record);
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
        }
        return graph;
    }

    /// <summary>Records one failed capture for <paramref name="owner"/>; logs once when the budget runs out. True once the owner should
    /// stop capturing.</summary>
    public static bool RecordFailure(StepGraphFailureBudget budget, string owner)
    {
        if (!budget.RecordFailure()) return false;
        Logs.Warning($"{owner}: step graph refused {StepGraphFailureBudget.MaxFailures} times; this owner runs eagerly from here on.");
        return true;
    }
}
