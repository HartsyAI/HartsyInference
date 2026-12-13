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
    public static bool IsOutOfMemory(Exception ex) => ex is OutOfMemoryException or OutOfVramException or OutOfHostMemoryException;

    /// <summary>
    /// Captures <paramref name="record"/> through <paramref name="backend"/>. Returns the graph handle, or null when the step
    /// must run eagerly: the capture was refused or invalidated, or the budget is already exhausted (no attempt is made then).
    /// </summary>
    public static object? TryCapture(IBackend backend, Action record, StepGraphFailureBudget budget, string owner)
    {
        if (budget.Exhausted) return null;
        object? graph = null;
        try
        {
            graph = backend.CaptureGraph(record);
        }
        catch (Exception ex) when (!IsOutOfMemory(ex))
        {
            Logs.Warning($"{owner}: step graph did not capture ({ex.Message}); this step runs eagerly.");
        }
        if (graph is null) RecordFailure(budget, owner);
        return graph;
    }

    /// <summary>Records one failed capture for <paramref name="owner"/>; logs once when the budget runs out. True once the owner should stop capturing.</summary>
    public static bool RecordFailure(StepGraphFailureBudget budget, string owner)
    {
        if (!budget.RecordFailure()) return false;
        Logs.Warning($"{owner}: step graph capture failed {StepGraphFailureBudget.MaxFailures} times; this owner runs eagerly from here on.");
        return true;
    }
}
