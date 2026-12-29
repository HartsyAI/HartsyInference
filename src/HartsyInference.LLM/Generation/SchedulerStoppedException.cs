namespace HartsyInference.LLM.Generation;

/// <summary>A request the <see cref="DynamicBatchScheduler"/> could not finish because the scheduler stopped or its loop failed. The caller may retry.</summary>
/// <remarks>Derives from <see cref="ObjectDisposedException"/>, so handlers that already catch the disposal exception still see it.</remarks>
public sealed class SchedulerStoppedException()
    : ObjectDisposedException(nameof(DynamicBatchScheduler), "The batch scheduler stopped before this request finished. Retry the request.");
