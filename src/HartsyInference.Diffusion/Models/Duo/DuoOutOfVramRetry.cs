using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;

namespace HartsyInference.Diffusion.Models.Duo;

/// <summary>One retry of a block or a decode that ran out of device memory, when the caller frees what it holds beyond the per-call route (a video
/// decoder kept resident for the run). The chunk session and the stream decoders leave their state as it was when a call throws, so the retry
/// repeats the same call.</summary>
internal static class DuoOutOfVramRetry
{
    /// <summary>Runs <paramref name="call"/>; when it runs out of device memory and <paramref name="release"/> frees something, runs it once more.</summary>
    public static T Run<T>(Func<bool>? release, string what, Func<T> call)
    {
        try
        {
            return call();
        }
        catch (OutOfVramException ex)
        {
            if (!Released(release))
            {
                throw;
            }
            Logs.Warning($"[Duo] The {what} ran out of device memory ({ex.Message}); retrying once without the resident decoder.");
        }
        return call();
    }

    /// <summary>One block's step callback for a call that may be retried: the retry reports only the steps past those already reported, so progress
    /// never goes back.</summary>
    public static Action<int>? Forward(Action<int>? onStep)
    {
        if (onStep is null)
        {
            return null;
        }
        int reported = 0;
        return step =>
        {
            if (step > reported)
            {
                reported = step;
                onStep(step);
            }
        };
    }

    /// <summary>A release that fails does not hide the out-of-memory error, so the engine's recovery still runs.</summary>
    private static bool Released(Func<bool>? release)
    {
        if (release is null)
        {
            return false;
        }
        try
        {
            return release();
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Duo] Releasing the resident decoder after running out of device memory failed: {ex.Message}");
            return false;
        }
    }
}
