using System.Diagnostics;
using HartsyInference.Core.Logging;

namespace HartsyInference.Diffusion.Models.Duo;

/// <summary>Runs a decoder call inside the caller's scope for that decoder (the scope places the decoder's weights for the call and frees them
/// after), shared by <see cref="DuoSession"/> and <see cref="DuoBlockStream"/>.</summary>
internal static class DuoDecodeScope
{
    /// <summary>Runs <paramref name="call"/> inside the scope of <paramref name="kind"/> when it <paramref name="decodes"/>. A scope that fails to
    /// close after a call that threw is logged, so the call's exception is the one the caller sees.</summary>
    public static T Run<T>(Func<DuoCodecKind, IDisposable>? scope, DuoCodecKind kind, bool decodes, Func<T> call)
    {
        IDisposable? opened = decodes ? scope?.Invoke(kind) : null;
        T result;
        long start = Stopwatch.GetTimestamp();
        try
        {
            result = call();
        }
        catch (Exception error)
        {
            try
            {
                opened?.Dispose();
            }
            catch (Exception closing)
            {
                Logs.Warning($"[Duo] Closing the {kind} decode scope failed after the decode failed ({error.Message}): {closing.Message}");
            }
            throw;
        }
        if (decodes)
        {
            Logs.Info($"[Duo] {kind} decode {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms.");
        }
        opened?.Dispose();
        return result;
    }
}
