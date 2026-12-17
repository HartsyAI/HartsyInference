using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs.Oobleck;

/// <summary>The loop both directions of the Oobleck VAE run in parts: a whole-song attempt while the song fits one core, then cores of at most the given
/// size, each of which may be refused by the device and is then retried with half the core, down to <see cref="MinCoreFrames"/>.</summary>
internal static class OobleckParts
{
    /// <summary>The smallest core a part goes down to.</summary>
    internal const int MinCoreFrames = 128;

    /// <summary>Runs the song through <paramref name="whole"/> when it fits one core, else through <paramref name="part"/> over cores of <paramref name="coreFrames"/>.
    /// A part the device refuses keeps what finished, trims the pool and goes on with half the core; refused at the smallest core, one error that
    /// <see cref="OutOfVramException.RetryCannotHelp"/> marks ends it. <paramref name="cancel"/> is checked before each part.</summary>
    /// <param name="stage">"decode" or "encode", for the messages.</param>
    /// <param name="whole">Does the whole song in one go.</param>
    /// <param name="allocate">Makes the result a part writes into; freed if the run fails.</param>
    /// <param name="part">Does the frames [start, end) into the result.</param>
    /// <param name="onPart">Gets (done, total) after each part, a fraction whose unit is the loop's own: parts until a part is refused, frames after, so the fraction never goes back.</param>
    internal static Tensor Run(IBackend backend, string stage, int frames, int coreFrames, CancellationToken cancel, Action<int, int>? onPart,
        Func<Tensor> whole, Func<Tensor> allocate, Action<Tensor, int, int> part)
    {
        int core = coreFrames;
        // A single part would cover everything; go straight through rather than paying for the copies.
        while (frames <= core)
        {
            try
            {
                Tensor all = whole();
                onPart?.Invoke(1, 1);
                return all;
            }
            catch (Exception ex) when (StageResidency.IsOutOfVram(ex))
            {
                core = SmallerCore(backend, stage, ex, core, frames, 0);
            }
        }

        Tensor result = allocate();
        try
        {
            int start = 0, done = 0;
            bool fellBack = core != coreFrames;
            while (start < frames)
            {
                cancel.ThrowIfCancellationRequested();
                int end = Math.Min(frames, start + core);
                try
                {
                    part(result, start, end);
                }
                catch (Exception ex) when (StageResidency.IsOutOfVram(ex))
                {
                    core = SmallerCore(backend, stage, ex, core, frames, start);
                    fellBack = true;
                    continue;
                }
                start = end;
                done++;
                if (fellBack) onPart?.Invoke(start, frames);
                else onPart?.Invoke(done, done + (frames - start + core - 1) / core);
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    /// <summary>The core to go on with after the device refused a part of <paramref name="core"/> frames: half of it, the pool trimmed; or the error that
    /// ends the run when the part, or the whole song if that is shorter, was already no larger than the smallest core. Never frees the activations: a latent
    /// that lives only on the device would go with them.</summary>
    /// <param name="frames">Frames in the song, so a whole-song attempt halves toward a part that tiles.</param>
    /// <param name="from">The frame the next part starts at, for the log.</param>
    private static int SmallerCore(IBackend backend, string stage, Exception refused, int core, int frames, int from)
    {
        int refusedFrames = Math.Min(core, frames);
        if (refusedFrames <= MinCoreFrames)
        {
            throw new OutOfVramException(
                $"The {stage} stage ran out of VRAM on a part of {refusedFrames} latent frames; it uses none smaller than {MinCoreFrames} ({refused.Message}). "
                + "Free GPU memory or unload other models, then run it again, or make the song shorter.", refused)
            {
                RetryCannotHelp = true,
            };
        }
        backend.TrimMemoryPool();
        int smaller = Math.Max(MinCoreFrames, Math.Min(core, frames - 1) / 2);
        Logs.Warning($"[Oobleck] The device refused a {stage} part of {core} latent frames ({refused.Message}); continuing from frame {from} with parts of {smaller}.");
        return smaller;
    }
}
