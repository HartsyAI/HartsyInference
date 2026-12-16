using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The flow solver of ACE Music V1 Flash: the explicit midpoint rule from noise at time 1 to the song at time 0, two model calls an interval.</summary>
public static class AceFlashSolver
{
    /// <summary>Intervals of the released recipe.</summary>
    public const int DefaultSteps = 16;

    /// <summary>Solves from <paramref name="noise"/> (<c>[1, frames, 128]</c>) and returns the latents (caller owns).</summary>
    /// <param name="velocity">The model: noisy latents and time to velocity.</param>
    /// <param name="steps">Intervals.</param>
    /// <param name="shift">Moves the intervals towards noise when above 1; the released recipe uses 1.</param>
    /// <param name="progress">Told the interval that has just finished, from 1.</param>
    public static Tensor Solve(IBackend backend, Tensor noise, Func<Tensor, double, Tensor> velocity, int steps = DefaultSteps, float shift = 1f, Action<int>? progress = null,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(noise);
        ArgumentNullException.ThrowIfNull(velocity);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        if (!(shift > 0) || !float.IsFinite(shift)) throw new ArgumentOutOfRangeException(nameof(shift), shift, "The shift is a positive number.");
        // The state is the pair (song, noise) whose mix at a time is what the model sees, as upstream keeps it.
        Tensor song = new(noise.Shape, DType.F32), rest = new(noise.Shape, DType.F32);
        try
        {
            song.AsSpan<float>().Clear();
            backend.SliceRows(rest, noise, 0);
            for (int i = 0; i < steps; i++)
            {
                double start = Time(i, steps, shift), middle = (start + Time(i + 1, steps, shift)) / 2;
                using Tensor state = Mix(backend, song, rest, 1 - start, start);
                Tensor halfSong, halfRest;
                using (Tensor first = Call(velocity, state, start, cancel))
                {
                    halfSong = Mix(backend, state, first, 1, -start);
                    halfRest = Mix(backend, state, first, 1, 1 - start);
                }
                Tensor between = Mix(backend, halfSong, halfRest, 1 - middle, middle);
                halfSong.Dispose(); halfRest.Dispose();
                using (between)
                using (Tensor second = Call(velocity, between, middle, cancel))
                {
                    song.Dispose(); rest.Dispose();
                    song = Mix(backend, state, second, 1, -start);
                    rest = Mix(backend, state, second, 1, 1 - start);
                }
                progress?.Invoke(i + 1);
            }
            rest.Dispose();
            return song;
        }
        catch
        {
            song.Dispose();
            rest.Dispose();
            throw;
        }
    }

    /// <summary>The time after <paramref name="index"/> of <paramref name="steps"/> intervals.</summary>
    internal static double Time(int index, int steps, float shift)
    {
        // torch.linspace fills from both ends in single precision.
        float step = -1f / steps;
        float u = index <= steps / 2 ? 1f + step * index : 0f - step * (steps - index);
        return shift * u / (1 + (shift - 1) * u);
    }

    private static Tensor Call(Func<Tensor, double, Tensor> velocity, Tensor state, double time, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        return velocity(state, time);
    }

    private static Tensor Mix(IBackend backend, Tensor a, Tensor b, double x, double y)
    {
        Tensor output = new(a.Shape, DType.F32);
        backend.AffineMix(output, a, b, (float)x, (float)y);
        return output;
    }
}
