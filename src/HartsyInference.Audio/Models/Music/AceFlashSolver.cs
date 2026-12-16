using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The flow solver of ACE Music V1 Flash: the explicit midpoint rule from noise at time 1 to the song at time 0, two model calls an interval.</summary>
/// <remarks>Follows <c>acemusic/backend/pytorch/dit_sampling.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0). Every state it keeps is
/// pinned on the device, so the model or <c>progress</c> may free activations between operations.</remarks>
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
        Check(steps, shift);
        // The state is the pair (song, noise) whose mix at a time is what the model sees, as upstream keeps it.
        Tensor empty = new(noise.Shape, DType.F32);
        empty.AsSpan<float>().Clear();
        Tensor initial = new(noise.Shape, DType.F32);
        backend.SliceRows(initial, noise, 0);
        Kept song = new(backend, empty), rest = new(backend, initial);
        try
        {
            for (int i = 0; i < steps; i++)
            {
                double start = Time(i, steps, shift), middle = (start + Time(i + 1, steps, shift)) / 2;
                using Kept state = new(backend, Mix(backend, song.Value, rest.Value, 1 - start, start));
                Tensor between;
                using (Tensor first = Call(velocity, state.Value, start, cancel))
                using (Tensor halfSong = Mix(backend, state.Value, first, 1, -start), halfRest = Mix(backend, state.Value, first, 1, 1 - start))
                    between = Mix(backend, halfSong, halfRest, 1 - middle, middle);
                using Kept half = new(backend, between);
                using Tensor second = Call(velocity, half.Value, middle, cancel);
                song.Dispose();
                song = new Kept(backend, Mix(backend, state.Value, second, 1, -start));
                rest.Dispose();
                rest = new Kept(backend, Mix(backend, state.Value, second, 1, 1 - start));
                progress?.Invoke(i + 1);
            }
            rest.Dispose();
            return song.Release();
        }
        catch
        {
            song.Dispose();
            rest.Dispose();
            throw;
        }
    }

    /// <summary>Refuses settings the solver cannot run.</summary>
    internal static void Check(int steps, float shift)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        if (!(shift > 0) || !float.IsFinite(shift)) throw new ArgumentOutOfRangeException(nameof(shift), shift, "The shift is a positive number.");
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

    /// <summary>A tensor that a sweep of the device's activations leaves alone until it is disposed or released.</summary>
    private sealed class Kept : IDisposable
    {
        private readonly IBackend _backend;

        internal Kept(IBackend backend, Tensor value)
        {
            _backend = backend;
            Value = value;
            backend.PinActivation(value);
        }

        internal Tensor Value { get; }

        internal Tensor Release()
        {
            _backend.UnpinActivation(Value);
            return Value;
        }

        public void Dispose() => Release().Dispose();
    }

    private static Tensor Mix(IBackend backend, Tensor a, Tensor b, double x, double y)
    {
        Tensor output = new(a.Shape, DType.F32);
        backend.AffineMix(output, a, b, (float)x, (float)y);
        return output;
    }
}
