using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>Renders the latents of a song in windows that overlap, as upstream does by default: a window starts inside the one before, is
/// held to the latents that one left there, and goes on from them. Memory does not grow with the song.</summary>
/// <remarks>Follows <c>acemusic/timeline.py</c>, <c>acemusic/pipeline.py</c> and <c>acemusic/backend/pytorch/dit.py</c> in
/// github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0). Every window draws the same
/// noise.</remarks>
public static class AceFlashWindows
{
    /// <summary>Frames of one window, frames it shares with the window before, and how many of those at the seam are rendered again and
    /// faded in.</summary>
    public const int WindowFrames = 768, ContextFrames = 256, RedoneFrames = 16;

    /// <summary>Renders <paramref name="codes"/> to latents <c>[1, frames, 128]</c> (caller owns).</summary>
    /// <param name="prompt">The caption's encoding, <c>[1, tokens, 1024]</c>.</param>
    /// <param name="lyrics">The lyrics' encoding, <c>[1, tokens, 1024]</c>.</param>
    /// <param name="shift">Moves the solver's times towards noise when above 1.</param>
    /// <param name="progress">Told the solver intervals that have finished and how many there are in all windows.</param>
    public static Tensor Render(IBackend backend, AceFlashFlowModel model, int[] codes, Tensor prompt, Tensor lyrics, long seed,
        int steps = AceFlashSolver.DefaultSteps, float shift = 1f, Action<int, int>? progress = null, CancellationToken cancel = default) =>
        Render(backend, model, codes, prompt, lyrics, seed, steps, (WindowFrames, ContextFrames, RedoneFrames), shift, progress, cancel);

    internal static Tensor Render(IBackend backend, AceFlashFlowModel model, int[] codes, Tensor prompt, Tensor lyrics, long seed, int steps,
        (int Frames, int Context, int Redone) size, float shift = 1f, Action<int, int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(codes);
        ArgumentOutOfRangeException.ThrowIfZero(codes.Length, nameof(codes));
        const int channels = AceFlashFlowModel.Channels;
        int[] starts = OverlapChunk.Starts(codes.Length, size.Frames, size.Context, fullLast: false);
        float[] drawn = AceFlashNoise.Draw(size.Frames, seed);
        Tensor song = new(new TensorShape(1, codes.Length, channels), DType.F32);
        try
        {
            for (int i = 0; i < starts.Length; i++)
            {
                int start = starts[i], frames = Math.Min(size.Frames, codes.Length - start), shared = i == 0 ? 0 : size.Context;
                int held = Math.Max(0, shared - size.Redone), before = i * steps;
                using Tensor noise = new(new TensorShape(1, frames, channels), DType.F32);
                drawn.AsSpan(0, frames * channels).CopyTo(noise.AsSpan<float>());
                using AceFlashFlowModel.Song window = model.Prepare(backend, codes[start..(start + frames)], prompt, lyrics, padOdd: false);
                using HeldRows? rows = held == 0 ? null : new HeldRows(song.AsReadOnlySpan<float>().Slice(start * channels, held * channels), noise);
                using Tensor latents = AceFlashSolver.Solve(backend, noise, (state, time) =>
                {
                    if (rows is null) return window.Velocity(state, time);
                    using Tensor mixed = rows.Apply(backend, state, time);
                    return window.Velocity(mixed, time);
                }, steps, shift, done => progress?.Invoke(before + done, starts.Length * steps), cancel: cancel);
                backend.Sync();
                Join(song.AsSpan<float>()[(start * channels)..], latents.AsReadOnlySpan<float>(), held, shared);
            }
            return song;
        }
        catch
        {
            song.Dispose();
            throw;
        }
    }

    /// <summary>Writes a window after the song so far: nothing over the held frames, a linear fade over the rest of the shared ones.</summary>
    private static void Join(Span<float> song, ReadOnlySpan<float> window, int held, int shared)
    {
        const int channels = AceFlashFlowModel.Channels;
        for (int row = held; row < shared; row++)
        {
            float weight = shared - held == 1 ? 0f : (row - held) / (shared - held - 1f);
            for (int at = row * channels; at < (row + 1) * channels; at++) song[at] += (window[at] - song[at]) * weight;
        }
        window[(shared * channels)..].CopyTo(song[(shared * channels)..]);
    }

    /// <summary>Puts the first rows of a noisy state where finished latents are at that time of the flow.</summary>
    private sealed class HeldRows : IDisposable
    {
        private readonly Tensor _free, _song, _noise;

        internal HeldRows(ReadOnlySpan<float> finished, Tensor noise)
        {
            (_free, _song, _noise) = (new Tensor(noise.Shape, DType.F32), new Tensor(noise.Shape, DType.F32), new Tensor(noise.Shape, DType.F32));
            _free.AsSpan<float>()[..finished.Length].Clear();
            _free.AsSpan<float>()[finished.Length..].Fill(1f);
            _song.AsSpan<float>().Clear();
            finished.CopyTo(_song.AsSpan<float>());
            _noise.AsSpan<float>().Clear();
            noise.AsReadOnlySpan<float>()[..finished.Length].CopyTo(_noise.AsSpan<float>());
        }

        internal Tensor Apply(IBackend backend, Tensor state, double time)
        {
            using Tensor rest = new(state.Shape, DType.F32), held = new(state.Shape, DType.F32);
            backend.Mul(rest, state, _free);
            backend.AffineMix(held, _song, _noise, (float)(1 - time), (float)time);
            Tensor mixed = new(state.Shape, DType.F32);
            backend.Add(mixed, rest, held);
            return mixed;
        }

        public void Dispose()
        {
            _free.Dispose();
            _song.Dispose();
            _noise.Dispose();
        }
    }
}
