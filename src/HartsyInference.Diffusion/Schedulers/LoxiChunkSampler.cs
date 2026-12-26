using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Schedulers;

/// <summary>Samples the generated frames of one Loxi-Edit chunk with two velocity experts.</summary>
internal static class LoxiChunkSampler
{
    private const int Channels = 16;
    private const float ExpertBoundary = 834f;
    private static readonly FlowRefineSchedule Schedule = new([1f, 0.9375f, 833.3333f / 1000f, 0.625f, 0f]);

    internal static int Steps => Schedule.Steps;

    /// <summary>Return owned F32 latents for start 0 (two frames) or start 2, 3, ... (one frame).</summary>
    /// <param name="reference">One borrowed reference frame for the first chunk only.</param>
    /// <param name="driving">Borrowed driving frames in [1,16,T,H,W] order.</param>
    /// <param name="draw">Overwrite the borrowed destination with the next independent Gaussian draw.</param>
    /// <param name="high">Borrow the assembled input, zero-based step and timestep. Return an owned full velocity.</param>
    /// <param name="low">Same contract as the high-noise expert. Discard clip state if sampling fails.</param>
    internal static Tensor Sample(IBackend backend, int start, Tensor? reference, Tensor driving,
        Action<Tensor, CancellationToken> draw, Func<Tensor, int, float, CancellationToken, Tensor> high,
        Func<Tensor, int, float, CancellationToken, Tensor> low, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(driving);
        ArgumentNullException.ThrowIfNull(draw);
        ArgumentNullException.ThrowIfNull(high);
        ArgumentNullException.ThrowIfNull(low);
        if (start < 0 || start == 1)
            throw new ArgumentOutOfRangeException(nameof(start), "Loxi chunk starts are 0, 2, 3, ...");
        int offset = start == 0 ? 1 : 0;
        int frames = offset + 1;
        TensorShape shape = driving.Shape;
        if (driving.DType != DType.F32 || shape.Rank != 5 || shape[0] != 1 || shape[1] != Channels || shape[2] != frames ||
            shape[3] <= 0 || shape[4] <= 0 || shape[3] % 2 != 0 || shape[4] % 2 != 0)
            throw new ArgumentException($"Expected F32 [1,16,{frames},H,W] on the 2x2 patch grid.", nameof(driving));
        TensorShape single = new([1, Channels, 1, shape[3], shape[4]]);
        if (start == 0 ? reference is null || reference.DType != DType.F32 || reference.Shape != single : reference is not null)
            throw new ArgumentException("Supply one matching F32 reference frame on the first chunk only.", nameof(reference));

        cancel.ThrowIfCancellationRequested();
        int slots = offset + 2 * frames;
        if (shape[3] > int.MaxValue / (slots * Channels) / shape[4])
            throw new ArgumentException("The assembled chunk exceeds the tensor element limit.", nameof(driving));
        TensorShape full = new([1, Channels, slots, shape[3], shape[4]]);
        using Tensor input = new(full, DType.F32);
        using Tensor clean = new(shape, DType.F32);
        using Tensor velocity = new(shape, DType.F32);
        using Tensor noise = new(shape, DType.F32);
        Tensor latent = new(shape, DType.F32);
        try
        {
            draw(latent, cancel);
            cancel.ThrowIfCancellationRequested();
            StridedCopies.FillFrom(backend, input, driving);
            if (reference is not null)
                StridedCopies.ScatterAxis(backend, input, reference, 2, 0);
            StridedCopies.ScatterAxis(backend, input, driving, 2, offset + frames);
            for (int step = 0; step < Schedule.Steps; step++)
            {
                cancel.ThrowIfCancellationRequested();
                StridedCopies.ScatterAxis(backend, input, latent, 2, offset);
                float timestep = Schedule.Timestep(step);
                Func<Tensor, int, float, CancellationToken, Tensor> predict = timestep >= ExpertBoundary ? high : low;
                Tensor result = predict(input, step, timestep, cancel);
                if (result is null || result == input || result == reference || result == driving || result == latent || result == noise)
                    throw new InvalidOperationException("The expert must return an owned velocity tensor.");
                using Tensor prediction = result;
                cancel.ThrowIfCancellationRequested();
                if (prediction.DType != DType.F32 || prediction.Shape != full)
                    throw new ArgumentException($"Expected a full F32 velocity of shape {full}.");
                StridedCopies.SliceAxis(backend, velocity, prediction, 2, offset, frames);
                backend.AffineMix(clean, latent, velocity, 1f, -Schedule.Sigma(step));

                // Even the zero-weight draw advances the stream for the next chunk.
                draw(noise, cancel);
                cancel.ThrowIfCancellationRequested();
                float next = Schedule.Sigma(step + 1);
                backend.AffineMix(latent, clean, noise, 1f - next, next);
            }
            cancel.ThrowIfCancellationRequested();
            return latent;
        }
        catch
        {
            latent.Dispose();
            throw;
        }
    }
}
