using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Schedulers;

/// <summary>One causal WearAct block. Maps repeated input frames and the decoded prefix, then
/// samples F32 host latents. The caller primes garment history once before the first block.</summary>
internal sealed class WearActBlock
{
    private static readonly FlowMatchDmdScheduler First = new([1000, 750, 500, 250]);
    private static readonly FlowMatchDmdScheduler Later = new([1000, 500]);
    private readonly FlowMatchDmdScheduler _schedule;

    internal WearActBlock(int frames, int references, int index)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(frames, 1);
        if (references is < 1 or > 8)
            throw new ArgumentOutOfRangeException(nameof(references));
        BlockCount = frames <= 5 ? 1 : 2 + (frames - 6) / 8;
        if (index < 0 || index >= BlockCount)
            throw new ArgumentOutOfRangeException(nameof(index));

        _schedule = index == 0 ? First : Later;
        LatentFrames = frames == 1 ? 1 : 2;
        CacheStart = references + index * LatentFrames;
        FrameStart = index == 0 ? 0 : 5 + (index - 1) * 8;
        InputFrames = index == 0 ? 1 + (LatentFrames - 1) * 4 : 8;
        OutputFrames = Math.Min(InputFrames, frames - FrameStart);
    }

    internal int BlockCount { get; }
    internal int LatentFrames { get; }
    /// <summary>Absolute latent frame index including actual garment references, before token scaling.</summary>
    internal int CacheStart { get; }
    internal int FrameStart { get; }
    internal int InputFrames { get; }
    /// <summary>Emit only this many decoded frames, starting at frame zero of the decoded block.</summary>
    internal int OutputFrames { get; }
    internal int Steps => _schedule.NumSteps;

    /// <summary>Absolute source index at a block-local RGB position. Repeat the final frame to fill a short block.</summary>
    internal int SourceIndex(int position)
    {
        if (position < 0 || position >= InputFrames)
            throw new ArgumentOutOfRangeException(nameof(position));
        return FrameStart + Math.Min(position, OutputFrames - 1);
    }

    /// <summary>Model token time is truncated after warping. The clean estimate uses the full sigma.</summary>
    internal int TokenTime(int step) => (int)_schedule.Timestep(step);

    /// <summary>Borrow the clean source [1,48,T,H,W] and return owned generated latents. All callbacks
    /// borrow their tensors. Draw initial and intermediate noise from independent streams. Predict fills
    /// the velocity destination given noisy and clean source latents and the noisy token time. Source
    /// tokens always use time zero. Commit the final clean block once at zero, without source tokens.
    /// On failure or cancellation discard the clip's history before starting another clip.</summary>
    internal Tensor Sample(Tensor source, Action<Tensor, CancellationToken> initialNoise,
        Action<Tensor, CancellationToken> stepNoise,
        Action<Tensor, Tensor, int, Tensor, CancellationToken> predict,
        Action<Tensor, CancellationToken> commit, CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(initialNoise);
        ArgumentNullException.ThrowIfNull(stepNoise);
        ArgumentNullException.ThrowIfNull(predict);
        ArgumentNullException.ThrowIfNull(commit);
        TensorShape shape = source.Shape;
        if (source.DType != DType.F32 || shape.Rank != 5 || shape[0] != 1 || shape[1] != 48 ||
            shape[2] != LatentFrames || shape[3] <= 0 || shape[4] <= 0 || (shape[3] | shape[4]) % 2 != 0 ||
            shape.ElementCount > int.MaxValue)
            throw new ArgumentException($"Expected F32 [1,48,{LatentFrames},H,W] on a 2×2 patch grid.", nameof(source));

        using Tensor scratch = new(shape, DType.F32);
        Tensor sample = new(shape, DType.F32);
        try
        {
            initialNoise(sample, cancel);
            cancel.ThrowIfCancellationRequested();
            for (int step = 0; step < Steps; step++)
            {
                predict(sample, source, TokenTime(step), scratch, cancel);
                cancel.ThrowIfCancellationRequested();

                // The reference wrapper promotes x, sigma and velocity to double before rounding x0 once.
                double sigma = _schedule.Sigma(step);
                Span<float> x = sample.AsSpan<float>();
                ReadOnlySpan<float> velocity = scratch.AsReadOnlySpan<float>();
                for (int i = 0; i < x.Length; i++)
                    x[i] = (float)(x[i] - sigma * velocity[i]);

                if (step + 1 < Steps)
                {
                    stepNoise(scratch, cancel);
                    cancel.ThrowIfCancellationRequested();
                    _schedule.AddNoise(sample, scratch, step + 1);
                }
                cancel.ThrowIfCancellationRequested();
            }
            commit(sample, cancel);
            cancel.ThrowIfCancellationRequested();
            return sample;
        }
        catch
        {
            sample.Dispose();
            throw;
        }
    }
}
