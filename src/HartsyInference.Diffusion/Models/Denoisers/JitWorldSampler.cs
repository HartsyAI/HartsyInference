using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Schedulers;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>JiT-World first-block sampling for the four-step DMD checkpoint. All latents arrive in
/// H3 patch order. The caller owns the random stream, including the three re-noising draws.</summary>
internal static class JitWorldSampler
{
    private static readonly FlowMatchDmdScheduler Schedule = new FlowMatchDmdScheduler([4, 3, 2, 1],
        timestepShift: 3f, numTrainTimesteps: 4);

    /// <summary>Returns owned video rows for the target only. Conditions and the four noise tensors are borrowed.</summary>
    internal static Tensor Sample(IBackend backend, MiniMaxH3Transformer model, JitWorldBlock block,
        Tensor text, Tensor boxes, Tensor audio, Tensor? firstFrame, IReadOnlyList<Tensor> noise,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(block);
        ArgumentNullException.ThrowIfNull(noise);
        cancel.ThrowIfCancellationRequested();
        int patches = block.OutputRows.Length;
        int reference = block.Layout.VideoRows.Length - patches * 2;
        const int channels = 96;
        TensorShape shape = new TensorShape(patches, channels);
        if (boxes is null || boxes.DType != DType.F32 || boxes.Shape != shape)
            throw new ArgumentException("Expected a full block of F32 box rows.", nameof(boxes));
        if (reference == 0 ? firstFrame is not null : firstFrame is null || firstFrame.DType != DType.F32
            || firstFrame.Shape != new TensorShape(reference, channels))
            throw new ArgumentException("The memory rows must match the first-frame layout.", nameof(firstFrame));
        if (noise.Count != Schedule.NumSteps || noise.Any(t => t is null || t.DType != DType.F32 || t.Shape != shape))
            throw new ArgumentException("Expected four full blocks of F32 noise rows.", nameof(noise));

        using Tensor input = new Tensor(new TensorShape(block.Layout.VideoRows.Length, channels), DType.F32);
        int values = checked(patches * channels);
        boxes.AsSpan<float>().CopyTo(input.AsSpan<float>());
        if (firstFrame is not null)
            firstFrame.AsSpan<float>().CopyTo(input.AsSpan<float>()[(2 * values)..]);
        Tensor sample = new Tensor(shape, DType.F32);
        try
        {
            noise[0].AsSpan<float>().CopyTo(sample.AsSpan<float>());
            for (int step = 0; step < Schedule.NumSteps; step++)
            {
                cancel.ThrowIfCancellationRequested();
                sample.AsSpan<float>().CopyTo(input.AsSpan<float>().Slice(values, values));
                float time = 1f - Schedule.Sigma(step);
                using Tensor velocity = model.ForwardJitWorld(backend, block, text, input, audio, time, cancel: cancel);
                if (velocity.Shape != shape || velocity.DType != DType.F32)
                    throw new InvalidOperationException("Expected one H3 video velocity per patch.");
                // H3 predicts data minus noise. The shared DMD scheduler consumes noise minus data.
                backend.Scale(velocity, velocity, -1f);
                Schedule.ToX0(sample, velocity, step);
                if (step + 1 < Schedule.NumSteps)
                    Schedule.AddNoise(sample, noise[step + 1], step + 1);
            }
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
