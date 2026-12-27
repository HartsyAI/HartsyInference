using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Schedulers;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>JiT-World sampling for the four-step DMD checkpoint. All latents arrive in
/// H3 patch order. The caller owns the random stream, including the three re-noising draws.</summary>
internal static class JitWorldSampler
{
    private static readonly FlowMatchDmdScheduler Schedule = new FlowMatchDmdScheduler([4, 3, 2, 1],
        timestepShift: 3f, numTrainTimesteps: 4);

    /// <summary>Number of distinct target times in the checkpoint schedule.</summary>
    internal static int Steps => Schedule.NumSteps;

    /// <summary>Endpoint-conditioned target time for one DMD prediction.</summary>
    internal static float Time(int step) => 1f - Schedule.Sigma(step);

    /// <summary>Returns owned video rows for the target only. Conditions and the four noise tensors are borrowed.</summary>
    /// <remarks>For continuation, concatenate previous then current text and audio. Pass the previous
    /// boxes and clean patch rows separately. History is in the selector's slot order.</remarks>
    internal static Tensor Sample(IBackend backend, MiniMaxH3Transformer model, JitWorldBlock block,
        Tensor text, Tensor boxes, Tensor audio, Tensor? firstFrame, IReadOnlyList<Tensor> noise,
        CancellationToken cancel = default, Tensor? previousBoxes = null, Tensor? clean = null,
        IReadOnlyList<Tensor>? history = null, MiniMaxH3Transformer.JitSession? session = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(block);
        ArgumentNullException.ThrowIfNull(noise);
        cancel.ThrowIfCancellationRequested();
        int patches = block.OutputRows.Length;
        int reference = block.FrameRows;
        const int channels = 96;
        TensorShape shape = new TensorShape(patches, channels);
        if (boxes is null || boxes.DType != DType.F32 || boxes.Shape != shape)
            throw new ArgumentException("Expected a full block of F32 box rows.", nameof(boxes));
        if (reference == 0 ? firstFrame is not null : firstFrame is null || firstFrame.DType != DType.F32
            || firstFrame.Shape != new TensorShape(reference, channels))
            throw new ArgumentException("The memory rows must match the first-frame layout.", nameof(firstFrame));
        bool Valid(Tensor? t) => t is not null && t.DType == DType.F32 && t.Shape == shape;
        if (block.IsContinuation ? !Valid(previousBoxes) || !Valid(clean) : previousBoxes is not null || clean is not null)
            throw new ArgumentException("A continuation requires previous boxes and clean rows together.");
        if ((history?.Count ?? 0) != block.HistoryCount || history is not null && history.Any(t => !Valid(t)))
            throw new ArgumentException("Expected one full set of F32 rows per historical slot.", nameof(history));
        if (noise.Count != Schedule.NumSteps || noise.Any(t => t is null || t.DType != DType.F32 || t.Shape != shape))
            throw new ArgumentException("Expected four full blocks of F32 noise rows.", nameof(noise));

        using Tensor input = new Tensor(new TensorShape(block.Layout.VideoRows.Length, channels), DType.F32);
        int values = checked(patches * channels);
        int cursor = 0;
        void Append(Tensor rows)
        {
            ReadOnlySpan<float> data = rows.AsReadOnlySpan<float>();
            data.CopyTo(input.AsSpan<float>()[cursor..]);
            cursor += data.Length;
        }
        if (block.IsContinuation)
        {
            Append(previousBoxes!);
            Append(clean!);
        }
        Append(boxes);
        int target = cursor;
        cursor += values;
        if (firstFrame is not null) Append(firstFrame);
        if (history is not null)
            foreach (Tensor rows in history) Append(rows);
        Tensor sample = new Tensor(shape, DType.F32);
        try
        {
            noise[0].AsSpan<float>().CopyTo(sample.AsSpan<float>());
            for (int step = 0; step < Schedule.NumSteps; step++)
            {
                cancel.ThrowIfCancellationRequested();
                sample.AsSpan<float>().CopyTo(input.AsSpan<float>().Slice(target, values));
                using Tensor velocity = model.ForwardJitWorld(backend, block, text, input, audio, Time(step),
                    session: session, step: step, cancel: cancel);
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
