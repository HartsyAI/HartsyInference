using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Models.ActionMeshV2;

/// <summary>Integrates the ActionMeshV2 flow over a short window of packed deformation nodes.</summary>
internal static class ActionMeshFlow
{
    internal const int NodeWidth = 9;
    internal const int MaximumNodes = 128;
    internal const int MaximumFrames = 16;

    /// <summary>Predicts the two velocities using the per-frame model times and zero or real video conditioning.</summary>
    internal delegate void Predict(ReadOnlySpan<float> poses, ReadOnlySpan<float> times,
        Span<float> unconditional, Span<float> conditional);

    /// <summary>Samples one window. The first frame stays clean and additional pinned frames follow the noise schedule.</summary>
    internal static void Sample(Span<float> output, ReadOnlySpan<float> noise, ReadOnlySpan<float> fixedPoses,
        int nodes, int pinnedFrames, int steps, double shift, float guidance, Predict predict, CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(nodes, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(nodes, MaximumNodes);
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        if (!double.IsFinite(shift) || shift <= 0d || !float.IsFinite(guidance))
            throw new ArgumentException("The shift must be positive and both shift and guidance must be finite.");
        ArgumentNullException.ThrowIfNull(predict);

        int frameWidth = nodes * NodeWidth;
        int frames = noise.Length / frameWidth;
        if (frames is < 1 or > MaximumFrames || noise.Length != frames * frameWidth || output.Length != noise.Length ||
            pinnedFrames < 1 || pinnedFrames > frames || fixedPoses.Length != pinnedFrames * frameWidth)
            throw new ArgumentException("Expected up to 16 complete node frames and at least one complete pinned frame.");
        if (output.Overlaps(noise) || output.Overlaps(fixedPoses))
            throw new ArgumentException("The output must have separate storage from the noise and pinned poses.");
        cancellationToken.ThrowIfCancellationRequested();

        double[] schedule = RectifiedFlowSampler.Schedule(steps, shift);
        float[] times = new float[steps + 1];
        for (int i = 0; i < times.Length; ++i)
            times[i] = (float)schedule[i] * 1000f;
        noise.CopyTo(output);
        fixedPoses[..frameWidth].CopyTo(output);
        int pinnedEnd = fixedPoses.Length;

        using Tensor velocities = new(new TensorShape(2, noise.Length), DType.F32);
        Span<float> unconditional = velocities.AsSpan<float>()[..noise.Length];
        Span<float> conditional = velocities.AsSpan<float>()[noise.Length..];
        Span<float> frameTimes = stackalloc float[frames];
        frameTimes[0] = 0f;
        for (int step = 0; step < steps; ++step)
        {
            cancellationToken.ThrowIfCancellationRequested();
            frameTimes[1..].Fill(times[step]);
            predict(output, frameTimes, unconditional, conditional);
            cancellationToken.ThrowIfCancellationRequested();

            float next = times[step + 1] / 1000f;
            float delta = times[step] / 1000f - next;
            for (int i = frameWidth; i < pinnedEnd; ++i)
                output[i] = (1f - next) * fixedPoses[i] + next * noise[i];
            for (int i = pinnedEnd; i < output.Length; ++i)
                output[i] += delta * (unconditional[i] + guidance * (conditional[i] - unconditional[i]));
        }

        // A final copy also preserves the sign of zero in the pinned values.
        fixedPoses.CopyTo(output);
        foreach (float value in output)
            if (!float.IsFinite(value))
                throw new ArithmeticException("ActionMeshV2 flow produced a non-finite node pose.");
    }
}
