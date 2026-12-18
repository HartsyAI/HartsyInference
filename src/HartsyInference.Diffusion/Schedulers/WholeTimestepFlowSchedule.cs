namespace HartsyInference.Diffusion.Schedulers;

/// <summary>A shifted flow-match schedule whose model timesteps are cut to whole numbers: <c>linspace(σ_max, 0, steps + 1)</c> without its last
/// point, shifted by <c>s·σ/(1 + (s − 1)·σ)</c>, a terminal 0 for the sampler, and <c>(int)(1000·σ)</c> for the model. The sampler steps on σ
/// itself; only the model is asked at the cut value.
/// <para>The arithmetic is numpy's float64, rounded once to float32 at the end. The cut is taken from the float64 σ: taken from the rounded
/// one it is one too low or too high in a few schedules (shift 11 with 111 steps, shift 22 with 185).</para></summary>
public sealed class WholeTimestepFlowSchedule
{
    /// <summary>Training timesteps per unit σ.</summary>
    private const int TimestepScale = 1000;

    private readonly float[] _sigmas;
    private readonly int[] _timesteps;

    private WholeTimestepFlowSchedule(float[] sigmas, int[] timesteps)
    {
        _sigmas = sigmas;
        _timesteps = timesteps;
    }

    /// <summary>Builds the schedule for <paramref name="steps"/> denoise steps.</summary>
    /// <param name="shift">The schedule shift s; 1 leaves the grid linear.</param>
    /// <param name="sigmaMax">The grid's first point before the shift, in (0, 1].</param>
    public static WholeTimestepFlowSchedule Build(int steps, double shift, double sigmaMax = 1.0)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1);
        if (!double.IsFinite(shift) || shift <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(shift), shift, "Sigma shift must be a positive finite number.");
        if (!(sigmaMax > 0.0 && sigmaMax <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(sigmaMax), sigmaMax, "The first sigma must be in (0, 1].");
        float[] sigmas = new float[steps + 1];
        int[] timesteps = new int[steps];
        double stride = (0.0 - sigmaMax) / steps;
        for (int i = 0; i < steps; i++)
        {
            double grid = i * stride + sigmaMax;
            double sigma = shift * grid / (1 + (shift - 1) * grid);
            sigmas[i] = (float)sigma;
            timesteps[i] = (int)(sigma * TimestepScale);
        }
        return new WholeTimestepFlowSchedule(sigmas, timesteps);
    }

    /// <summary>The sampler's descending sigmas, the terminal 0 included. A new array per call.</summary>
    public float[] Sigmas() => [.. _sigmas];

    /// <summary>The whole timestep the model sees at each step.</summary>
    public IReadOnlyList<int> Timesteps => _timesteps;

    /// <summary>The σ the model is asked about where the sampler is at <paramref name="sigma"/>: the step's whole timestep over 1000.</summary>
    /// <exception cref="ArgumentException"><paramref name="sigma"/> is not one of the schedule's denoise sigmas.</exception>
    public float ModelSigma(float sigma)
    {
        int step = Array.IndexOf(_sigmas, sigma, 0, _timesteps.Length);
        if (step < 0)
            throw new ArgumentException($"Sigma {sigma} is not on this schedule; only its own {_timesteps.Length} steps have a whole timestep.", nameof(sigma));
        return _timesteps[step] / (float)TimestepScale;
    }
}
