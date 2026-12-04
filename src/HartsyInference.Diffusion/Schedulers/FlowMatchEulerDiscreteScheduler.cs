using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Schedulers;

/// <summary>Flow-match Euler discrete scheduler for SD3 and Flux. Uses velocity prediction with a shifted sigma schedule. Matches HuggingFace diffusers FlowMatchEulerDiscreteScheduler.</summary>
public sealed class FlowMatchEulerDiscreteScheduler : IScheduler
{
    private readonly float _shift;
    private readonly float? _shiftTerminal;
    private readonly bool _dynamicShift;
    // diffusers' shift_terminal as the float64 it is configured in; the static path keeps the float.
    private readonly double? _dynamicShiftTerminal;
    private float[] _sigmas;
    private float[] _timesteps;
    private int _numInferenceSteps;

    /// <summary>True when the schedule was set with <see cref="SetSigmas"/> rather than derived from a step count.</summary>
    public bool HasExplicitSigmas { get; private set; }

    /// <inheritdoc/>
    public string Name => "flow_match_euler";

    /// <inheritdoc/>
    public int NumInferenceSteps => _numInferenceSteps;

    /// <summary>The computed timestep schedule (sigma values scaled to 0-1000 range).</summary>
    public ReadOnlySpan<float> Timesteps => _timesteps;

    /// <summary>Returns the initial noise scale factor (sigma[0] for flow matching).</summary>
    public float InitialNoiseSigma => _sigmas.Length > 0 ? _sigmas[0] : 1.0f;

    /// <summary>The schedule shift <c>s</c> in <c>σ = s·t/(1 + (s − 1)·t)</c>.</summary>
    public float Shift => _shift;

    /// <summary>Flow-match schedulers do not scale model input. Always returns 1.0.</summary>
    public float ScaleModelInput(int stepIndex) => 1.0f;

    /// <summary>Creates a flow-match Euler scheduler with the specified shift value.</summary>
    /// <param name="shift">Schedule shift parameter. 3.0 for SD3 Medium, dynamic for Flux.</param>
    /// <param name="shiftTerminal">Optional terminal sigma to stretch the schedule's last non-zero step to
    /// (diffusers <c>shift_terminal</c>). Qwen-Image sets 0.02; Flux/SD3 leave it null (no stretch).</param>
    public FlowMatchEulerDiscreteScheduler(float shift = 3.0f, float? shiftTerminal = null)
    {
        _shift = shift;
        _shiftTerminal = shiftTerminal;
        _sigmas = Array.Empty<float>();
        _timesteps = Array.Empty<float>();
    }

    // Set only by FromMuTrainingGrid: the exact mu and the training-timestep count of diffusers' step-count path.
    private readonly double? _trainingGridMu;
    private readonly int _trainingGridSteps;
    private readonly double _trainingGridSigmaMin;

    private FlowMatchEulerDiscreteScheduler(float shift, double? shiftTerminal, bool dynamicShift,
        double? trainingGridMu = null, int trainingGridSteps = 1000, double trainingGridSigmaMin = 0.0)
        : this(shift, (float?)shiftTerminal)
    {
        _dynamicShift = dynamicShift;
        _dynamicShiftTerminal = shiftTerminal;
        _trainingGridMu = trainingGridMu;
        _trainingGridSteps = trainingGridSteps;
        _trainingGridSigmaMin = trainingGridSigmaMin;
    }

    /// <summary>diffusers' dynamic shifting on the step-count path: <c>set_timesteps(n, mu=mu)</c> with no explicit sigmas, after
    /// the pipeline sets <c>sigma_min</c>. The grid is <c>linspace(numTrainTimesteps·1, numTrainTimesteps·sigmaMin, n) /
    /// numTrainTimesteps</c>, then <c>exp(mu) / (exp(mu) + (1/t − 1))</c>, then a terminal 0. Ming-Image uses <paramref name="sigmaMin"/>
    /// = 0 (upstream <c>pipeline.py:538</c>), so the last denoise sigma is exactly 0. <see cref="FromMu"/> keeps its own grid
    /// (<c>linspace(1, 1/n)</c>) for the families that depend on it. Computed in float64 and rounded once to float32.</summary>
    /// <param name="sigmaMin">diffusers' <c>sigma_min</c>, in sigma units. 0 is Ming-Image's value.</param>
    /// <exception cref="ArgumentOutOfRangeException"><c>exp(mu)</c> is not a positive finite number, <paramref name="numTrainTimesteps"/>
    /// is below 2, or <paramref name="sigmaMin"/> is outside [0, 1).</exception>
    public static FlowMatchEulerDiscreteScheduler FromMuTrainingGrid(double mu, int numTrainTimesteps = 1000, double sigmaMin = 0.0)
    {
        if (!(sigmaMin >= 0.0 && sigmaMin < 1.0))
            throw new ArgumentOutOfRangeException(nameof(sigmaMin), sigmaMin, "sigma_min must be in [0, 1).");
        double expMu = Math.Exp(mu);
        if (!double.IsFinite(expMu) || expMu <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(mu), mu, $"Dynamic shift resolved to {expMu}; exp(mu) must be a positive finite number.");
        if (numTrainTimesteps < 2)
            throw new ArgumentOutOfRangeException(nameof(numTrainTimesteps), numTrainTimesteps, "The training grid needs at least two timesteps.");
        return new FlowMatchEulerDiscreteScheduler((float)expMu, null, dynamicShift: true, trainingGridMu: mu,
            trainingGridSteps: numTrainTimesteps, trainingGridSigmaMin: sigmaMin);
    }

    /// <summary>diffusers' dynamic shifting for a pipeline that passes <c>sigmas = np.linspace(1, 1/N, N)</c> and
    /// <paramref name="mu"/> to <c>set_timesteps</c>: sigmas and timesteps bit-equal to diffusers' float32 results.</summary>
    /// <param name="mu">The exponential time shift, as the float64 the reference pipeline computes
    /// (<see cref="DynamicShiftMu"/>, <see cref="EmpiricalMu"/>); the static shift it stands for is <c>exp(mu)</c>.</param>
    /// <param name="shiftTerminal">diffusers' <c>shift_terminal</c> as the config's float64 (Qwen-Image: 0.02); null for no
    /// stretch.</param>
    /// <exception cref="ArgumentOutOfRangeException"><c>exp(mu)</c> is not a positive finite float.</exception>
    public static FlowMatchEulerDiscreteScheduler FromMu(double mu, double? shiftTerminal = null)
    {
        float shift = (float)Math.Exp(mu);
        if (!float.IsFinite(shift) || shift <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(mu), mu, $"Dynamic shift resolved to {shift}; exp(mu) must be a positive finite float.");
        }
        return new FlowMatchEulerDiscreteScheduler(shift, shiftTerminal, dynamicShift: true);
    }

    /// <summary>This scheduler with <paramref name="shift"/> as a static shift in place of its own (static or dynamic),
    /// keeping its shift terminal; this same instance when <paramref name="shift"/> is null. Call before
    /// <see cref="SetTimesteps"/>.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="shift"/> is not a positive finite number.</exception>
    public FlowMatchEulerDiscreteScheduler WithShift(float? shift)
    {
        if (shift is not float s)
        {
            return this;
        }
        if (!float.IsFinite(s) || s <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(shift), s, "Sigma shift must be a positive finite number.");
        }
        return new FlowMatchEulerDiscreteScheduler(s, _shiftTerminal);
    }

    /// <summary>Configures the scheduler for the given number of inference steps.</summary>
    public void SetTimesteps(int numInferenceSteps)
    {
        _numInferenceSteps = numInferenceSteps;
        HasExplicitSigmas = false;
        _sigmas = SigmasFor(numInferenceSteps);
        _timesteps = new float[numInferenceSteps];
        for (int i = 0; i < numInferenceSteps; i++)
        {
            _timesteps[i] = _sigmas[i] * 1000.0f;
        }
    }

    /// <summary>Configures the scheduler with an explicit sigma schedule instead of one derived from a step count.
    /// The sigmas are used as given and a terminal 0 is appended, as diffusers does for a <c>sigmas</c> argument. The
    /// step count is the number of sigmas. Used by step-distilled checkpoints that ship a fixed schedule.</summary>
    /// <param name="sigmas">Descending sigmas for the denoise steps, excluding the terminal 0.</param>
    public void SetSigmas(ReadOnlySpan<float> sigmas)
    {
        if (sigmas.IsEmpty)
        {
            throw new ArgumentException("An explicit sigma schedule needs at least one sigma.", nameof(sigmas));
        }
        for (int i = 0; i < sigmas.Length; i++)
        {
            if (!(sigmas[i] > 0f) || (i > 0 && sigmas[i] >= sigmas[i - 1]))
            {
                throw new ArgumentException($"Explicit sigmas must be positive and strictly descending; sigma {i} is {sigmas[i]}.", nameof(sigmas));
            }
        }
        _numInferenceSteps = sigmas.Length;
        HasExplicitSigmas = true;
        _sigmas = new float[sigmas.Length + 1];
        sigmas.CopyTo(_sigmas);
        _sigmas[sigmas.Length] = 0.0f;
        _timesteps = new float[sigmas.Length];
        for (int i = 0; i < sigmas.Length; i++)
        {
            _timesteps[i] = _sigmas[i] * 1000.0f;
        }
    }

    /// <summary>The sigma array <see cref="SetTimesteps"/> would build for <paramref name="numInferenceSteps"/>, without
    /// changing this scheduler.</summary>
    public float[] SigmasFor(int numInferenceSteps)
    {
        if (_dynamicShift)
        {
            return DynamicShiftSigmas(numInferenceSteps);
        }
        // Compute sigma schedule: linearly spaced from 1.0 to 0.0 (N+1 points, includes terminal 0)
        // Then apply shift: sigma = shift * t / (1 + (shift - 1) * t)
        float[] sigmas = new float[numInferenceSteps + 1];
        for (int i = 0; i <= numInferenceSteps; i++)
        {
            float t = 1.0f - (float)i / numInferenceSteps;
            float sigma = _shift * t / (1.0f + (_shift - 1.0f) * t);
            sigmas[i] = sigma;
        }

        // Optional terminal stretch (diffusers stretch_shift_to_terminal): rescale the non-zero sigmas so the
        // last one lands exactly on shiftTerminal, keeping sigma[0]≈1. Index N stays the appended terminal 0.
        // one_minus_z = 1 - sigma; scale = one_minus_z[last] / (1 - shiftTerminal); sigma = 1 - one_minus_z/scale.
        if (_shiftTerminal is float terminal && numInferenceSteps > 0)
        {
            float oneMinusLast = 1.0f - sigmas[numInferenceSteps - 1];
            float scale = oneMinusLast / (1.0f - terminal);
            for (int i = 0; i < numInferenceSteps; i++)
            {
                sigmas[i] = 1.0f - (1.0f - sigmas[i]) / scale;
            }
        }
        return sigmas;
    }

    /// <summary>diffusers' arithmetic for explicit sigmas under dynamic shifting. The grid is a float64 <c>np.linspace</c>
    /// cast to float32, and every later operation is float32 in numpy's order, so the order here is load-bearing.</summary>
    private float[] DynamicShiftSigmas(int numInferenceSteps)
    {
        if (_trainingGridMu is double trainingMu)
        {
            return TrainingGridSigmas(trainingMu, numInferenceSteps, _trainingGridSteps, _trainingGridSigmaMin);
        }
        float[] sigmas = new float[numInferenceSteps + 1];
        double stop = 1.0 / numInferenceSteps;
        double step = numInferenceSteps > 1 ? (stop - 1.0) / (numInferenceSteps - 1) : 0.0;
        for (int i = 0; i < numInferenceSteps; i++)
        {
            // np.linspace writes its last point as the stop value itself.
            float t = (float)(i > 0 && i == numInferenceSteps - 1 ? stop : i * step + 1.0);
            float inverse = 1.0f / t;
            float denominator = _shift + (inverse - 1.0f);
            sigmas[i] = _shift / denominator;
        }
        if (_dynamicShiftTerminal is double terminal && numInferenceSteps > 0)
        {
            float oneMinusLast = 1.0f - sigmas[numInferenceSteps - 1];
            float scale = oneMinusLast / (float)(1.0 - terminal);
            for (int i = 0; i < numInferenceSteps; i++)
            {
                float oneMinus = 1.0f - sigmas[i];
                sigmas[i] = 1.0f - oneMinus / scale;
            }
        }
        return sigmas;
    }

    /// <summary>diffusers' step-count path under dynamic shifting (see <see cref="FromMuTrainingGrid"/>): numpy's
    /// <c>linspace</c> from the training maximum down to <c>sigmaMin</c>, last point written as its stop value, then the time
    /// shift in float64. When the stop is 0 the shift of 0 is exactly 0 (not a division by zero).</summary>
    private static float[] TrainingGridSigmas(double mu, int numInferenceSteps, int numTrainTimesteps, double sigmaMin)
    {
        double expMu = Math.Exp(mu);
        float[] sigmas = new float[numInferenceSteps + 1];
        double start = numTrainTimesteps, stop = sigmaMin * numTrainTimesteps;
        double step = numInferenceSteps > 1 ? (stop - start) / (numInferenceSteps - 1) : 0.0;
        for (int i = 0; i < numInferenceSteps; i++)
        {
            double timestep = i > 0 && i == numInferenceSteps - 1 ? stop : i * step + start;
            double t = timestep / numTrainTimesteps;
            sigmas[i] = t == 0.0 ? 0f : (float)(expMu / (expMu + (1.0 / t - 1.0)));
        }
        return sigmas;
    }

    /// <summary>The flow-match Euler step size for a step: <c>dt = sigma_next - sigma</c> (negative). Lets callers run
    /// the step <c>x_next = x + v·dt</c> on-device (Scale+Add) instead of the host <see cref="Step"/> loop, keeping the
    /// latent GPU-resident across the sampling loop.</summary>
    public float Dt(int stepIndex) => _sigmas[stepIndex + 1] - _sigmas[stepIndex];

    /// <summary>Exact schedule sigma at an inference-step boundary, including the terminal index
    /// <c>NumInferenceSteps</c> whose value is zero. Pipeline glue uses this instead of round-tripping
    /// <see cref="Timesteps"/> through the public 0-1000 conditioning scale.
    /// <para>Public rather than internal since 2026-08-20: the sampler seam's on-schedule timestep check
    /// (<c>sigma == SigmaAt(stepIndex)</c>, which keeps a converted pipeline bit-identical on the default path) is
    /// needed by pipelines in <c>HartsyInference.Video</c>, and this assembly grants <c>InternalsVisibleTo</c> only
    /// to its own test projects.</para></summary>
    public float SigmaAt(int stepIndex)
    {
        if ((uint)stepIndex >= (uint)_sigmas.Length)
            throw new ArgumentOutOfRangeException(nameof(stepIndex), stepIndex,
                $"Sigma index must be in [0,{_sigmas.Length - 1}].");
        return _sigmas[stepIndex];
    }

    /// <summary>The full sigma array (length <c>steps + 1</c>, descending, terminal zero) — what
    /// <c>Sampling.SigmaSchedule</c> re-spaces and what an <c>ISampler</c> integrates over. A copy, so a sampler
    /// holding it cannot perturb the scheduler's own state.
    /// <para>Note that a flow-match family's conditioning timestep IS its sigma (the public <see cref="Timesteps"/>
    /// scale is just <c>sigma x 1000</c>), so a pipeline's predictor can map sigma to its timestep directly instead of
    /// indexing a table — which is what lets second-order samplers evaluate at intermediate sigmas here.</para></summary>
    public float[] Sigmas() => (float[])_sigmas.Clone();

    /// <summary>Performs one flow-match Euler step: x_next = x + model_output * (sigma_next - sigma).</summary>
    public unsafe void Step(Tensor output, Tensor modelOutput, Tensor sample, int stepIndex)
    {
        float sigma = _sigmas[stepIndex];
        float sigmaNext = _sigmas[stepIndex + 1];
        float dt = sigmaNext - sigma; // negative (sigma decreases)

        float* modelPtr = (float*)modelOutput.DataPointer;
        float* samplePtr = (float*)sample.DataPointer;
        float* outPtr = (float*)output.DataPointer;
        int count = (int)sample.ElementCount;

        for (int i = 0; i < count; i++)
        {
            outPtr[i] = samplePtr[i] + modelPtr[i] * dt;
        }
    }

    /// <summary>Adds noise to a clean sample for img2img: noisy = (1 - sigma) * sample + sigma * noise.</summary>
    public void AddNoise(Tensor output, Tensor sample, Tensor noise, int stepIndex) =>
        AddNoiseAtSigma(output, sample, noise, _sigmas[stepIndex]);

    /// <summary>Flow-matching forward noising at an explicit <paramref name="sigma"/>:
    /// <c>(1 − sigma)·sample + sigma·noise</c>. For a level off this scheduler's grid, such as a sampler's re-spaced
    /// schedule.</summary>
    public static unsafe void AddNoiseAtSigma(Tensor output, Tensor sample, Tensor noise, float sigma)
    {
        float oneMinusSigma = 1.0f - sigma;

        float* samplePtr = (float*)sample.DataPointer;
        float* noisePtr = (float*)noise.DataPointer;
        float* outPtr = (float*)output.DataPointer;
        int count = (int)sample.ElementCount;

        for (int i = 0; i < count; i++)
        {
            outPtr[i] = oneMinusSigma * samplePtr[i] + sigma * noisePtr[i];
        }
    }

    /// <summary>diffusers' <c>calculate_shift</c>: the mu of a dynamic-shifting scheduler config, linear in the image token
    /// count, in the float64 the reference computes. Pass it to <see cref="FromMu"/>.</summary>
    public static double DynamicShiftMu(int imageSeqLen, int baseSeqLen = 256, int maxSeqLen = 4096, double baseShift = 0.5,
        double maxShift = 1.15)
    {
        double m = (maxShift - baseShift) / (maxSeqLen - baseSeqLen);
        double b = baseShift - m * baseSeqLen;
        return imageSeqLen * m + b;
    }

    /// <summary>The step-count-dependent mu of BFL's FLUX.2 schedule (<c>compute_empirical_mu</c>; Lens and Iris-Z use it):
    /// piecewise linear in the image token count up to 4300 tokens, one line above, in the float64 the reference computes.
    /// Pass it to <see cref="FromMu"/>.</summary>
    public static double EmpiricalMu(int imageSeqLen, int numSteps)
    {
        const double a1 = 8.73809524e-05, b1 = 1.89833333;
        const double a2 = 0.00016927, b2 = 0.45666666;
        if (imageSeqLen > 4300)
            return a2 * imageSeqLen + b2;

        double m200 = a2 * imageSeqLen + b2;
        double m10 = a1 * imageSeqLen + b1;
        double a = (m200 - m10) / 190.0;
        double b = m200 - 200.0 * a;
        return a * numSteps + b;
    }
}
