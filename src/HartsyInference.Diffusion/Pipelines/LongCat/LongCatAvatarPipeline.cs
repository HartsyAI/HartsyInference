using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Requests;

namespace HartsyInference.Diffusion.Pipelines.LongCat;

/// <summary>The avatar's conditioning modes: <c>At2v</c> (audio to video, no conditioning frames), <c>Ai2v</c> (one image frame first), and
/// <c>Avc</c> (continuation: conditioning frames, one of them the reference latent at <see cref="LongCatAvatarRun.RefImgIndex"/>).</summary>
public enum LongCatAvatarMode { At2v, Ai2v, Avc }

/// <summary>One avatar denoising run. <see cref="Frames"/> counts every latent frame the DiT sees, the conditioning frames (and, for avc, the
/// reference frame) included. <see cref="AudioTokens"/> holds the audio tokens of every one of those frames,
/// <c>[Frames·contextTokens, outputDim]</c> (see <see cref="LongCatTransformer.ProjectAudio"/>). <see cref="UnconditionalAudioTokens"/> is the
/// projection of zero raw audio with the same shape; it is required when either guidance scale is above 1.
/// <see cref="Kind"/> picks the reference's sigma path, and the scheduler's static <see cref="Shift"/> applies to it (the shipped 1.6 scheduler
/// config has shift 7). <see cref="UseKvCache"/> applies only to <see cref="LongCatAvatarMode.Avc"/>; at2v and ai2v ignore it.
/// <see cref="Speakers"/> turns on the multi-speaker path (ai2v and avc only): both audio arrays then hold every track of each frame,
/// <c>[Frames·tracks·contextTokens, outputDim]</c>, and every guidance pass reads the same masks.</summary>
public sealed record LongCatAvatarRun(
    int Channels, int Frames, int Height, int Width, float[] Noise,
    LongCatPrompt Positive, LongCatPrompt Negative, float[] AudioTokens, float[]? UnconditionalAudioTokens,
    int Steps, LongCatAvatarSchedule.Kind Kind, float Shift,
    float TextGuidance, float AudioGuidance,
    LongCatAvatarMode Mode, int NumCondLatents = 0, float[]? CondLatents = null,
    int RefImgIndex = 10, bool UseKvCache = true, Action<GenerationProgress>? OnProgress = null, CancellationToken Cancel = default,
    AdjunctGate? LoraGate = null, bool OffloadKv = false, LongCatAvatarLoraSchedule? LoraMix = null, LongCatSpeakers? Speakers = null);

/// <summary>The 1.6 two-LoRA schedule (the upstream <c>enable_lora_mix</c>): for steps below <see cref="MixSteps"/> the DMD LoRA runs at
/// <see cref="Alpha"/> and the OPSD LoRA at <c>1 − Alpha</c>; from then on the OPSD LoRA runs alone at 1. The gates are switched per step.</summary>
public sealed class LongCatAvatarLoraSchedule
{
    /// <summary>Checks the inputs the way <see cref="LongCatLoraMix"/> does: two distinct gates, a finite Alpha in [0, 1] and a non-negative MixSteps.</summary>
    public LongCatAvatarLoraSchedule(AdjunctGate Dmd, AdjunctGate Opsd, float Alpha, int MixSteps)
    {
        ArgumentNullException.ThrowIfNull(Dmd);
        ArgumentNullException.ThrowIfNull(Opsd);
        if (ReferenceEquals(Dmd, Opsd))
            throw new ArgumentException("The DMD and OPSD gates must be distinct.", nameof(Opsd));
        if (!float.IsFinite(Alpha) || Alpha < 0f || Alpha > 1f)
            throw new ArgumentOutOfRangeException(nameof(Alpha), Alpha, "The mix alpha must be finite and in [0, 1].");
        ArgumentOutOfRangeException.ThrowIfNegative(MixSteps);
        this.Dmd = Dmd;
        this.Opsd = Opsd;
        this.Alpha = Alpha;
        this.MixSteps = MixSteps;
    }

    /// <summary>The DMD gate (loraA).</summary>
    public AdjunctGate Dmd { get; }

    /// <summary>The OPSD gate (loraB).</summary>
    public AdjunctGate Opsd { get; }

    /// <summary>The DMD weight during the mixed steps; the OPSD weight is 1 − Alpha.</summary>
    public float Alpha { get; }

    /// <summary>Steps (0-based) that run the mixed pair; later steps run OPSD alone.</summary>
    public int MixSteps { get; }

    /// <summary>The multipliers of the two LoRAs at a step: DMD, then OPSD. Before <see cref="MixSteps"/> both run (DMD at Alpha, OPSD at
    /// 1 − Alpha), so unlike <see cref="LongCatLoraMix"/> the two gates are live together on those steps.</summary>
    public (float Dmd, float Opsd) ScalesAt(int step)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(step);
        if (step < MixSteps)
            return (Alpha, 1f - Alpha);
        return (0f, 1f);
    }

    /// <summary>Enables the DMD gate at this step's scale until the scope is disposed; null when its scale is zero.</summary>
    public IDisposable? EnterDmd(int step) => Enter(Dmd, ScalesAt(step).Dmd, "DMD");

    /// <summary>Enables the OPSD gate at this step's scale until the scope is disposed; null when its scale is zero.</summary>
    public IDisposable? EnterOpsd(int step) => Enter(Opsd, ScalesAt(step).Opsd, "OPSD");

    /// <summary>Refuses to enable a gate that is still on from an earlier step, which means that step's scope was never disposed.</summary>
    private static IDisposable? Enter(AdjunctGate gate, float scale, string name)
    {
        if (scale <= 0f)
            return null;
        if (gate.Enabled)
            throw new InvalidOperationException($"The {name} LoRA gate is already enabled; a scope from an earlier step was not disposed.");
        return gate.Enable(scale);
    }
}

/// <summary>The sigmas (shifted, with the terminal zero), the timesteps (sigma·1000), and the final latents.</summary>
public sealed record LongCatAvatarResult(float[] Latents, float[] Sigmas, float[] Timesteps);

/// <summary>The avatar denoising loop (<c>generate_at2v</c>, <c>generate_ai2v</c> and <c>generate_avc</c> in
/// <c>pipeline_longcat_video_avatar.py</c> @ 58eb336), for one segment in latent space. The guidance is the reference's three-pass
/// form: <c>uncond + text·(cond − uncondText) + audio·(uncondText − uncond)</c>, where <c>cond</c> is the positive prompt with the audio,
/// <c>uncondText</c> the negative prompt with the audio, and <c>uncond</c> the negative prompt with zero audio. When both scales are 1 (the
/// distilled 1.5 path) one pass suffices. With the cache, the conditioning frames go through the cache pass once and each step runs only the
/// noisy frames. Without it, every step runs all frames with the conditioning frames' timesteps at zero. Either way the conditioning frames are
/// never stepped.</summary>
public sealed class LongCatAvatarPipeline
{
    private readonly IBackend _backend;
    private readonly LongCatTransformer _dit;
    // Counts the denoise calls that dumped their steps, so a chain's segments do not overwrite each other's files.
    private int _dumpedCalls;
    private int _denoiseCalls;

    /// <summary>Creates the pipeline over a loaded avatar transformer.</summary>
    public LongCatAvatarPipeline(IBackend backend, LongCatTransformer dit)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(dit);
        _backend = backend;
        _dit = dit;
    }

    /// <summary>Runs the denoising loop of one segment.</summary>
    public LongCatAvatarResult Denoise(LongCatAvatarRun run)
    {
        ArgumentNullException.ThrowIfNull(run);
        // The distilled schedule is valid only with its LoRA live: on bare weights the 8-step path is not the distilled model.
        if (run.Kind == LongCatAvatarSchedule.Kind.Distill8 && run.LoraGate is null && run.LoraMix is null)
            throw new InvalidOperationException("The 8-step distilled schedule needs its DMD LoRA gate; refusing to run the bare base at 8 steps.");
        Validate(run);
        run.Cancel.ThrowIfCancellationRequested();
        // The gate stays on for every step of this run; the stacked LoRA's strength (0.8) is its own, so the gate scale is 1.
        // A mixed schedule switches its two gates per step below; a single gate stays on for the whole run.
        using IDisposable? loraScope = run.LoraMix is null ? run.LoraGate?.Enable(1f) : null;
        using LongCatRunTensors tensors = new(_dit.Config.CaptionChannels, _dit.Config.AudioOutputDim);
        int channels = run.Channels, frames = run.Frames, hw = run.Height * run.Width;
        int cond = run.Mode == LongCatAvatarMode.At2v ? 0 : run.NumCondLatents;
        int noisy = frames - cond;
        // The KV cache is built once, before the loop: a mixed LoRA schedule changes the cond keys and values between steps, so it runs without one (upstream).
        bool useCache = run.Mode == LongCatAvatarMode.Avc && run.UseKvCache && cond > 0 && run.LoraMix is null;
        bool guided = run.TextGuidance > 1f || run.AudioGuidance > 1f;

        // The reference's sigma path, then the scheduler's static shift, then the terminal zero.
        float[] sigmas = Shifted(LongCatAvatarSchedule.Sigmas(run.Steps, run.Kind), run.Shift);
        float[] timesteps = new float[run.Steps];
        for (int i = 0; i < run.Steps; i++)
            timesteps[i] = sigmas[i] * LongCatAvatarSchedule.NumTimesteps;
        float[] sigmasWithZero = [.. sigmas, 0f];

        LongCatConditioning conditioning = run.Mode switch
        {
            LongCatAvatarMode.At2v => new LongCatConditioning(),
            LongCatAvatarMode.Ai2v => new LongCatConditioning(NumCondLatents: 1),
            _ => LongCatConditioning.Avatar(cond, run.RefImgIndex),
        };

        // The audio each pass reads is fixed for the whole run: copy it once, not per step.
        int audioFrom = useCache ? cond : 0, audioCount = useCache ? noisy : frames;
        float[] audioCond = AudioRows(run, run.AudioTokens, audioFrom, audioCount);
        float[]? audioUncond = guided ? AudioRows(run, run.UnconditionalAudioTokens!, audioFrom, audioCount) : null;

        // The conditioning frames are fixed for the run; the noisy frames are the scheduler state. Both live on the device, per channel, so a step
        // never round-trips the latents through the host. The noisy state has the velocity's own layout, [channels·noisy, hw].
        using Tensor? condState = cond > 0 ? LongCatFrameOps.FromHost(run.CondLatents!, new TensorShape(channels * cond, hw)) : null;
        Tensor state = LongCatFrameOps.FromHost(LongCatFrameOps.SteppedFrames(run.Noise, channels, frames, hw, cond), new TensorShape(channels * noisy, hw));

        LongCatKvCache? cache = null;
        Tensor? condClip = null;
        Action<int>? stage = _dit.BeforeBlockForward;
        try
        {
            // Both the cache build and every guidance pass stage a block here. A single streamed step can take minutes.
            if (run.Cancel.CanBeCanceled)
            {
                _dit.BeforeBlockForward = index =>
                {
                    run.Cancel.ThrowIfCancellationRequested();
                    stage?.Invoke(index);
                    run.Cancel.ThrowIfCancellationRequested();
                };
            }
            if (useCache)
            {
                condClip = LongCatFrameOps.Reshape(_backend, condState!, new TensorShape([1, channels, cond, run.Height, run.Width]));
                cache = _dit.BuildKvCache(_backend, condClip, conditioning, offload: run.OffloadKv);
            }

            string? dumpDirectory = EngineKnobs.LongCatStepDump.Value;
            LongCatStepDump? dump = string.IsNullOrEmpty(dumpDirectory) ? null : new LongCatStepDump(dumpDirectory, _dumpedCalls++);
            // Diagnostics only: the DiT's probe tensors of the first denoise step of the first call (diagnostics.longcatProbeDump).
            int callIndex = _denoiseCalls++;
            string? probeDirectory = EngineKnobs.LongCatProbeDump.Value;
            LongCatProbeDump? probes = callIndex == 0 && !string.IsNullOrEmpty(probeDirectory)
                ? new LongCatProbeDump(probeDirectory, callIndex, LongCatProbeDump.ParseBlocks(EngineKnobs.LongCatProbeBlocks.Value))
                : null;
            long started = System.Diagnostics.Stopwatch.GetTimestamp();
            for (int i = 0; i < run.Steps; i++)
            {
                run.Cancel.ThrowIfCancellationRequested();
                float t = timesteps[i], dt = sigmasWithZero[i + 1] - sigmasWithZero[i];
                // The mixed schedule: the step's DMD and OPSD multipliers; a zero multiplier leaves its gate off (no scope), as upstream does.
                using IDisposable? dmdScope = run.LoraMix?.EnterDmd(i);
                using IDisposable? opsdScope = run.LoraMix?.EnterOpsd(i);
                using Tensor velocity = i == 0 && probes is not null
                    ? ProbedVelocity(probes, run, cache, state, condState, channels, frames, hw, cond, conditioning, t, guided, audioCond, audioUncond, tensors)
                    : Velocity(run, cache, state, condState, channels, frames, hw, cond, conditioning, t, guided, audioCond, audioUncond, tensors);

                run.Cancel.ThrowIfCancellationRequested();
                // The reference negates the model output for its scheduler and steps the noisy frames only: state += dt · (−velocity).
                using Tensor step = new(state.Shape, DType.F32);
                _backend.Scale(step, velocity, -dt);
                Tensor next = new(state.Shape, DType.F32);
                try
                {
                    _backend.Add(next, state, step);
                }
                catch
                {
                    next.Dispose();
                    throw;
                }
                state.Dispose();
                state = next;
                dump?.Write(i, t, velocity, state, run.CondLatents, channels, frames, cond, run.Height, run.Width);
                run.OnProgress?.Invoke(new GenerationProgress(i + 1, run.Steps, System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds));
            }

            float[] latents = LongCatFrameOps.JoinFrames(run.CondLatents, state.AsReadOnlySpan<float>().ToArray(), channels, frames, hw, cond);
            return new LongCatAvatarResult(latents, sigmasWithZero, timesteps);
        }
        finally
        {
            _dit.BeforeBlockForward = stage;
            cache?.Dispose();
            condClip?.Dispose();
            state.Dispose();
        }
    }

    /// <summary>One denoise velocity with the DiT's probe installed for its duration (diagnostics only).</summary>
    private Tensor ProbedVelocity(LongCatProbeDump probes, LongCatAvatarRun run, LongCatKvCache? cache, Tensor state, Tensor? condState, int channels,
        int frames, int hw, int cond, LongCatConditioning conditioning, float t, bool guided, float[] audioCond, float[]? audioUncond, LongCatRunTensors tensors)
    {
        _dit.Probe = probes.Record;
        try
        {
            return Velocity(run, cache, state, condState, channels, frames, hw, cond, conditioning, t, guided, audioCond, audioUncond, tensors);
        }
        finally
        {
            _dit.Probe = null;
        }
    }

    /// <summary>The velocity of the noisy frames, <c>[channels·noisy, hw]</c>, on the device: with the cache the noisy frames only, without it the
    /// whole clip and the noisy rows taken from the result.</summary>
    private Tensor Velocity(LongCatAvatarRun run, LongCatKvCache? cache, Tensor state, Tensor? condState, int channels, int frames, int hw, int cond,
        LongCatConditioning conditioning, float t, bool guided, float[] audioCond, float[]? audioUncond, LongCatRunTensors tensors)
    {
        int noisy = frames - cond;
        bool cached = cache is not null;
        int inputFrames = cached ? noisy : frames;
        float[] timesteps = cached ? [t] : conditioning.FrameTimesteps(t, frames);
        using Tensor input = cached
            ? LongCatFrameOps.Reshape(_backend, state, new TensorShape([1, channels, noisy, run.Height, run.Width]))
            : LongCatFrameOps.ModelInput(_backend, state, condState, channels, cond, noisy, hw, new TensorShape([1, channels, frames, run.Height, run.Width]));
        return Guided(run, guided, (promptIsPositive, audioOn) =>
        {
            using Tensor output = Predict(run, input, inputFrames, promptIsPositive ? run.Positive : run.Negative, audioOn ? audioCond : audioUncond!,
                timesteps, conditioning, cache, tensors);
            if (cached)
                return LongCatFrameOps.Reshape(_backend, output, new TensorShape(channels * noisy, hw));
            using Tensor flat = LongCatFrameOps.Reshape(_backend, output, new TensorShape(channels * frames, hw));
            return LongCatFrameOps.Rows(_backend, flat, channels, frames, cond, noisy, hw);
        });
    }

    /// <summary>The three-pass guidance, or one pass when unguided, on the device: uncond + text·(cond − uncondText) + audio·(uncondText − uncond).
    /// <paramref name="pass"/> takes (positive prompt, audio on) and returns an owned velocity.</summary>
    private Tensor Guided(LongCatAvatarRun run, bool guided, Func<bool, bool, Tensor> pass)
    {
        if (!guided)
            return pass(true, true);
        Tensor? cond = null, uncondText = null, uncond = null;
        try
        {
            cond = pass(true, true);
            uncondText = pass(false, true);
            uncond = pass(false, false);
            using Tensor textDelta = Difference(cond, uncondText);
            using Tensor audioDelta = Difference(uncondText, uncond);
            using Tensor textTerm = new(textDelta.Shape, DType.F32);
            using Tensor audioTerm = new(audioDelta.Shape, DType.F32);
            _backend.Scale(textTerm, textDelta, run.TextGuidance);
            _backend.Scale(audioTerm, audioDelta, run.AudioGuidance);
            using Tensor withText = new(uncond.Shape, DType.F32);
            _backend.Add(withText, uncond, textTerm);
            Tensor result = new(uncond.Shape, DType.F32);
            try
            {
                _backend.Add(result, withText, audioTerm);
            }
            catch
            {
                result.Dispose();
                throw;
            }
            return result;
        }
        finally
        {
            cond?.Dispose();
            uncondText?.Dispose();
            uncond?.Dispose();
        }
    }

    /// <summary>a − b, computed as a + (−1)·b, which is the same float result.</summary>
    private Tensor Difference(Tensor a, Tensor b)
    {
        using Tensor negated = new(b.Shape, DType.F32);
        _backend.Scale(negated, b, -1f);
        Tensor difference = new(a.Shape, DType.F32);
        _backend.Add(difference, a, negated);
        return difference;
    }

    private Tensor Predict(LongCatAvatarRun run, Tensor input, int frames, LongCatPrompt prompt, float[] audio, float[] frameTimesteps,
        LongCatConditioning conditioning, LongCatKvCache? cache, LongCatRunTensors tensors)
    {
        Tensor text = tensors.Text(prompt);
        Tensor audioTokens = tensors.Audio(audio, frames * AudioTokensPerFrame(run));
        return cache is null
            ? _dit.Forward(_backend, input, text, frameTimesteps, in conditioning, prompt.ValidTokens, audioTokens, run.Speakers)
            : _dit.ForwardCached(_backend, input, text, frameTimesteps, in conditioning, cache, prompt.ValidTokens, audioTokens, run.Speakers);
    }

    /// <summary>Audio token rows of one latent frame: one track's context tokens, times the tracks of a multi-speaker run.</summary>
    private int AudioTokensPerFrame(LongCatAvatarRun run) => _dit.Config.AudioContextTokens * (run.Speakers?.Tracks ?? 1);

    /// <summary>The audio tokens of <paramref name="count"/> frames from <paramref name="from"/>, copied out of <paramref name="tokens"/>.</summary>
    private float[] AudioRows(LongCatAvatarRun run, float[] tokens, int from, int count)
    {
        int ctx = AudioTokensPerFrame(run), audioWidth = _dit.Config.AudioOutputDim;
        float[] result = new float[count * ctx * audioWidth];
        Array.Copy(tokens, from * ctx * audioWidth, result, 0, result.Length);
        return result;
    }

    private static float[] Shifted(float[] sigmas, float shift)
    {
        float[] result = new float[sigmas.Length];
        for (int i = 0; i < sigmas.Length; i++)
            result[i] = shift * sigmas[i] / (1f + (shift - 1f) * sigmas[i]);
        return result;
    }

    private void Validate(LongCatAvatarRun run)
    {
        if (run.Channels != _dit.Config.InChannels)
            throw new ArgumentException($"The run has {run.Channels} channels; the DiT takes {_dit.Config.InChannels}.", nameof(run));
        if (run.Frames < 1 || run.Height < 1 || run.Width < 1)
            throw new ArgumentOutOfRangeException(nameof(run), "Frames, height and width must be positive.");
        int hw = run.Height * run.Width;
        if (run.Noise.Length != run.Channels * run.Frames * hw)
            throw new ArgumentException($"The noise holds {run.Noise.Length} values; expected {run.Channels * run.Frames * hw}.", nameof(run));
        if (run.Steps < 1)
            throw new ArgumentOutOfRangeException(nameof(run), "The step count must be at least 1.");
        if (!float.IsFinite(run.Shift) || run.Shift <= 0f)
            throw new ArgumentOutOfRangeException(nameof(run), "The scheduler shift must be positive and finite.");
        // Below 1 the reference's guidance form is not what this loop computes (a scale under 1 would reduce the text or audio term), so refuse it.
        if (!float.IsFinite(run.TextGuidance) || run.TextGuidance < 1f || !float.IsFinite(run.AudioGuidance) || run.AudioGuidance < 1f)
            throw new ArgumentOutOfRangeException(nameof(run), "The guidance scales must be finite and at least 1 (1 means no guidance on that term).");
        if (run.Speakers is { } speakers)
        {
            if (run.Mode == LongCatAvatarMode.At2v)
                throw new ArgumentException("Multi-speaker runs only from an image or as a continuation, as the reference does.", nameof(run));
            (_, int patchHeight, int patchWidth) = _dit.Config.PatchSize;
            if (speakers.GridHeight != run.Height / patchHeight || speakers.GridWidth != run.Width / patchWidth)
                throw new ArgumentException($"The speaker masks are on a {speakers.GridHeight}×{speakers.GridWidth} token grid; the run's latent "
                    + $"gives {run.Height / patchHeight}×{run.Width / patchWidth}.", nameof(run));
        }
        int expectedAudio = run.Frames * AudioTokensPerFrame(run) * _dit.Config.AudioOutputDim;
        if (run.AudioTokens is null || run.AudioTokens.Length != expectedAudio)
            throw new ArgumentException($"The audio tokens hold {run.AudioTokens?.Length ?? 0} values; expected {expectedAudio}.", nameof(run));
        bool guided = run.TextGuidance > 1f || run.AudioGuidance > 1f;
        if (guided && (run.UnconditionalAudioTokens is null || run.UnconditionalAudioTokens.Length != expectedAudio))
            throw new ArgumentException("Guidance needs the unconditional audio tokens: the projection of zero audio, not zero tokens.", nameof(run));
        run.Positive.Validate(_dit.Config.CaptionChannels);
        run.Negative.Validate(_dit.Config.CaptionChannels);

        switch (run.Mode)
        {
            case LongCatAvatarMode.At2v:
                if (run.NumCondLatents != 0)
                    throw new ArgumentException("At2v has no conditioning frames.", nameof(run));
                break;
            case LongCatAvatarMode.Ai2v:
                if (run.NumCondLatents != 1)
                    throw new ArgumentException("Ai2v conditions on exactly one frame.", nameof(run));
                RequireCond(run, hw);
                break;
            default:
                if (run.NumCondLatents < 1 || run.NumCondLatents >= run.Frames)
                    throw new ArgumentException("Avc needs at least one conditioning frame and at least one noisy frame.", nameof(run));
                RequireCond(run, hw);
                break;
        }
    }

    private static void RequireCond(LongCatAvatarRun run, int hw)
    {
        if (run.CondLatents is null || run.CondLatents.Length != run.Channels * run.NumCondLatents * hw)
            throw new ArgumentException("The conditioning latents do not match the conditioning frame count.", nameof(run));
    }

    /// <summary>The long-video chain in latent space (the reference's segment loop in <c>run_demo_avatar_*</c>). Segment 0 is
    /// <paramref name="firstLatents"/> (its frames, no reference). Each later segment conditions on the reference latent (the first frame of
    /// segment 0, fixed) and the last <paramref name="contextFrames"/> frames of the previous segment, runs <c>generate_avc</c> with the reference
    /// index, drops the reference, and contributes its frames after the context. By default the context is the carried latent frames. With
    /// <paramref name="contextFromSegment"/> (the 1.5 path, use_vcond False in the reference) the context is whatever that function returns for the
    /// segment's latents: the reference re-encodes the segment's last decoded pixel frames, and that round trip is the VAE seam, supplied by the
    /// caller; it is called once per segment, in order, and its return for the last segment is unused. The chain is not compared with a reference
    /// chain run yet.</summary>
    /// <param name="denoiseSegment">Runs one segment's run and returns its latents. The caller can scope each run (for example its own streaming
    /// scope, so work between segments runs outside it). Null runs <c>Denoise</c> directly.</param>
    /// <param name="template">The per-segment run. Its <see cref="LongCatAvatarRun.Frames"/> is one segment's latent frames plus one for the
    /// reference slot (so a segment of N frames after the context needs Frames = N + 1). Its <see cref="LongCatAvatarRun.UnconditionalAudioTokens"/>
    /// is used for every later segment, so it must be sized for the template's Frames. Mode, conditioning, audio and noise are set per segment.</param>
    /// <param name="contextFrames">Latent frames of context carried between segments (the reference's 13 pixel frames are 4 latents).</param>
    /// <param name="firstLatents">Segment 0's latents, <c>[channels, template.Frames − 1, hw]</c>.</param>
    /// <param name="audioTokens">Each later segment's audio tokens, <c>[template.Frames·contextTokens, audioOutputDim]</c>.</param>
    /// <param name="noises">Each later segment's noise, <c>[channels, template.Frames, hw]</c>.</param>
    /// <returns>Segment 0 whole, then each later segment's new frames (context dropped), each <c>[channels, frames, hw]</c>.</returns>
    public IReadOnlyList<float[]> Chain(LongCatAvatarRun template, int contextFrames, float[] firstLatents, IReadOnlyList<float[]> audioTokens,
        IReadOnlyList<float[]> noises, Func<float[], bool, float[]>? contextFromSegment = null, Func<LongCatAvatarRun, float[]>? denoiseSegment = null)
    {
        ArgumentNullException.ThrowIfNull(template);
        ArgumentNullException.ThrowIfNull(firstLatents);
        ArgumentNullException.ThrowIfNull(audioTokens);
        ArgumentNullException.ThrowIfNull(noises);
        if (audioTokens.Count != noises.Count)
            throw new ArgumentException("Each later segment needs its audio tokens and its noise.", nameof(noises));
        int channels = template.Channels, hw = template.Height * template.Width, frames = template.Frames;
        int segmentFrames = frames - 1, noisy = segmentFrames - contextFrames;
        if (contextFrames < 1 || noisy < 1)
            throw new ArgumentOutOfRangeException(nameof(contextFrames), contextFrames, "The context must be shorter than a segment.");
        if (firstLatents.Length != channels * segmentFrames * hw)
            throw new ArgumentException($"The first segment holds {firstLatents.Length} values; expected {channels * segmentFrames * hw}.", nameof(firstLatents));

        // The reference latent is the first frame of segment 0 and stays fixed; the context is the last frames of the previous segment.
        float[] reference = FrameOf(firstLatents, channels, segmentFrames, hw, 0);

        // Each segment's latents go to contextFromSegment exactly once, in order, with last = true for the final segment (its return is unused).
        float[] NextContext(float[] segment, bool last)
        {
            if (contextFromSegment is null)
                return LastFrames(segment, channels, segmentFrames, hw, contextFrames);
            float[] next = contextFromSegment(segment, last);
            if (!last && next.Length != channels * contextFrames * hw)
                throw new InvalidOperationException($"The re-encoded context holds {next.Length} values; expected {channels * contextFrames * hw}.");
            return next;
        }

        float[] context = NextContext(firstLatents, last: noises.Count == 0);
        List<float[]> outputs = [firstLatents];
        for (int s = 0; s < noises.Count; s++)
        {
            LongCatAvatarRun run = template with
            {
                Mode = LongCatAvatarMode.Avc,
                NumCondLatents = contextFrames + 1,
                CondLatents = Concat(reference, context, channels, hw, contextFrames),
                AudioTokens = audioTokens[s],
                Noise = noises[s],
            };
            float[] full = denoiseSegment is null ? Denoise(run).Latents : denoiseSegment(run);
            // Drop the reference (frame 0 of the run): what remains is the context followed by this segment's frames.
            float[] withoutReference = RemoveFirstFrame(full, channels, frames, hw);
            outputs.Add(LastFrames(withoutReference, channels, segmentFrames, hw, noisy));
            context = NextContext(withoutReference, last: s == noises.Count - 1);
        }
        return outputs;
    }

    private static float[] FrameOf(float[] latent, int channels, int frames, int hw, int index)
    {
        float[] result = new float[channels * hw];
        for (int c = 0; c < channels; c++)
            latent.AsSpan((c * frames + index) * hw, hw).CopyTo(result.AsSpan(c * hw, hw));
        return result;
    }

    /// <summary>[reference, context] per channel, as one run's conditioning: <c>[channels, 1 + contextFrames, hw]</c>.</summary>
    private static float[] Concat(float[] reference, float[] context, int channels, int hw, int contextFrames)
    {
        float[] result = new float[channels * (1 + contextFrames) * hw];
        for (int c = 0; c < channels; c++)
        {
            int at = c * (1 + contextFrames) * hw;
            reference.AsSpan(c * hw, hw).CopyTo(result.AsSpan(at, hw));
            context.AsSpan(c * contextFrames * hw, contextFrames * hw).CopyTo(result.AsSpan(at + hw, contextFrames * hw));
        }
        return result;
    }

    /// <summary>A <c>[channels, frames, hw]</c> latent without its first frame: <c>[channels, frames − 1, hw]</c>.</summary>
    private static float[] RemoveFirstFrame(float[] latent, int channels, int frames, int hw)
    {
        float[] result = new float[channels * (frames - 1) * hw];
        for (int c = 0; c < channels; c++)
            latent.AsSpan((c * frames + 1) * hw, (frames - 1) * hw).CopyTo(result.AsSpan(c * (frames - 1) * hw, (frames - 1) * hw));
        return result;
    }

    /// <summary>The last <paramref name="count"/> frames of a <c>[channels, frames, hw]</c> latent, as <c>[channels, count, hw]</c>.</summary>
    private static float[] LastFrames(float[] latent, int channels, int frames, int hw, int count)
    {
        float[] result = new float[channels * count * hw];
        int k = 0;
        for (int c = 0; c < channels; c++)
            for (int f = frames - count; f < frames; f++)
                for (int e = 0; e < hw; e++, k++)
                    result[k] = latent[(c * frames + f) * hw + e];
        return result;
    }

    private static Tensor Frames(float[] latent, int channels, int frames, int hw, int from, int count, int height, int width)
    {
        Tensor tensor = new(new TensorShape([1, channels, count, height, width]), DType.F32);
        Span<float> destination = tensor.AsSpan<float>();
        for (int c = 0; c < channels; c++)
            for (int t = 0; t < count; t++)
                latent.AsSpan(((c * frames) + from + t) * hw, hw).CopyTo(destination.Slice(((c * count) + t) * hw, hw));
        return tensor;
    }
}
