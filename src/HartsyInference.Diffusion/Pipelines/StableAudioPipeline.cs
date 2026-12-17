using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Models;
using HartsyInference.Core.Pipelines;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>Stable Audio Open text-to-audio: T5-base prompt states and timing tokens, a <see cref="StableAudioDit"/> trajectory over the
/// whole trained window, an Oobleck decode, and a trim to the requested duration. <see cref="Generate"/> runs Open Small (rectified
/// flow, <see cref="StableAudioPingPongScheduler"/>, no guidance, up to about 11.9 s); <see cref="GenerateVPrediction"/> runs Open 1.0.
/// Both are compared with stable-audio-tools stage by stage on the released weights (PARITY_VERIFICATION.md).</summary>
public sealed unsafe class StableAudioPipeline : DiffusionPipelineBase
{
    private readonly StableAudioDit _dit;
    private readonly IAudioLatentDecoder _vae;
    private readonly StableAudioNumberEmbedder _timingConditioner;
    private readonly StableAudioNumberEmbedder? _startConditioner;
    private readonly StableAudioDitConfig _config;

    /// <param name="timingConditioner">The <c>seconds_total</c> conditioner.</param>
    /// <param name="startConditioner">The <c>seconds_start</c> conditioner; required by <see cref="GenerateVPrediction"/>
    /// (Open 1.0), absent on Open Small.</param>
    public StableAudioPipeline(IBackend backend, StableAudioDit dit, IAudioLatentDecoder vae,
        StableAudioNumberEmbedder timingConditioner, StableAudioDitConfig config, StableAudioNumberEmbedder? startConditioner = null)
        : base(backend)
    {
        _dit = dit ?? throw new ArgumentNullException(nameof(dit));
        _vae = vae ?? throw new ArgumentNullException(nameof(vae));
        _timingConditioner = timingConditioner ?? throw new ArgumentNullException(nameof(timingConditioner));
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _startConditioner = startConditioner;
    }

    /// <summary>Open Small: stereo audio from the prompt's T5-base states <c>[1, tokens, 768]</c>, real tokens only (at most
    /// <see cref="StableAudioDitConfig.PromptTokens"/>). Returns one array per channel at 44.1 kHz, trimmed to
    /// <paramref name="secondsTotal"/> (clamped to the trained window).</summary>
    public (float[] Left, float[] Right, int SampleRate, int Seed) Generate(
        Tensor textEmbeds, double secondsTotal,
        int? steps = null, int? seed = null, Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
        => Generate(textEmbeds, secondsTotal, onDecodePart: null, steps, seed, onProgress, cancel);

    /// <summary>As the overload without it, and <paramref name="onDecodePart"/> gets (done, total), a fraction, after each part of the VAE decode, which runs in
    /// parts of at most <see cref="IAudioLatentDecoder.DefaultPartFrames"/> latent frames and stops between parts when <paramref name="cancel"/> is set.</summary>
    public (float[] Left, float[] Right, int SampleRate, int Seed) Generate(
        Tensor textEmbeds, double secondsTotal, Action<int, int>? onDecodePart,
        int? steps = null, int? seed = null, Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
    {
        double maxDurationSeconds = _config.MaxLatentTokens * (double)_config.VaeDownsample / _config.SampleRate;
        double duration = Math.Clamp(secondsTotal, 0.0, maxDurationSeconds);
        if (duration != secondsTotal)
            Logs.Warning($"Stable Audio: requested {secondsTotal:0.00}s clamped to the trained window ({maxDurationSeconds:0.00}s).");
        int actualSeed = seed ?? SeedGenerator.RandomSeed();
        int inferSteps = steps ?? 8;
        Logs.Info($"Stable Audio: {duration:0.00}s ({_config.MaxLatentTokens} latent frames), {inferSteps} pingpong steps, seed={actualSeed}");

        using Tensor noise = SeedGenerator.CreateNoise(new TensorShape(1, _config.IoChannels, _config.MaxLatentTokens), actualSeed);
        using Tensor z = DenoisePingPong(noise, textEmbeds, duration, inferSteps,
            step => SeedGenerator.CreateNoise(noise.Shape, actualSeed + step + 1), onProgress, cancel);
        cancel.ThrowIfCancellationRequested();
        (float[] left, float[] right) = DecodeAndTrim(z, 0, duration, onDecodePart, cancel);
        Logs.Info($"Stable Audio complete: {left.Length / (double)_config.SampleRate:0.00}s stereo, seed={actualSeed}");
        return (left, right, _config.SampleRate, actualSeed);
    }

    /// <summary>The Open Small trajectory from unit <paramref name="noise"/>: each step jumps to the clean estimate and adds the
    /// fresh noise <paramref name="draw"/> returns for it. The caller owns the returned latent.</summary>
    internal Tensor DenoisePingPong(Tensor noise, Tensor textEmbeds, double duration, int steps, Func<int, Tensor> draw,
        Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1); // with no step the caller would get its own noise back to dispose
        (Tensor condTokens, Tensor globalCond) = BuildConditioning(textEmbeds, 0, duration);
        using Tensor ownedCond = condTokens, ownedGlobal = globalCond;
        StableAudioPingPongScheduler scheduler = new();
        scheduler.SetTimesteps(steps);

        Backend.PreloadWeights(_dit.EnumerateWeights());
        Tensor z = noise;
        try
        {
            Stopwatch sw = Stopwatch.StartNew();
            for (int i = 0; i < steps; i++)
            {
                cancel.ThrowIfCancellationRequested();
                using Tensor v = _dit.Forward(Backend, z, condTokens, globalCond, scheduler.Sigmas[i]);
                using Tensor fresh = draw(i);
                Tensor next = scheduler.Step(Backend, z, v, fresh, i);
                if (!ReferenceEquals(z, noise))
                    z.Dispose();
                z = next;
                onProgress?.Invoke(new GenerationProgress(i + 1, steps, sw.Elapsed.TotalMilliseconds));
            }
            Backend.Sync();
            return z;
        }
        catch
        {
            if (!ReferenceEquals(z, noise))
                z.Dispose();
            throw;
        }
        finally
        {
            Backend.FreeWeights(_dit.EnumerateWeights());
        }
    }

    /// <summary>Stable Audio Open 1.0 (<see cref="StableAudioDitConfig.Open1_0"/>): v-prediction EDM with classifier-free
    /// guidance, stepped by DPM++ 3M SDE over <see cref="StableAudioEdm.Sigmas"/>, as stable-audio-tools'
    /// <c>generate_diffusion_cond</c> ran the model card's settings at release (its later <c>apg_scale</c> default is off here,
    /// as in ComfyUI and diffusers). The DiT always denoises the full trained window; duration comes from the timing tokens and
    /// the trim. <paramref name="textEmbeds"/> carries only the prompt's real tokens. Returns 44.1 kHz stereo trimmed to the
    /// requested window.</summary>
    public (float[] Left, float[] Right, int SampleRate, int Seed) GenerateVPrediction(
        Tensor textEmbeds, double secondsStart, double secondsTotal, int steps, float cfgScale, int? seed = null,
        float sigmaMin = StableAudioEdm.DefaultSigmaMin, float sigmaMax = StableAudioEdm.DefaultSigmaMax,
        Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
        => GenerateVPrediction(textEmbeds, secondsStart, secondsTotal, steps, cfgScale, onDecodePart: null, seed, sigmaMin, sigmaMax,
            onProgress, cancel);

    /// <summary>As the overload without it, and <paramref name="onDecodePart"/> gets (done, total), a fraction, after each part of the VAE decode, which runs in
    /// parts of at most <see cref="IAudioLatentDecoder.DefaultPartFrames"/> latent frames and stops between parts when <paramref name="cancel"/> is set.</summary>
    public (float[] Left, float[] Right, int SampleRate, int Seed) GenerateVPrediction(
        Tensor textEmbeds, double secondsStart, double secondsTotal, int steps, float cfgScale, Action<int, int>? onDecodePart, int? seed = null,
        float sigmaMin = StableAudioEdm.DefaultSigmaMin, float sigmaMax = StableAudioEdm.DefaultSigmaMax,
        Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
    {
        double maxDurationSeconds = _config.MaxLatentTokens * (double)_config.VaeDownsample / _config.SampleRate;
        double start = Math.Clamp(secondsStart, 0.0, maxDurationSeconds);
        double duration = Math.Clamp(secondsTotal, 0.0, maxDurationSeconds);
        if (duration != secondsTotal)
            Logs.Warning($"Stable Audio: requested {secondsTotal:0.00}s clamped to the trained window ({maxDurationSeconds:0.00}s).");
        int actualSeed = seed ?? SeedGenerator.RandomSeed();
        Logs.Info($"Stable Audio Open 1.0: {duration:0.00}s from {start:0.00}s, {steps} dpmpp_3m_sde steps, cfg {cfgScale}, seed={actualSeed}");

        float[] sigmas = StableAudioEdm.Sigmas(steps, sigmaMin, sigmaMax);
        using Tensor z = SeedGenerator.CreateNoise(new TensorShape(1, _config.IoChannels, _config.MaxLatentTokens), actualSeed);
        Stopwatch sw = Stopwatch.StartNew();
        DenoiseVPrediction(z, textEmbeds, start, duration, sigmas, cfgScale, actualSeed, null, onProgress, cancel);
        cancel.ThrowIfCancellationRequested();
        double denoiseSeconds = sw.Elapsed.TotalSeconds;
        (float[] left, float[] right) = DecodeAndTrim(z, start, duration, onDecodePart, cancel);
        ScaleIntoRange(left, right);
        Logs.Info($"Stable Audio Open 1.0 complete: {left.Length / (double)_config.SampleRate:0.00}s stereo, denoise {denoiseSeconds:0.00}s, "
            + $"decode {sw.Elapsed.TotalSeconds - denoiseSeconds:0.00}s, seed={actualSeed}");
        return (left, right, _config.SampleRate, actualSeed);
    }

    /// <summary>The Open 1.0 trajectory: scales the unit noise <paramref name="z"/> by the first sigma and denoises it in
    /// place. <paramref name="z"/> may be shorter than the trained window. The unconditional branch reads null
    /// tokens (zeros) with the same global token.</summary>
    /// <param name="samplerOptions">Test seam: replays a reference run's noise draws.</param>
    internal void DenoiseVPrediction(Tensor z, Tensor textEmbeds, double start, double duration, float[] sigmas, float cfgScale,
        int seed, SamplerOptions? samplerOptions = null, Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        if (!_config.HasSecondsStart)
            throw new InvalidOperationException("GenerateVPrediction runs Stable Audio Open 1.0; Open Small uses Generate.");
        int steps = sigmas.Length - 1;
        bool useCfg = cfgScale != 1.0f;
        (Tensor condTokens, Tensor globalCond) = BuildConditioning(textEmbeds, start, duration);
        using Tensor ownedCond = condTokens, ownedGlobal = globalCond;

        DpmPlusPlus3MSdeSampler sampler = new(sigmas, seed, options: samplerOptions);
        DelegateDenoisePredictor predictor = new(PredictionType.VPrediction, (x, sigma, _) =>
        {
            using Tensor scaled = new(x.Shape, DType.F32);
            Backend.Scale(scaled, x, StableAudioEdm.InputScale(sigma));
            float t = StableAudioEdm.TimestepOf(sigma);
            Tensor cond = _dit.Forward(Backend, scaled, condTokens, globalCond, t);
            if (!useCfg)
                return new DenoisePrediction(cond, cond);
            Tensor uncond = _dit.Forward(Backend, scaled, null, globalCond, t);
            return new DenoisePrediction(cond, uncond, cfgScale);
        });

        Backend.PreloadWeights(_dit.EnumerateWeights());
        try
        {
            Backend.Scale(z, z, sigmas[0]);
            sampler.Reset(z.Shape);
            Stopwatch sw = Stopwatch.StartNew();
            for (int i = 0; i < steps; i++)
            {
                cancel.ThrowIfCancellationRequested();
                sampler.Step(Backend, z, predictor, i);
                onProgress?.Invoke(new GenerationProgress(i + 1, steps, sw.Elapsed.TotalMilliseconds));
            }
            Backend.Sync();
            Logs.Info($"Stable Audio Open 1.0: {steps} steps in {sw.Elapsed.TotalSeconds:0.00}s ({sw.Elapsed.TotalMilliseconds / steps:0} ms each), weights loaded.");
        }
        finally
        {
            // Reset releases the sampler's history, which it pins on the backend, and its Brownian noise source; a
            // sampler abandoned without it keeps those allocations until the backend is torn down.
            sampler.Reset(z.Shape);
            Backend.FreeWeights(_dit.EnumerateWeights());
        }
    }

    /// <summary>The conditioning of both variants. Cross-attention reads <see cref="StableAudioDitConfig.PromptTokens"/> prompt rows,
    /// then the timing tokens: <c>seconds_start</c> (Open 1.0 only) and <c>seconds_total</c>. The rows after the prompt's real tokens
    /// are zeros and stay in the attention: the official DiT drops the cross-attention mask, so a zero key still takes its share of
    /// the softmax. The global token is the timing embeddings side by side.</summary>
    /// <param name="textEmbeds">The prompt's real tokens only, without padding.</param>
    internal (Tensor CrossTokens, Tensor Global) BuildConditioning(Tensor textEmbeds, double start, double duration)
    {
        ArgumentNullException.ThrowIfNull(textEmbeds);
        if (_config.HasSecondsStart != (_startConditioner is not null))
            throw new InvalidOperationException("The seconds_start conditioner belongs to Stable Audio Open 1.0 and is required there.");
        int promptRows = _config.PromptTokens, condDim = _config.CondTokenDim;
        int padRows = promptRows - (int)textEmbeds.Shape[1];
        if (padRows < 0)
            throw new ArgumentException($"This Stable Audio model reads at most {promptRows} prompt tokens; got {textEmbeds.Shape[1]}.", nameof(textEmbeds));

        using Tensor? startToken = _startConditioner is null ? null : EmbedSeconds(_startConditioner, start);
        using Tensor totalToken = EmbedSeconds(_timingConditioner, duration);
        using Tensor? padding = padRows > 0 ? new Tensor(new TensorShape(1, padRows, condDim), DType.F32) : null;
        Tensor[] timing = startToken is null ? [totalToken] : [startToken, totalToken];
        Tensor[] rows = padding is null ? [textEmbeds, .. timing] : [textEmbeds, padding, .. timing];
        Tensor cross = new(new TensorShape(1, promptRows + timing.Length, condDim), DType.F32);
        Backend.Concat(cross, rows, dim: 1);
        Tensor global = new(new TensorShape(1, 1, timing.Length * condDim), DType.F32);
        Backend.Concat(global, timing, dim: 2);
        return (cross, global);
    }

    private Tensor EmbedSeconds(StableAudioNumberEmbedder conditioner, double seconds)
    {
        Backend.PreloadWeights(conditioner.EnumerateWeights());
        try
        {
            return conditioner.Embed(Backend, (float)seconds);
        }
        finally
        {
            Backend.FreeWeights(conditioner.EnumerateWeights());
        }
    }

    /// <summary>Decodes the latent in parts and keeps <c>[start, start + duration)</c> of each channel. The weights leave the device on every path.</summary>
    private (float[] Left, float[] Right) DecodeAndTrim(Tensor z, double start, double duration, Action<int, int>? onPart, CancellationToken cancel)
    {
        try
        {
            Backend.PreloadWeights(_vae.EnumerateWeights());
            using Tensor pcm = _vae.DecodeInParts(Backend, z, IAudioLatentDecoder.DefaultPartFrames, cancel, onPart);
            int totalSamples = (int)pcm.Shape[2];
            int first = Math.Min(totalSamples, (int)(start * _config.SampleRate));
            int keep = Math.Min(totalSamples - first, (int)(duration * _config.SampleRate));
            return (SliceChannel(pcm, 0, first, keep), SliceChannel(pcm, 1, first, keep));
        }
        finally
        {
            Backend.FreeWeights(_vae.EnumerateWeights());
        }
    }

    /// <summary>Divides both channels by their common peak when it passes full scale, which Open 1.0's decoder often does. The model
    /// card's script peak-normalizes every clip; quieter output is left as decoded here.</summary>
    internal static void ScaleIntoRange(float[] left, float[] right)
    {
        float peak = 1f;
        foreach (float[] channel in (float[][])[left, right])
            foreach (float sample in channel)
                peak = Math.Max(peak, Math.Abs(sample));
        if (peak == 1f)
            return;
        foreach (float[] channel in (float[][])[left, right])
            for (int i = 0; i < channel.Length; i++)
                channel[i] /= peak;
    }

    private static float[] SliceChannel(Tensor pcm, int channel, int first, int keep)
    {
        int totalSamples = (int)pcm.Shape[2];
        float[] samples = new float[keep];
        float* src = (float*)pcm.DataPointer + (long)channel * totalSamples + first;
        new ReadOnlySpan<float>(src, keep).CopyTo(samples);
        return samples;
    }
}
