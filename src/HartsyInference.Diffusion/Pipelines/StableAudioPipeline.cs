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

/// <summary>Stable Audio Open Small text-to-audio/SFX pipeline: pre-computed T5-base prompt states + a <c>seconds_total</c> timing token → <see cref="StableAudioDit"/> rectified-flow denoise (8-step <see cref="StableAudioPingPongScheduler"/>, no CFG — ARC-distilled) → Oobleck VAE decode → 44.1 kHz stereo, trimmed to the requested duration. The DiT always denoises the full trained-length latent (<see cref="StableAudioDitConfig.MaxLatentTokens"/>, ~11.89 s) regardless of the requested <c>secondsTotal</c> — duration is controlled purely through the timing conditioning token and a post-decode trim, matching upstream <c>generate_diffusion_cond</c>. <b>Status: DiT / VAE / timing conditioner components individually real-weight-verified (cosine 1.0 each, see PARITY_VERIFICATION.md); this composition is structurally wired but not yet end-to-end validated against a Python reference.</b></summary>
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

    /// <summary>Generates stereo audio from pre-computed T5-base prompt states <c>[1, T_text, 768]</c> (<c>T5TextEncoderConfig.T5Base</c>, max_length 64) and a requested duration. Returns one <c>float[]</c> per channel at 44.1 kHz, trimmed to <paramref name="secondsTotal"/> (clamped to the model's trained window).</summary>
    public (float[] Left, float[] Right, int SampleRate, int Seed) Generate(
        Tensor textEmbeds, double secondsTotal,
        int? steps = null, int? seed = null, Action<GenerationProgress>? onProgress = null)
    {
        ThrowIfDisposed();

        double maxDurationSeconds = _config.MaxLatentTokens * (double)_config.VaeDownsample / _config.SampleRate;
        double duration = Math.Clamp(secondsTotal, 0.0, maxDurationSeconds);
        if (duration != secondsTotal)
            Logs.Warning($"Stable Audio: requested {secondsTotal:0.00}s clamped to the trained window ({maxDurationSeconds:0.00}s).");

        int actualSeed = seed ?? SeedGenerator.RandomSeed();
        int inferSteps = steps ?? 8;
        int t = _config.MaxLatentTokens;

        Logs.Info($"Stable Audio: {duration:0.00}s ({t} latent frames), {inferSteps} pingpong steps, seed={actualSeed}");

        Backend.PreloadWeights(_timingConditioner.EnumerateWeights());
        Tensor timingToken = _timingConditioner.Embed(Backend, (float)duration);
        Backend.FreeWeights(_timingConditioner.EnumerateWeights());

        int lt = (int)textEmbeds.Shape[1];
        Tensor condTokens = new(new TensorShape(1, lt + 1, _config.CondTokenDim), DType.F32);
        Backend.Concat(condTokens, [textEmbeds, timingToken], dim: 1);

        StableAudioPingPongScheduler scheduler = new();
        scheduler.SetTimesteps(inferSteps);

        Tensor z = SeedGenerator.CreateNoise(new TensorShape(1, _config.IoChannels, t), actualSeed);

        Backend.PreloadWeights(_dit.EnumerateWeights());
        Stopwatch sw = Stopwatch.StartNew();
        try
        {
            for (int i = 0; i < inferSteps; i++)
            {
                Tensor v = _dit.Forward(Backend, z, condTokens, timingToken, scheduler.Sigmas[i]);
                Tensor fresh = SeedGenerator.CreateNoise(z.Shape, actualSeed + i + 1);
                Tensor zNext = scheduler.Step(Backend, z, v, fresh, i);
                v.Dispose();
                fresh.Dispose();
                z.Dispose();
                z = zNext;
                onProgress?.Invoke(new GenerationProgress(i + 1, inferSteps, sw.Elapsed.TotalMilliseconds));
            }
        }
        finally
        {
            condTokens.Dispose();
            timingToken.Dispose();
        }
        Backend.Sync();
        Backend.FreeWeights(_dit.EnumerateWeights());

        Backend.PreloadWeights(_vae.EnumerateWeights());
        Tensor pcm = _vae.Decode(Backend, z);
        z.Dispose();
        Backend.FreeWeights(_vae.EnumerateWeights());

        int totalSamples = (int)pcm.Shape[2];
        int keepSamples = Math.Min(totalSamples, (int)(duration * _config.SampleRate));
        float[] left = TrimChannel(pcm, 0, keepSamples);
        float[] right = TrimChannel(pcm, 1, keepSamples);
        pcm.Dispose();

        Logs.Info($"Stable Audio complete: {left.Length / (double)_config.SampleRate:0.00}s stereo, seed={actualSeed}");
        return (left, right, _config.SampleRate, actualSeed);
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
        (float[] left, float[] right) = DecodeAndTrim(z, start, duration);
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

    /// <summary>Open 1.0's conditioning. Cross-attention reads <see cref="StableAudioDitConfig.PromptTokens"/> prompt rows, then
    /// the <c>seconds_start</c> and <c>seconds_total</c> tokens. The rows after the prompt's real tokens are zeros and stay in
    /// the attention: the official DiT drops the cross-attention mask, so a zero key still takes its share of the softmax. The
    /// global token is the two timing embeddings side by side.</summary>
    internal (Tensor CrossTokens, Tensor Global) BuildConditioning(Tensor textEmbeds, double start, double duration)
    {
        ArgumentNullException.ThrowIfNull(textEmbeds);
        if (!_config.HasSecondsStart || _startConditioner is null)
            throw new InvalidOperationException("GenerateVPrediction needs a seconds_start conditioner (Stable Audio Open 1.0).");
        int promptRows = _config.PromptTokens, condDim = _config.CondTokenDim;
        int padRows = promptRows - (int)textEmbeds.Shape[1];
        if (padRows < 0)
            throw new ArgumentException($"Stable Audio Open 1.0 reads at most {promptRows} prompt tokens; got {textEmbeds.Shape[1]}.", nameof(textEmbeds));

        using Tensor startToken = EmbedSeconds(_startConditioner, start);
        using Tensor totalToken = EmbedSeconds(_timingConditioner, duration);
        Tensor cross = new(new TensorShape(1, promptRows + 2, condDim), DType.F32);
        using Tensor? padding = padRows > 0 ? new Tensor(new TensorShape(1, padRows, condDim), DType.F32) : null;
        Backend.Concat(cross, padding is null ? [textEmbeds, startToken, totalToken] : [textEmbeds, padding, startToken, totalToken], dim: 1);
        Tensor global = new(new TensorShape(1, 1, 2 * condDim), DType.F32);
        Backend.Concat(global, [startToken, totalToken], dim: 2);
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

    /// <summary>Decodes the latent and keeps <c>[start, start + duration)</c> of each channel.</summary>
    private (float[] Left, float[] Right) DecodeAndTrim(Tensor z, double start, double duration)
    {
        Backend.PreloadWeights(_vae.EnumerateWeights());
        try
        {
            using Tensor pcm = _vae.Decode(Backend, z);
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

    private static float[] TrimChannel(Tensor pcm, int channel, int keepSamples)
    {
        int totalSamples = (int)pcm.Shape[2];
        float[] samples = new float[keepSamples];
        float* src = (float*)pcm.DataPointer + (long)channel * totalSamples;
        new ReadOnlySpan<float>(src, keepSamples).CopyTo(samples);
        return samples;
    }
}
