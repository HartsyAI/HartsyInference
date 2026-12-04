using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>Ming-Image-0.2-Design text-to-image: denoise on the Z-Image DiT (zero-masked padding, two caption streams)
/// and decode with the 4-channel Qwen-Image VAE. The text encoding (PR 2's conditioning stack) happens before this and
/// hands in the two caption streams; the engine recipe maps the decoded tensor to <c>ImageResult</c>.
/// <para>Sampling, as upstream runs it (verified against the tiny fixtures in <c>Fixtures/Ming</c>): the shift is
/// <see cref="SchedulerMu"/> on the step-count training grid; the model time is <c>(1000 − t)/1000</c>; the velocity is
/// negated before each Euler step; classifier-free guidance runs only above 1.0, as <c>pos + s·(pos − neg)</c>, with
/// zeros as the negative for both streams. Guidance-free runs do one forward per step.</para>
/// <para>Deliberately not implemented here (refused by the recipe, by name): non-default sampler, sigma shift override,
/// packed fast path, step cache and CUDA graphs. Those are speed work for later.</para></summary>
public sealed class MingImagePipeline
{
    /// <summary>The DiT's static patch factor times the VAE's spatial factor: image sides must be multiples of 16.</summary>
    public const int PixelMultiple = 16;

    private readonly IBackend _backend;
    private readonly ZImageTransformer _transformer;
    private readonly QwenImageVaeDecoder _vae;
    private readonly ZImageConfig _config;

    /// <summary>Wraps the constructed transformer, decoder and config. The caller owns their lifetimes.</summary>
    public MingImagePipeline(IBackend backend, ZImageTransformer transformer, QwenImageVaeDecoder vae, ZImageConfig config)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _transformer = transformer ?? throw new ArgumentNullException(nameof(transformer));
        _vae = vae ?? throw new ArgumentNullException(nameof(vae));
        _config = config ?? throw new ArgumentNullException(nameof(config));
    }

    /// <summary>The dynamic-shift mu for an image of <paramref name="imageSeqLen"/> tokens (upstream <c>calculate_shift</c>
    /// with base 256 → 0.5, max 4096 → 1.15 below 4096 tokens). At or above 4096 tokens upstream sets its max sequence
    /// length to the actual length and its max shift to 1.35, which makes mu exactly 1.35.</summary>
    public static double SchedulerMu(int imageSeqLen)
    {
        if (imageSeqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(imageSeqLen), imageSeqLen, "Image token count must be positive.");
        return imageSeqLen >= 4096
            ? 1.35
            : FlowMatchEulerDiscreteScheduler.DynamicShiftMu(imageSeqLen, maxShift: 1.15);
    }

    /// <summary>Image tokens for a pixel size: <c>(H/16)·(W/16)</c>, the latent grid halved by the DiT's patch of 2.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A side is not a positive multiple of 16.</exception>
    public static int ImageTokens(int width, int height)
    {
        ValidateSize(width, height);
        return (height / PixelMultiple) * (width / PixelMultiple);
    }

    /// <summary>Denoises and decodes one text-to-image generation from encoded caption streams.</summary>
    /// <param name="connector">Connector stream, <c>[1, 256, capFeatDim]</c> (the query rows through <c>cap_embedder</c>).</param>
    /// <param name="directvlm">Directvlm stream, <c>[1, L, dim]</c> (the hidden-state rows already at the DiT width), or null.</param>
    /// <param name="cfgScale">Guidance scale. Values at or below 1.0 run without a negative pass.</param>
    /// <returns>The decoded image <c>[1, 4, H, W]</c> (RGBA, alpha in channel 3). The caller disposes it.</returns>
    public Tensor GenerateFromEmbeddings(Tensor connector, Tensor? directvlm, int width, int height, int steps,
        float cfgScale, int seed)
    {
        using Tensor finalLatent = DenoiseEmbeddings(connector, directvlm, width, height, steps, cfgScale, seed);
        return _vae.DecodeWithinBudget(_backend, finalLatent);
    }

    /// <summary>Encodes one prompt through <paramref name="encoder"/> (PR 2's <see cref="INamedConditioningEncoder"/>) and
    /// returns owned copies of its two streams: the connector <c>[1, 256, 2560]</c> and the directvlm cut to the prompt's own
    /// length <c>L</c> (its <c>Lengths</c> entry), so the DiT's caption padding sees <c>256 + L</c> rows. The encoder's own tensors
    /// are not disposed. Batches are not supported yet: one prompt per call.</summary>
    public static (Tensor Connector, Tensor Directvlm) EncodePrompt(INamedConditioningEncoder encoder, IBackend backend, string prompt)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(prompt);
        NamedConditioning encoded = encoder.Encode(backend, [prompt]);
        if (!encoded.Streams.TryGetValue(ConnectorStream, out Tensor? connector)
            || !encoded.Streams.TryGetValue(DirectvlmStream, out Tensor? directvlm))
        {
            throw new InvalidOperationException($"The conditioning encoder must return the '{ConnectorStream}' and '{DirectvlmStream}' streams.");
        }
        if (!encoded.Lengths.TryGetValue(ConnectorStream, out IReadOnlyList<int>? connectorLengths)
            || !encoded.Lengths.TryGetValue(DirectvlmStream, out IReadOnlyList<int>? directvlmLengths))
        {
            throw new InvalidOperationException("The conditioning encoder must report per-prompt lengths for both streams.");
        }
        if (connector.Shape.Rank != 3 || connector.Shape[0] != 1 || connectorLengths.Count != 1 || connectorLengths[0] != connector.Shape[1])
        {
            throw new NotSupportedException($"Ming-Image expects a single prompt with a full {ConnectorStream} stream; got shape {connector.Shape}.");
        }
        if (directvlm.Shape.Rank != 3 || directvlm.Shape[0] != 1 || directvlmLengths.Count != 1)
        {
            throw new NotSupportedException($"Ming-Image expects a single prompt for the {DirectvlmStream} stream; got shape {directvlm.Shape}.");
        }
        int promptRows = directvlmLengths[0];
        if (promptRows < 1 || promptRows > directvlm.Shape[1])
        {
            throw new InvalidOperationException($"The {DirectvlmStream} length {promptRows} is outside the stream's {directvlm.Shape[1]} rows.");
        }
        return (CopyRows(connector, (int)connector.Shape[1]), CopyRows(directvlm, promptRows));
    }

    /// <summary>Encodes one prompt, then generates. See <see cref="EncodePrompt"/>. Returns the decoded image; the caller disposes it.</summary>
    public Tensor GenerateFromPrompt(INamedConditioningEncoder encoder, string prompt, int width, int height, int steps,
        float cfgScale, int seed)
    {
        using Tensor finalLatent = DenoisePrompt(encoder, prompt, width, height, steps, cfgScale, seed);
        return _vae.DecodeWithinBudget(_backend, finalLatent);
    }

    /// <summary>The encode-and-denoise half of <see cref="GenerateFromPrompt"/>: the final latent. The caller disposes it.</summary>
    internal Tensor DenoisePrompt(INamedConditioningEncoder encoder, string prompt, int width, int height, int steps,
        float cfgScale, int seed)
    {
        (Tensor connector, Tensor directvlm) = EncodePrompt(encoder, _backend, prompt);
        try
        {
            return DenoiseEmbeddings(connector, directvlm, width, height, steps, cfgScale, seed);
        }
        finally
        {
            connector.Dispose();
            directvlm.Dispose();
        }
    }

    private const string ConnectorStream = "connector";
    private const string DirectvlmStream = "directvlm";


    /// <summary>An owned copy of the first <paramref name="rows"/> rows of a batch-one F32 stream <c>[1, rows, width]</c>.</summary>
    private static Tensor CopyRows(Tensor stream, int rows)
    {
        int width = (int)stream.Shape[2];
        Tensor copy = new(new TensorShape(1, rows, width), DType.F32);
        stream.AsSpan<float>()[..(rows * width)].CopyTo(copy.AsSpan<float>());
        return copy;
    }

    /// <summary>Frees this pipeline's device residency for the DiT (weights, step graph, caches), so another model can be staged on
    /// the same device. Every owner is attempted, and the first failure is rethrown after them. The host-side mappings stay, so
    /// <see cref="PreloadResidentWeights"/> re-uploads without re-reading the file.</summary>
    public void EvictResidentWeights()
    {
        Exception? firstError = null;
        Try(_backend.Sync);
        Try(() => _transformer.InvalidateStepGraph(_backend));
        Try(() => _transformer.ReleaseDeviceCache(_backend));
        Try(() => _backend.FreeWeights(_transformer.EnumerateWeights()));
        Try(_backend.ReleaseAttentionExecutionCache);
        if (firstError is not null)
            throw new InvalidOperationException("Ming-Image could not fully reclaim its denoiser device state.", firstError);

        void Try(Action cleanup)
        {
            try
            { cleanup(); }
            catch (Exception error) { firstError ??= error; }
        }
    }

    /// <summary>Reclaims the VAE's device state before a text encoder is staged on the same backend: its weights, its attention
    /// cache, and the activation pool. Every owner is attempted, and the first failure is rethrown after them.</summary>
    public void EvictVaeDeviceState()
    {
        Exception? firstError = null;
        Try(_backend.Sync);
        Try(() => _backend.FreeWeights(_vae.EnumerateWeights()));
        Try(_backend.ReleaseAttentionExecutionCache);
        Try(() => _backend.FreeActivations(trimPool: true));
        if (firstError is not null)
            throw new InvalidOperationException("Ming-Image could not fully reclaim its VAE device state.", firstError);

        void Try(Action cleanup)
        {
            try
            { cleanup(); }
            catch (Exception error) { firstError ??= error; }
        }
    }

    /// <summary>Stages the DiT's weights on the device ahead of denoising.</summary>
    public void PreloadResidentWeights() => _backend.PreloadWeights(_transformer.EnumerateWeights());

    /// <summary>Decodes a final latent to the RGBA tensor <c>[1, 4, H, W]</c> through the 4-channel VAE. The caller disposes it.</summary>
    public Tensor DecodeLatent(Tensor latent) => _vae.DecodeWithinBudget(_backend, latent);

    /// <summary>Pixel bytes of a decoded Ming-Image tensor <c>[1, 4, H, W]</c>: RGB from channels 0–2 and alpha from channel 3,
    /// both through the shared <see cref="ImagePostProcessor"/> mapping (<c>(x + 1) / 2</c> clamped to [0, 1], rounded to 8 bits). The
    /// same mapping diffusers' <c>VaeImageProcessor.denormalize</c> applies (see <see cref="MingImageVaeOutput"/>). Alpha is returned
    /// even when opaque; the recipe decides whether an opaque alpha becomes <c>ImageResult.Alpha = null</c>.</summary>
    public static (byte[] Rgb, byte[] Alpha) ToPixelBytes(Tensor decoded)
    {
        ArgumentNullException.ThrowIfNull(decoded);
        if (decoded.Shape.Rank != 4 || decoded.Shape[0] != 1 || decoded.Shape[1] != MingImageVaeOutput.Channels)
            throw new ArgumentException($"Expected a decoded Ming-Image tensor [1, {MingImageVaeOutput.Channels}, H, W]; got {decoded.Shape}.", nameof(decoded));
        byte[] rgb = ImagePostProcessor.TensorToRgbBytes(decoded);
        byte[] alpha = ImagePostProcessor.TensorToChannelBytes(decoded, MingImageVaeOutput.AlphaChannel)
            ?? throw new InvalidOperationException("The decoded tensor has no alpha channel.");
        return (rgb, alpha);
    }

    /// <summary>The denoise half of <see cref="GenerateFromEmbeddings"/>: the final latent <c>[1, C, H/8, W/8]</c>. The caller
    /// disposes it. Split out so the DiT path can be exercised without a VAE whose keys match the engine's loader.</summary>
    internal Tensor DenoiseEmbeddings(Tensor connector, Tensor? directvlm, int width, int height, int steps,
        float cfgScale, int seed, Action<int, int>? onStep = null)
    {
        ArgumentNullException.ThrowIfNull(connector);
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), steps, "Steps must be positive.");
        int tokens = ImageTokens(width, height);
        int latentH = height / 8, latentW = width / 8;
        TensorShape latentShape = new(1, _config.InChannels, latentH, latentW);

        FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMuTrainingGrid(SchedulerMu(tokens), sigmaMin: 0.0);
        scheduler.SetTimesteps(steps);

        // Zeros are the negative for both streams, with the positive's shapes.
        Tensor? negativeConnector = cfgScale > 1.0f ? ZeroLike(connector) : null;
        Tensor? negativeDirectvlm = cfgScale > 1.0f && directvlm is not null ? ZeroLike(directvlm) : null;
        Tensor latent = SeedGenerator.CreateNoise(latentShape, seed);
        try
        {
            float[] timesteps = scheduler.Timesteps.ToArray();
            latent = DenoiseLatent(scheduler, latent, cfgScale, (x, i, conditional) =>
            {
                // (1000 − t) / 1000, the model time this DiT is trained on.
                float modelTime = (1000f - timesteps[i]) / 1000f;
                return conditional
                    ? _transformer.Forward(_backend, x, connector, modelTime, captionExtra: directvlm)
                    : _transformer.Forward(_backend, x, negativeConnector!, modelTime, captionExtra: negativeDirectvlm);
            }, onStep);
        }
        finally
        {
            negativeConnector?.Dispose();
            negativeDirectvlm?.Dispose();
        }

        return latent;
    }

    /// <summary>The Euler loop over a scheduler whose schedule is already set, with the predictor supplied by the caller.
    /// <paramref name="predict"/> is called once per step when guidance is off and twice when it is on (conditional first).
    /// It returns the raw model output; this loop negates it, applies guidance, and steps. Takes ownership of
    /// <paramref name="latent"/> and returns the final latent (a new tensor). Exposed for the sampler tests.</summary>
    internal static Tensor DenoiseLatent(FlowMatchEulerDiscreteScheduler scheduler, Tensor latent, float cfgScale,
        Func<Tensor, int, bool, Tensor> predict, Action<int, int>? onStep = null)
    {
        bool guided = cfgScale > 1.0f;
        // Every tensor this loop holds is released if a step throws (a cancellation from onStep, or a model error); the caller
        // gets nothing back in that case, so nothing may stay allocated.
        Tensor? cond = null, uncond = null, velocity = null;
        try
        {
            for (int i = 0; i < scheduler.NumInferenceSteps; i++)
            {
                cond = predict(latent, i, true);
                velocity = cond;
                if (guided)
                {
                    uncond = predict(latent, i, false);
                    velocity = Guide(cond, uncond, cfgScale);
                    cond.Dispose();
                    uncond.Dispose();
                    cond = null;
                    uncond = null;
                }
                Negate(velocity);

                Tensor next = new(latent.Shape, DType.F32);
                scheduler.Step(next, velocity, latent, i);
                velocity.Dispose();
                velocity = null;
                latent.Dispose();
                latent = next;
                onStep?.Invoke(i + 1, scheduler.NumInferenceSteps);
            }
            return latent;
        }
        catch
        {
            cond?.Dispose();
            uncond?.Dispose();
            velocity?.Dispose();
            latent.Dispose();
            throw;
        }
    }

    /// <summary><c>pos + s·(pos − neg)</c> on F32 host tensors. The Z-Image convention, which Ming uses unchanged.</summary>
    private static Tensor Guide(Tensor pos, Tensor neg, float scale)
    {
        if (pos.DType != DType.F32 || neg.DType != DType.F32)
            throw new ArgumentException($"Guidance requires F32 model outputs; got {pos.DType} and {neg.DType}.");
        if (!pos.Shape.Equals(neg.Shape))
            throw new ArgumentException($"Guidance shape mismatch: {pos.Shape} vs {neg.Shape}.");
        Tensor output = new(pos.Shape, DType.F32);
        unsafe
        {
            float* p = (float*)pos.DataPointer;
            float* n = (float*)neg.DataPointer;
            float* o = (float*)output.DataPointer;
            long count = pos.Shape.ElementCount;
            for (long i = 0; i < count; i++)
                o[i] = p[i] + scale * (p[i] - n[i]);
        }
        return output;
    }

    private static void Negate(Tensor t)
    {
        unsafe
        {
            float* p = (float*)t.DataPointer;
            long count = t.Shape.ElementCount;
            for (long i = 0; i < count; i++)
                p[i] = -p[i];
        }
    }

    private static Tensor ZeroLike(Tensor source)
    {
        Tensor zeros = new(source.Shape, source.DType);
        unsafe
        {
            new Span<byte>((void*)zeros.DataPointer, checked((int)source.DType.ComputeByteCount(source.Shape.ElementCount))).Clear();
        }
        return zeros;
    }

    private static void ValidateSize(int width, int height)
    {
        if (width <= 0 || height <= 0 || width % PixelMultiple != 0 || height % PixelMultiple != 0)
            throw new ArgumentOutOfRangeException(nameof(width), $"Ming-Image sizes must be positive multiples of {PixelMultiple}; got {width}x{height}.");
    }
}
