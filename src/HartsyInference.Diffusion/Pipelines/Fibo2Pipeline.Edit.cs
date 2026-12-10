using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>Fibo 2.0 editing (ComfyUI <c>TextEncodeFibo2</c> with images plus the denoiser's <c>ref_latents</c>; diffusers
/// <c>BriaFibo2Pipeline</c> with <c>image</c>): the source and reference images condition every step as clean tokens next to
/// the noisy image, and the prompt reaches the model through the vision tower too.</summary>
public sealed unsafe partial class Fibo2Pipeline
{
    /// <summary>Edits <paramref name="edit"/>'s images by the instruction in its prompt. Everything else is as
    /// <see cref="GenerateFromTokens"/>: Euler over the shifted sigmas, and the negative branch (the null caption, text only) runs
    /// only when <paramref name="guidanceScale"/> is above 1, as in ComfyUI and diffusers; the images condition both passes.</summary>
    /// <param name="edit">The prompt, images and the components that read them.</param>
    /// <param name="unconditionalTokens">Template-wrapped null-caption ids; encoded only when guidance is active.</param>
    /// <param name="width">Output width in pixels; a multiple of 16. The caller sizes the images for it.</param>
    /// <param name="height">Output height in pixels; a multiple of 16.</param>
    /// <param name="seededNoise">Draws the starting noise from the seed when no saved noise file is set; null uses the engine's own generator. RMBG 3.0 passes torch's CUDA generator so a seed means what it means in the model card; it also receives this backend's <see cref="IBackend.LaunchLimits"/>.</param>
    /// <param name="exactDecode">Decode in one pass even when the denoiser, kept resident by the VRAM policy, leaves too little memory for it: the
    /// denoiser is then freed first. A tiled decode differs from the one-pass decode (RMBG 3.0's black background lands about 1.7 levels
    /// above black), so a matte asks for this; the cost is that the next generation uploads the denoiser again.</param>
    public (byte[] rgbData, int width, int height, int seed) GenerateEdit(Fibo2EditInputs edit, int[] unconditionalTokens, int width,
        int height, int steps, float guidanceScale, float sigmaShift, int? seed, Action<GenerationProgress>? onProgress = null,
        bool exactDecode = false, Func<TensorShape, int, GpuLaunchLimits?, Tensor>? seededNoise = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(edit);
        if (edit.ReferencePixels.Count == 0 || edit.VisionImages.Count != edit.ReferencePixels.Count)
        {
            throw new ArgumentException($"Fibo 2.0 editing needs one vision copy per image; got {edit.VisionImages.Count} vision copies "
                + $"for {edit.ReferencePixels.Count} images.", nameof(edit));
        }
        ValidateRequest(edit.ConditionalTokens, unconditionalTokens, width, height, steps, guidanceScale, sigmaShift);
        int resolvedSeed = seed ?? SeedGenerator.RandomSeed();
        int latentHeight = height / VaeSpatialScale;
        int latentWidth = width / VaeSpatialScale;

        bool guided = CfgHelper.IsGuidanceActive(guidanceScale);
        Fibo2StageDump? dump = Fibo2StageDump.Create(EngineKnobs.Fibo2StageDump.Value);
        List<Tensor> references = [];
        Tensor? conditional = null;
        Tensor? unconditional = null;
        Tensor? latent = null;
        try
        {
            // Encoder phases first: the vision-conditioned prompt, then the reference latents. The language and vision towers leave the
            // device together once those phases are done, before the denoiser loads.
            IEnumerable<Tensor> EncoderWeights() => _textEncoder.EnumerateWeights().Concat(edit.VisionEncoder.EnumerateWeights())
                .Distinct<Tensor>(ReferenceEqualityComparer.Instance);
            ResidentWeights editEncoder = new(Backend, EncoderWeights);
            FreeDenoiserForEncoder(EncoderWeights);
            editEncoder.Preload();
            try
            {
                using (Tensor taps = edit.VisionEncoder.EncodeMultiLayer(Backend, edit.ConditionalTokens, edit.VisionImages, TapLayers))
                    conditional = Fibo2TextBundles.Build(taps, (int)(taps.Shape[2] / TapLayers.Length));
                dump?.Write("text_bundles", conditional);
                if (guided)
                    unconditional = EncodeBundles(unconditionalTokens);
                foreach (Tensor pixels in edit.ReferencePixels)
                {
                    references.Add(EncodeReference(edit, pixels));
                    dump?.Write($"reference_latent_{references.Count - 1}", references[^1]);
                }
            }
            finally
            {
                editEncoder.Release(force: true);
            }
            AfterWeightRelease(EncoderWeights, "edit encoders (language and vision)");

            FlowMatchEulerDiscreteScheduler scheduler = new(sigmaShift);
            scheduler.SetTimesteps(steps);
            latent = SavedNoise.Create(EngineKnobs.Fibo2NoiseNpy, new TensorShape(1, _config.InChannels, latentHeight, latentWidth), resolvedSeed,
                "Fibo2", seededNoise is null ? null : (shape, noiseSeed) => seededNoise(shape, noiseSeed, Backend.LaunchLimits));
            float initialSigma = scheduler.InitialNoiseSigma;
            if (MathF.Abs(initialSigma - 1f) > 1e-6f)
                ScaleInPlace(latent, initialSigma);

            dump?.Write("sigmas", Enumerable.Range(0, steps).Select(scheduler.SigmaAt).ToArray());
            _denoiserWeights.Preload();
            try
            {
                for (int i = 0; i < steps; i++)
                {
                    Stopwatch stepWatch = Stopwatch.StartNew();
                    if (DeviceMemoryTrace.Enabled)
                        DeviceMemoryTrace.Record(Backend, "fibo2: denoise", $"sigma={scheduler.SigmaAt(i):F4}");
                    Tensor velocity = Denoise(latent, scheduler.SigmaAt(i), conditional, unconditional, guidanceScale, references);
                    Tensor next = new(latent.Shape, DType.F32);
                    scheduler.Step(next, velocity, latent, i);
                    dump?.Write($"step{i}_velocity", velocity);
                    dump?.Write($"step{i}_latent", next);
                    velocity.Dispose();
                    latent.Dispose();
                    latent = next;
                    stepWatch.Stop();
                    onProgress?.Invoke(new GenerationProgress(i + 1, steps, stepWatch.Elapsed.TotalMilliseconds));
                }
            }
            finally
            {
                _denoiserWeights.Release();
            }
            AfterWeightRelease(() => _transformer.EnumerateWeights(), "denoiser");
            if (exactDecode && _vaeDecoder.FullResolutionBlockedByMemory(Backend, 1, latentHeight, latentWidth))
            {
                _denoiserWeights.Release(force: true);
                AfterWeightRelease(() => _transformer.EnumerateWeights(), "denoiser (freed for the one-pass VAE decode)");
                if (_vaeDecoder.FullResolutionBlockedByMemory(Backend, 1, latentHeight, latentWidth))
                {
                    Logs.Warning("[Fibo2] The one-pass VAE decode still does not fit after the denoiser was freed (another process or this engine's other models hold the card): "
                        + "the picture is decoded in tiles, which lifts the black level by about 1.7 levels (a matte's background is not exactly zero).");
                }
            }
            DeviceMemoryTrace.Record(Backend, "fibo2: before VAE decode");
            using Tensor decoded = DecodeLatent(latent, dump);
            DeviceMemoryTrace.Record(Backend, "fibo2: after VAE decode");
            dump?.Write("decoded", decoded);
            return (ImagePostProcessor.TensorToRgbBytes(decoded), (int)decoded.Shape[3], (int)decoded.Shape[2], resolvedSeed);
        }
        finally
        {
            latent?.Dispose();
            conditional?.Dispose();
            unconditional?.Dispose();
            foreach (Tensor reference in references)
                reference.Dispose();
        }
    }

    /// <summary>One guided velocity with the reference latents conditioning each pass: <c>uncond + g · (cond − uncond)</c> when CFG
    /// is active, otherwise the conditional velocity alone.</summary>
    private Tensor Denoise(Tensor latent, float sigma, Tensor conditional, Tensor? unconditional, float guidanceScale,
        IReadOnlyList<Tensor> references)
    {
        Tensor conditionalVelocity = _transformer.Forward(Backend, latent, sigma, conditional, references);
        if (unconditional is null)
            return conditionalVelocity;

        Tensor unconditionalVelocity = _transformer.Forward(Backend, latent, sigma, unconditional, references);
        Tensor guided = CfgHelper.ApplyCfg(unconditionalVelocity, conditionalVelocity, guidanceScale);
        unconditionalVelocity.Dispose();
        conditionalVelocity.Dispose();
        return guided;
    }

    /// <summary>An image <c>[1, 3, H, W]</c> in [-1, 1] as a reference latent: the VAE posterior mean, 2×2 patchified, BatchNorm
    /// normalised with the VAE's statistics and unpatchified, which is the layout the denoiser's own latent has (diffusers
    /// <c>prepare_image_latents</c>, ComfyUI <c>vae.encode</c> then <c>process_latent_in</c>).</summary>
    private Tensor EncodeReference(Fibo2EditInputs edit, Tensor pixels)
    {
        using Tensor vaeLatent = edit.VaeEncoder.Encode(Backend, pixels);
        int patchVolume = _config.InChannels * _config.PatchSize * _config.PatchSize;
        return Flux2LatentOps.NormalizePatchified(Backend, vaeLatent, _bnMean, _bnVar, _bnEps, _config.PatchSize);
    }
}
