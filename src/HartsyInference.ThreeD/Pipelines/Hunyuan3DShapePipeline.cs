using System.Runtime.ExceptionServices;
using HartsyInference.Core.Backends.Guidance;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Hunyuan3D;
using HartsyInference.ThreeD.Models.Hunyuan3D.Paint;
using HartsyInference.ThreeD.Pipelines.Requests;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>Hunyuan3D-2 single-image → mesh pipeline: DINOv2 encodes the image, a flow-match DiT denoises a VecSet shape latent (2-way CFG), the ShapeVAE decodes an occupancy field, and marching cubes extracts a watertight mesh.</summary>
public sealed unsafe class Hunyuan3DShapePipeline : ThreeDPipelineBase
{
    private readonly Dinov2VisionEncoder _dino;
    private readonly Dinov2ImagePreprocessor _preprocessor;
    private readonly IHunyuan3DDenoiser _dit;
    private readonly Hunyuan3DShapeVae _vae;
    private readonly Hunyuan3DConfig _cfg;
    private readonly bool _flashVdm;
    private List<IDisposable> _owned = [];

    /// <summary>Only file loads own their converted weights. Injected components and mapped views stay borrowed.</summary>
    internal IEnumerable<Tensor> OwnedWeights() => _owned.Count == 0 ? [] :
        _dino.EnumerateWeights().Concat(_dit.EnumerateWeights()).Concat(_vae.EnumerateWeights())
            .Where(t => t.Device.IsCpu && t.OwnsMemory).Distinct<Tensor>(ReferenceEqualityComparer.Instance);

    /// <param name="flashVdm">Decode with FlashVDM hierarchical volume decoding; <paramref name="vae"/> must then be the turbo VAE.</param>
    public Hunyuan3DShapePipeline(
        IBackend backend, Dinov2VisionEncoder dino, Hunyuan3DDit dit, Hunyuan3DShapeVae vae, Hunyuan3DConfig cfg, bool flashVdm = false)
        : this(backend, dino, (IHunyuan3DDenoiser)dit, vae, cfg, flashVdm)
    {
    }

    internal Hunyuan3DShapePipeline(
        IBackend backend, Dinov2VisionEncoder dino, IHunyuan3DDenoiser dit, Hunyuan3DShapeVae vae, Hunyuan3DConfig cfg, bool flashVdm = false)
        : base(backend)
    {
        _dino = dino;
        _dit = dit;
        _vae = vae;
        _cfg = cfg;
        _flashVdm = flashVdm;
        _preprocessor = new Dinov2ImagePreprocessor(dino.Preset.ImageSize);
    }

    /// <summary>Loads a Hunyuan3D-2 shape pipeline from a local checkpoint path, merging all shards and keeping the memory-mapped weights alive for the pipeline's lifetime until <see cref="Dispose"/>.</summary>
    public static Hunyuan3DShapePipeline LoadFromPath(
        IBackend backend, string modelPath, Hunyuan3DConfig? cfg = null, Dinov2Preset? dinoPreset = null, string? flashVdmVaeDir = null)
    {
        ArgumentNullException.ThrowIfNull(backend);

        return LoadFromFiles(backend, Hunyuan3DShapeFiles.Resolve(modelPath, flashVdmVaeDir), cfg, dinoPreset);
    }

    /// <summary>Loads the exact shard selection used for admission, even if the directory has changed.</summary>
    internal static Hunyuan3DShapePipeline LoadFromFiles(
        IBackend backend, Hunyuan3DShapeFiles files, Hunyuan3DConfig? cfg = null, Dinov2Preset? dinoPreset = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(files);
        List<IDisposable> owned = [];
        try
        {
            Hunyuan3DShapePipeline pipeline = LoadComponents(backend, files, cfg ?? files.ReadConfig(), dinoPreset, owned);
            pipeline._owned = owned;
            return pipeline;
        }
        catch
        {
            Release(owned, failed: true);
            throw;
        }
    }

    private static Hunyuan3DShapePipeline LoadComponents(IBackend backend, Hunyuan3DShapeFiles files, Hunyuan3DConfig config,
        Dinov2Preset? dinoPreset, List<IDisposable> owned)
    {
        Dictionary<string, Tensor> Read(string path)
        {
            SafeTensorsLoader loader = new();
            // Load opens the mapping before validating the header. Even a malformed shard needs disposal.
            owned.Add(loader);
            loader.Load(path);
            return loader.GetAllTensors();
        }

        // DINO and Flux use only F32. Track conversions on lookup, before a later missing key
        // can interrupt a multi-argument assignment (e.g. the four weights of each Flux MLP).
        HunyuanPaintF32Weights F32(IReadOnlyDictionary<string, Tensor> source)
        {
            HunyuanPaintF32Weights weights = new(source);
            owned.Add(weights);
            return weights;
        }

        // The plain DiT and VAE need the original dtype for regrouping and splitting. Collect
        // their direct allocations even if loading stops after only some fields are assigned.
        HashSet<Tensor> seen = new(ReferenceEqualityComparer.Instance);
        void Load(Action assign, Func<IEnumerable<Tensor>> weights)
        {
            bool complete = false;
            try
            {
                assign();
                complete = true;
            }
            finally
            {
                try
                {
                    foreach (Tensor tensor in weights())
                        if (tensor.Device.IsCpu && tensor.OwnsMemory && seen.Add(tensor)) owned.Add(tensor);
                }
                catch (Exception) when (!complete) { /* Preserve the original component load error. */ }
            }
        }

        Dictionary<string, Tensor> all = [];
        foreach (string file in files.Files)
            foreach ((string key, Tensor tensor) in Read(file))
                all[key] = tensor;
        Hunyuan3DCheckpointConverter.ConvertedWeights w = Hunyuan3DCheckpointConverter.Convert(all);
        // Hunyuan3D-2 conditions on DINOv2-giant (1536-dim); 2.1 on DINOv2-large (1024-dim).
        Dinov2Preset dp = dinoPreset ?? (config.CondDim == 1024 ? Dinov2Preset.Large : Dinov2Preset.Giant);
        Dinov2VisionEncoder dino = new(dp);
        dino.LoadWeights(F32(w.Dinov2));
        IHunyuan3DDenoiser dit;
        if (config.PlainDit is not null)
        {
            Hunyuan3DPlainDit plain = new(config);
            Load(() => plain.LoadWeights(w.Dit, halfWeights: backend.Device != DeviceKind.Cpu), plain.EnumerateWeights);
            dit = plain;
        }
        else
        {
            Hunyuan3DDit flux = new(config);
            flux.LoadWeights(F32(w.Dit));
            dit = flux;
        }

        // FlashVDM decodes with a separate, narrower VAE instead of the bundled VAE.
        Dictionary<string, Tensor> vaeTensors = files.VaeFile is null ? w.ShapeVae : Read(files.VaeFile);
        Hunyuan3DShapeVae vae = new(files.ReadVaeConfig(config));
        Load(() => vae.LoadWeights(vaeTensors), vae.EnumerateWeights);
        return new(backend, dino, dit, vae, config, flashVdm: files.VaeFile is not null);
    }

    /// <inheritdoc/>
    protected override void DisposeCore() => Release(_owned, failed: false);

    private static void Release<T>(List<T> owned, bool failed) where T : IDisposable
    {
        Cleanup cleanup = new();
        for (int i = owned.Count - 1; i >= 0; i--)
            cleanup.Dispose(owned[i]);
        owned.Clear();
        cleanup.Finish(completed: !failed);
    }

    // Attempt every release. Only surface a cleanup failure if the operation itself succeeded.
    private struct Cleanup
    {
        private Exception? _first;
        internal readonly bool Failed => _first is not null;

        internal void Dispose(IDisposable? resource)
        {
            try { resource?.Dispose(); }
            catch (Exception error) { _first ??= error; }
        }

        internal void Run(Action action)
        {
            try { action(); }
            catch (Exception error) { _first ??= error; }
        }

        internal readonly void Finish(bool completed)
        {
            if (completed && _first is not null) ExceptionDispatchInfo.Capture(_first).Throw();
        }
    }

    /// <summary>Generates a mesh from a single conditioning image; <paramref name="cancel"/> stops the denoising loop between steps and the VAE decode between chunks.</summary>
    /// <exception cref="NotSupportedException">The checkpoint is a multiview build; use <see cref="GenerateMultiView"/>.</exception>
    public ThreeDResult Generate(ImageTo3DRequest request, Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(request);
        if (_cfg.ViewCount != 1)
            throw new NotSupportedException("This is a multiview checkpoint; give it views with GenerateMultiView.");
        return Sample(
            () => new ConditionPair(EncodeViews([new Hunyuan3DViewImage(Hunyuan3DView.Front, request.ImageRgb, request.Width, request.Height)]), null),
            request.Seed, request.Steps, request.CfgScale, request.GridResolution, request.IsoLevel, onProgress, cancel);
    }

    /// <summary>Generates a mesh from one to four views of an object with a multiview (<c>2mv</c>) checkpoint; <paramref name="cancel"/> as in <see cref="Generate"/>.</summary>
    /// <exception cref="NotSupportedException">The checkpoint conditions on a single image.</exception>
    public ThreeDResult GenerateMultiView(Hunyuan3DMultiViewRequest request, Action<GenerationProgress>? onProgress = null, CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(request);
        if (_cfg.ViewCount == 1)
            throw new NotSupportedException("This checkpoint conditions on a single image; use Generate.");
        if (request.Views.Count == 0 || request.Views.Count > _cfg.ViewCount || request.Views.Select(v => v.View).Distinct().Count() != request.Views.Count)
            throw new ArgumentException($"Give 1 to {_cfg.ViewCount} views, each at most once.", nameof(request));
        return Sample(() => new ConditionPair(EncodeViews(request.Views), null), request.Seed, request.Steps, request.CfgScale, request.GridResolution,
            request.IsoLevel, onProgress, cancel);
    }

    /// <summary>The DINOv2 tokens of one image, <c>[1, tokens, condDim]</c>, for a pipeline that adds its own context tokens (Omni's control tokens). The caller disposes it.</summary>
    internal Tensor EncodeImage(byte[] rgb, int width, int height) =>
        EncodeViews([new Hunyuan3DViewImage(Hunyuan3DView.Front, rgb, width, height)]);

    /// <summary>Samples a shape for a conditioning the caller built: the denoiser sees <see cref="ConditionPair.Cond"/>, and the unconditional branch of the guidance <see cref="ConditionPair.Uncond"/> (zeros of the conditioning's shape when null). Both are disposed here.</summary>
    internal ThreeDResult SampleConditioned(Func<ConditionPair> encode, int? seed, int steps, float cfgScale, int gridResolution, float isoLevel, Action<GenerationProgress>? onProgress, CancellationToken cancel = default)
    {
        ThrowIfDisposed();
        return Sample(encode, seed, steps, cfgScale, gridResolution, isoLevel, onProgress, cancel);
    }

    /// <summary>The conditioning of the two guidance branches.</summary>
    internal sealed record ConditionPair(Tensor Cond, Tensor? Uncond);

    /// <summary>DINOv2 tokens of each view (plus the view embedding when the checkpoint is multiview), concatenated in view order into <c>[1, views * tokens, condDim]</c>.</summary>
    private Tensor EncodeViews(IReadOnlyList<Hunyuan3DViewImage> views)
    {
        List<Tensor> tokens = [];
        bool encodedAll = false;
        try
        {
            Backend.PreloadWeights(_dino.EnumerateWeights());
            foreach (Hunyuan3DViewImage view in views.OrderBy(v => (int)v.View))
            {
                Tensor encoded;
                using (Tensor pixels = _preprocessor.Preprocess(view.Rgb, view.Width, view.Height))
                    encoded = _dino.Encode(Backend, pixels);
                tokens.Add(encoded);
                if (_cfg.ViewCount > 1)
                {
                    int count = (int)encoded.Shape[1], width = (int)encoded.Shape[2];
                    float[] embedding = Hunyuan3DViewEmbedding.Create((int)view.View, width);
                    using Tensor full = new(encoded.Shape, DType.F32);
                    float* fp = (float*)full.DataPointer;
                    for (int t = 0; t < count; t++)
                        embedding.AsSpan().CopyTo(new Span<float>(fp + (long)t * width, width));
                    Tensor sum = new(encoded.Shape, DType.F32);
                    try { Backend.Add(sum, encoded, full); }
                    catch
                    {
                        tokens.Add(sum);
                        throw;
                    }
                    tokens[^1] = sum;
                    encoded.Dispose();
                }
            }
            encodedAll = true;
        }
        finally
        {
            try { Backend.FreeWeights(_dino.EnumerateWeights()); }
            catch (Exception) when (!encodedAll) { /* Preserve the failed preload or encode. */ }
            catch
            {
                Release(tokens, failed: true);
                throw;
            }
            if (!encodedAll) Release(tokens, failed: true);
        }

        if (tokens.Count == 1)
            return tokens[0];
        int condDim = (int)tokens[0].Shape[2];
        long total = tokens.Sum(t => t.Shape[1]);
        Tensor joined = new(new TensorShape(1, total, condDim), DType.F32);
        try
        {
            Backend.Concat(joined, [.. tokens], 1);
            Release(tokens, failed: false);
        }
        catch
        {
            tokens.Add(joined);
            Release(tokens, failed: true);
            throw;
        }
        return joined;
    }

    /// <summary>Checks that the field of a <paramref name="grid"/> request fits one array, before any weight loads: the dense decode holds <c>grid</c> points per axis, and FlashVDM the finest level <see cref="Hunyuan3DFlashVdm.Resolutions"/> gives plus one.</summary>
    /// <param name="grid">The marching-cubes resolution; 0 takes the checkpoint's.</param>
    /// <param name="flashVdm">Whether the pipeline decodes with FlashVDM (the turbo VAE).</param>
    /// <exception cref="ArgumentOutOfRangeException">The field has more points than an array can hold, or FlashVDM has no level for the grid; the parameter is <c>grid</c>.</exception>
    public static void ValidateGrid(int grid, bool flashVdm)
    {
        if (grid <= 0)
            return;
        if (flashVdm && grid < MinFlashVdmGrid)
            throw new ArgumentOutOfRangeException("grid", grid, $"FlashVDM needs a grid of at least {MinFlashVdmGrid}.");
        if (GridLimit.Fits(FieldAxis(grid, flashVdm)))
            return;
        // FlashVDM's finest level grows with the grid, so its largest grid lies above the largest axis; start the search past it.
        int largest = Math.Min(grid, flashVdm ? 2 * GridLimit.LargestAxis : GridLimit.LargestAxis + 1);
        while (largest > 1 && !GridLimit.Fits(FieldAxis(largest, flashVdm)))
            largest--;
        throw new ArgumentOutOfRangeException(
            "grid", grid, $"A grid of {grid} needs a field too large for one array; the largest that fits one is {largest} (host memory runs out sooner).");
    }

    private const int MinFlashVdmGrid = 3;

    private static long FieldAxis(int grid, bool flashVdm) => flashVdm ? Hunyuan3DFlashVdm.Resolutions(grid)[^1] + 1L : grid;

    /// <summary>The Euler steps of the flow, in place on <paramref name="latents"/>: <c>x += (sigma[k + 1] - sigma[k]) * v</c> with <c>v = u + g (c - u)</c> from the unconditional and conditional velocities
    /// (upstream's <c>denoise_with_cfg</c> inside <c>sample_ode(euler)</c>), or <c>v = c</c> when there is no unconditional one (a guidance-distilled checkpoint, whose guidance the velocity callback embeds).
    /// A step with no width (the schedule ends 1, 1) changes nothing and is not evaluated. <paramref name="stepDone"/> gets the number of finished steps. Returns the number of steps evaluated.</summary>
    internal static int Integrate(IBackend backend, Tensor latents, float[] sigmas, Func<Tensor, float, Tensor> conditional, Func<Tensor, float, Tensor>? unconditional, float guidance,
        Action<int>? stepDone = null, CancellationToken cancel = default)
    {
        int evaluations = 0;
        for (int k = 0; k < sigmas.Length - 1; k++)
        {
            cancel.ThrowIfCancellationRequested();
            float dt = sigmas[k + 1] - sigmas[k];
            if (dt != 0f)
            {
                // The last step has zero width, so its velocity cannot change the latent.
                float t = Hunyuan3DFlowSchedule.DitTimestep(sigmas[k]);
                evaluations++;
                Tensor vCond = conditional(latents, t);
                Tensor? vUncond = null;
                bool updated = false;
                try
                {
                    if (unconditional is null)
                        backend.GuidedEulerStep(latents, vCond, vCond, GuidedEulerSpec.Lerp(1f, dt));
                    else
                    {
                        vUncond = unconditional(latents, t);
                        // Device-resident CFG and ascending Euler keep both velocities on the GPU.
                        backend.GuidedEulerStep(latents, vCond, vUncond, GuidedEulerSpec.Lerp(guidance, dt));
                    }
                    updated = true;
                }
                finally
                {
                    Cleanup cleanup = new();
                    cleanup.Dispose(vCond);
                    cleanup.Dispose(vUncond);
                    cleanup.Finish(updated);
                }
            }

            stepDone?.Invoke(k + 1);
        }

        return evaluations;
    }

    private ThreeDResult Sample(Func<ConditionPair> encode, int? requestSeed, int requestSteps, float requestCfg, int requestGrid, float requestIso,
        Action<GenerationProgress>? onProgress, CancellationToken cancel = default)
    {
        ValidateGrid(requestGrid, _flashVdm);
        int seed = requestSeed ?? SeedGenerator.RandomSeed();
        int steps = requestSteps > 0 ? requestSteps : _cfg.NumInferenceSteps;
        float guidance = requestCfg > 0 ? requestCfg : _cfg.GuidanceScale;
        int gridRes = requestGrid > 0 ? requestGrid : _cfg.GridResolution;
        bool phase = EngineKnobs.ThreeDPhase.Value;
        System.Diagnostics.Stopwatch pw = System.Diagnostics.Stopwatch.StartNew();
        void Probe(string tag) { if (phase) { Backend.Sync(); Console.WriteLine($"[hy3d-phase] {tag}: {pw.ElapsedMilliseconds} ms"); pw.Restart(); } }

        // 1. Image(s) → DINOv2 conditioning tokens [1, seq, condDim].
        ConditionPair conditioning = encode();
        Tensor cond = conditioning.Cond;
        Tensor? uncond = conditioning.Uncond, latents = null;
        bool loadingDit = false, denoised = false;
        int evaluations;
        try
        {
            Hunyuan3DDebugDump.Dump("cond", cond);
            Probe("dinov2-cond");
            // Guidance-distilled checkpoints take the guidance as an embedding.
            if (_cfg.GuidanceEmbed)
            {
                uncond = null;
                conditioning.Uncond?.Dispose();
            }
            else uncond ??= new(cond.Shape, DType.F32);

            // 2. Flow-match denoise the VecSet latent (hy3dgen FlowMatchEulerDiscreteScheduler, shift 1).
            float[] sigmas = Hunyuan3DFlowSchedule.Sigmas(steps, _cfg.Scheduler, _cfg.PcmTimesteps);
            latents = SeedGenerator.CreateNoise(new TensorShape(1, _cfg.LatentTokens, _cfg.LatentChannels), seed);
            loadingDit = true;
            Backend.PreloadWeights(_dit.EnumerateWeights());
            evaluations = Integrate(Backend, latents, sigmas,
                (x, t) => uncond is null ? _dit.Forward(Backend, x, cond, t, guidance) : _dit.Forward(Backend, x, cond, t),
                uncond is null ? null : (x, t) => _dit.Forward(Backend, x, uncond, t),
                guidance, k => onProgress?.Invoke(new GenerationProgress(k, steps, 0)), cancel);
            Backend.Sync();
            denoised = true;
        }
        finally
        {
            Cleanup cleanup = new();
            if (loadingDit && !denoised) cleanup.Run(Backend.Sync);
            cleanup.Dispose(cond);
            cleanup.Dispose(uncond);
            if (loadingDit)
            {
                // A captured step graph holds the weights' addresses.
                cleanup.Run(() => _dit.InvalidateStepGraph(Backend));
                cleanup.Run(() => Backend.FreeWeights(_dit.EnumerateWeights()));
            }
            if (!denoised || cleanup.Failed) cleanup.Dispose(latents);
            cleanup.Finish(denoised);
        }

        // 3. Scale the denoised latent (latents /= scale_factor), then ShapeVAE decode → occupancy → mesh.
        Tensor? scaled = null;
        bool loadingVae = false, decoded = false;
        float iso = requestIso != 0f ? requestIso : _cfg.IsoLevel;
        ScalarField3D field;
        try
        {
            Probe($"dit-loop ({evaluations} evals x{(_cfg.GuidanceEmbed ? 1 : 2)})");
            scaled = new(latents.Shape, DType.F32);
            Backend.Scale(scaled, latents, 1f / _vae.Config.VaeScaleFactor);
            Tensor source = latents;
            latents = null;
            source.Dispose();
            loadingVae = true;
            Backend.PreloadWeights(_vae.EnumerateWeights());
            field = _flashVdm
                ? _vae.DecodeFlashVdm(Backend, scaled, gridRes, _cfg.BoundingBox, -iso, cancel)   // upstream passes mc_level here, which centres the band at logit -mc_level
                : _vae.Decode(Backend, scaled, gridRes, _cfg.BoundingBox, cancel: cancel);
            decoded = true;
        }
        finally
        {
            Cleanup cleanup = new();
            if (loadingVae) cleanup.Run(() => Backend.FreeWeights(_vae.EnumerateWeights()));
            cleanup.Dispose(latents);
            cleanup.Dispose(scaled);
            cleanup.Finish(decoded);
        }
        Probe($"vae-decode ({gridRes}^3)");

        Mesh mesh = Hunyuan3DSurface.Extract(field, iso);
        Probe("marching-cubes");
        return new ThreeDResult { Mesh = mesh, Seed = seed };
    }

}
