using System.Runtime.CompilerServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Video.Encoding;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Services;

/// <summary>Decodes input, caches the SeedVR2 pipeline by its transformer, VAE and positive embedding, and streams restored frames.</summary>
public sealed class RestoreService : IRestoreService
{
    private readonly InferenceEngine _engine;
    private readonly object _lock = new();
    private SeedVr2Files? _loadedFiles;
    private DType? _loadedPacking;
    private bool _loadedBf16;
    private IBackend? _loadedBackend;
    // Backends for restores placed on another device, created on first use and kept for the process: a device context is expensive to rebuild.
    private readonly Dictionary<string, IBackend> _deviceBackends = new(StringComparer.OrdinalIgnoreCase);
    // One restore runs at a time on this service. The pipeline is shared, so a restore on another device must not replace it
    // (and dispose its weights) under a restore still running. Not reentrant: a path that holds it must not call a public release.
    private readonly SemaphoreSlim _execution = new(1, 1);
    private SeedVr2RestorePipeline? _pipeline;
    private SeedVr2Dit? _dit;
    private readonly List<IDisposable> _loaders = new();
    // F32 copies of half-precision checkpoint tensors, made only for the CPU backend (see GetOrLoadPipeline).
    private readonly List<Tensor> _castCopies = new();
    private Tensor? _posEmb;

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal RestoreService(InferenceEngine engine) => _engine = engine;

    /// <inheritdoc/>
    public async IAsyncEnumerable<VideoFrame> RestoreAsync(ModelSpec spec, RestoreRequest request,
        IProgress<StepPreview>? progress = null, [EnumeratorCancellation] CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        int inputs = (request.Video is null ? 0 : 1) + (request.Frames is null ? 0 : 1) + (request.Image is null ? 0 : 1);
        if (inputs != 1)
            throw new ArgumentException("Exactly one of Video, Frames, or Image must be set.", nameof(request));

        // The DiT streams its blocks through the shared scope and packs to Q8_0 on the policy's QuantizedCompute lever, so both
        // levers are honoured here. Any other lever a posture asks for is still reported, so a tier never quietly does less than
        // it says (`video --vram-mode ... --restore` carries the video phase's override into this one).
        request = ResolveRequest(request);
        IBackend backend = BackendFor(request);
        VramPolicy requestPolicy = VramPolicyRegistry.Resolve(backend, request.Vram);
        MemorySupportReport.ReportService(
            "seedvr2-restore", backend, requestPolicy,
            MemoryCapabilities.BlockStreaming | MemoryCapabilities.QuantizedCompute);

        (List<byte[]> frames, int width, int height) = await DecodeInputAsync(request, cancel).ConfigureAwait(false);

        SeedVr2RestoreOptions options = new()
        {
            ClipFrames = request.ClipFrames ?? 25,
            Overlap = request.Overlap ?? 4,
            Strength = request.Strength ?? 1.0f,
            ColorTransfer = request.ColorTransfer ?? SeedVr2ColorTransfer.None,
            Seed = request.Seed ?? 666,
        };

        if (request.TargetWidth.HasValue || request.TargetHeight.HasValue)
            options = options with { TargetArea = (long)(request.TargetWidth ?? 1280) * (request.TargetHeight ?? 720) };

        long capacity = backend.Device.IsGpu ? backend.GetVramInfo().TotalBytes : 0;
        if (capacity > 0)
            SeedVr2RestorePipeline.SelectArea(options, frames.Count, width, height, UsesBf16Vae(backend), capacity, backend.DeviceKey);

        (List<byte[]> restored, int outW, int outH) = await Task.Run(() =>
        {
            // Before the service's own lock: this can release the engine's models, which waits on the same lock.
            SeedVr2Files files = SeedVr2Files.Resolve(spec);
            cancel.ThrowIfCancellationRequested();
            DType? packing = ChoosePacking(request, backend);
            SeedVr2LoadProfile? prepared = PrepareLoad(files, packing, backend, cancel);
            _execution.Wait(cancel);
            try
            {
                using IDisposable policyScope = VramPolicyScope.Push(requestPolicy);
                // Under the device gate like every other job, so an engine-wide release waits for the restore instead of
                // emptying the device under it. Taken after the free above, which takes the gate itself.
                using IDisposable gate = DeviceGate.AcquireAll([backend], cancel);
                try
                {
                    SeedVr2RestorePipeline pipeline = GetOrLoadPipeline(files, packing, backend, prepared, cancel);
                    if (progress is null)
                    {
                        return pipeline.Restore(frames, width, height, options);
                    }
                    return pipeline.RestoreWithPreviews(frames, width, height, options, (p, previewFrames) =>
                    {
                        byte[][] rgbFrames = [.. previewFrames.Select(frame => frame.Rgb)];
                        progress.Report(new StepPreview
                        {
                            Step = p.Step,
                            TotalSteps = p.TotalSteps,
                            PreviewRgb = rgbFrames.Length > 0 ? rgbFrames[rgbFrames.Length / 2] : null,
                            PreviewFramesRgb = rgbFrames.Length > 1 ? rgbFrames : null,
                            PreviewWidth = previewFrames.Count > 0 ? previewFrames[0].Width : 0,
                            PreviewHeight = previewFrames.Count > 0 ? previewFrames[0].Height : 0,
                        });
                    });
                }
                catch
                {
                    // A failed construction or forward may leave partially initialized state.
                    try { ReleasePipelineCore(); }
                    catch (Exception error) { Logs.Warning($"SeedVR2 cleanup failed: {error.Message}"); }
                    throw;
                }
            }
            finally
            {
                _execution.Release();
            }
        }, cancel).ConfigureAwait(false);

        for (int i = 0; i < restored.Count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            yield return new VideoFrame { Rgb = restored[i], Width = outW, Height = outH, Index = i };
        }
    }

    private async Task<(List<byte[]> Frames, int Width, int Height)> DecodeInputAsync(
        RestoreRequest request, CancellationToken cancel)
    {
        if (request.Video is not null)
        {
            FfmpegProcessDecoder decoder = await FfmpegRuntime.DecoderAsync(cancel).ConfigureAwait(false);
            FfmpegProcessDecoder.Result decoded =
                await decoder.DecodeAsync(request.Video.Data, request.Video.Format, cancel).ConfigureAwait(false);
            return (decoded.Frames, decoded.Width, decoded.Height);
        }
        if (request.Image is not null)
            return ([request.Image.Rgb], request.Image.Width, request.Image.Height);

        IReadOnlyList<ImageData> frames = request.Frames!;
        if (frames.Count == 0)
            throw new ArgumentException("Frames must be non-empty.", nameof(request));
        return ([.. frames.Select(f => f.Rgb)], frames[0].Width, frames[0].Height);
    }

    private bool Reusable(SeedVr2Files files, DType? packing, IBackend backend) =>
        _pipeline is not null && _loadedFiles == files && _loadedPacking == packing && _loadedBf16 == UsesBf16Vae(backend)
        && ReferenceEquals(_loadedBackend, backend);

    /// <summary>Check the cold load before evicting a different pipeline. FreeMemory waits on the execution
    /// slot and device gate, so this pass must be outside both. Recheck inside the gate before conversion.</summary>
    private SeedVr2LoadProfile? PrepareLoad(SeedVr2Files files, DType? packing, IBackend backend, CancellationToken cancel)
    {
        lock (_lock)
        {
            if (Reusable(files, packing, backend)) return null;
        }
        SeedVr2LoadProfile profile = SeedVr2LoadProfile.Read(files, backend.Device.IsCpu);
        using MemoryReservation? check = profile.Reserve(_engine.HostMemoryProbe(), cancel);
        cancel.ThrowIfCancellationRequested();
        if (!IsRestoreSecondary(backend)) _engine.FreeMemory();
        return profile;
    }

    /// <summary>Validate placement before acquiring assets or running a preceding video generation. No model or input is required.</summary>
    public void ValidateMemory(RestoreRequest request) => _ = ResolveRequest(request);

    private RestoreRequest ResolveRequest(RestoreRequest request)
    {
        RestoreRequest resolved = RestoreMemoryAdmission.Resolve(_engine.MemoryPolicy, request);
        if (resolved.Device is null) _engine.ResolvePrimaryMemory(request.Memory);
        // WeightStreaming controls DiT blocks only. The VAE and DiT still leave the GPU between chunks.
        if (resolved.Memory is { } policy && (!policy.AllowsCpuOffload || policy.Mode == "gpu")
            && BackendFactory.CanonicalDeviceKey(resolved.Device ?? _engine.BackendSelector) != "cpu")
            throw new NotSupportedException("SeedVR2 stages the encoder, DiT and decoder from RAM. "
                + "A fully GPU-resident restore is unavailable. Allow CPU offload for this stage.");
        return resolved;
    }

    private bool IsRestoreSecondary(IBackend backend)
    {
        lock (_lock)
            return _deviceBackends.Values.Any(candidate => ReferenceEquals(candidate, backend));
    }

    /// <summary>Look up the actual device only after checking this request. Comparing selectors avoids opening
    /// an unrelated engine GPU when the restore is restricted to a secondary device.</summary>
    private IBackend BackendFor(RestoreRequest request)
    {
        if (request.Device is not string key || MatchesPrimary(key))
            return Checked(_engine.Backend);
        lock (_lock)
        {
            if (_deviceBackends.TryGetValue(key, out IBackend? existing))
                return Checked(existing);
            IBackend created = BackendFactory.Create(key);
            try
            {
                Checked(created);
                _engine.ApplyVramPolicy(created);
                Logs.Info($"SeedVR2 restore placed on {created.Device}.");
                _deviceBackends[key] = created;
                return created;
            }
            catch
            {
                created.Dispose();
                throw;
            }
        }

        IBackend Checked(IBackend backend)
        {
            MemoryDevices.ValidateBackend(backend, request.Memory!);
            if (request.Device is { } expected && backend.Device.ToString() != expected)
                throw new ArgumentException($"Requested restore device {expected} resolved to {backend.Device}.");
            return backend;
        }

        bool MatchesPrimary(string target)
        {
            string selector = _engine.BackendSelector;
            string primary = BackendFactory.CanonicalDeviceKey(selector);
            if (primary == "vulkan:0" && !BackendFactory.HasExplicitOrdinal(selector))
                return BackendFactory.Kind(target) == "vulkan" && target == $"vulkan:{Vulkan.VulkanContext.RankedOrdinal()}";
            return target == primary;
        }
    }

    private static bool UsesBf16Vae(IBackend backend) =>
        backend.Capabilities.SupportsBF16 && !EngineKnobs.Seedvr2VaeF32.Value;

    private SeedVr2RestorePipeline GetOrLoadPipeline(SeedVr2Files files, DType? packing, IBackend backend,
        SeedVr2LoadProfile? prepared, CancellationToken cancel)
    {
        (string ditPath, string vaePath, string embPath) = files;
        lock (_lock)
        {
            if (files != new SeedVr2Files(ditPath, vaePath, embPath))
                throw new IOException("SeedVR2 files changed during admission. Retry with the completed checkpoint.");
            if (Reusable(files, packing, backend)) return _pipeline!;
            SeedVr2LoadProfile profile = prepared ?? SeedVr2LoadProfile.Read(files, backend.Device.IsCpu);
            using MemoryReservation? reservation = profile.Reserve(_engine.HostMemoryProbe(), cancel);
            cancel.ThrowIfCancellationRequested();
            ReleasePipelineCore();

            Logs.Info($"Loading SeedVR2: dit={ditPath} vae={vaePath} emb={embPath}");

            // ByteDance's official checkpoint is a PyTorch .pth; the Comfy-Org repack is safetensors. Both load to the same keys.
            Dictionary<string, Tensor> ditWeights;
            if (files.IsArchive)
            {
                (ditWeights, IDisposable ditOwner) = SeedVr2CheckpointConverter.LoadOfficialPthAndConvert(ditPath);
                _loaders.Add(ditOwner);
            }
            else
            {
                (ditWeights, IDisposable ditOwner) = SeedVr2CheckpointConverter.LoadAndConvert(ditPath);
                _loaders.Add(ditOwner);
            }
            SafeTensorsLoader vaeLoader = new();
            _loaders.Add(vaeLoader);
            vaeLoader.Load(vaePath);

            Dictionary<string, Tensor> vaeWeights = vaeLoader.GetAllTensors();
            // The CPU backend's kernels are F32-only: its Linear casts a half-precision weight on the fly but not the
            // bias, and the VAE's 3-D convs do not cast at all, so the fp16 checkpoints stop at the first GEMM. On CPU
            // the whole set becomes F32 once at load instead (about 13.5 GB for the 3B DiT); CUDA keeps the half
            // weights its kernels consume directly.
            if (backend.Device.IsCpu)
            {
                ditWeights = CastAllToF32(ditWeights, _castCopies);
                vaeWeights = CastAllToF32(vaeWeights, _castCopies);
                Logs.Info("SeedVR2 on the CPU backend: checkpoint tensors cast to F32 at load.");
            }
            if (packing is { } target)
            {
                SeedVr2WeightPacking.PackLinears(ditWeights, target, _castCopies);
                Logs.Info($"SeedVR2 DiT packed to {target.Name} (VRAM policy).");
            }
            SeedVr2Config config = SeedVr2Config.Detect(ditWeights);
            SeedVr2Dit dit = new(config);
            dit.LoadWeights(ditWeights);
            _dit = dit;
            // BF16 VAE activations on CUDA (reference precision): halves the fp32 activation peak that
            // OOMs 24 GB at 720p-area. numerics.seedvr2VaeF32=true is the kill-switch back to full precision.
            // The question is whether the backend computes in BF16, which is what the capability says. Keying on
            // the device kind meant a backend that gained BF16 would keep paying the fp32 activation peak.
            bool vaeBf16 = UsesBf16Vae(backend);
            SeedVr2VaeConfig vaeConfig = SeedVr2VaeConfig.Default with
            {
                ActivationDType = vaeBf16 ? DType.BF16 : DType.F32,
            };
            Logs.Info($"SeedVR2 VAE activation dtype: {vaeConfig.ActivationDType}");
            SeedVr2VaeEncoder encoder = new(vaeConfig);
            encoder.LoadWeights(vaeWeights);
            SeedVr2VaeDecoder decoder = new(vaeConfig);
            decoder.LoadWeights(vaeWeights);
            _posEmb = LoadPositiveEmbedding(embPath);

            _pipeline = new SeedVr2RestorePipeline(backend, dit, encoder, decoder, _posEmb);
            _loadedFiles = files;
            _loadedPacking = packing;
            _loadedBf16 = vaeBf16;
            _loadedBackend = backend;
            return _pipeline;
        }
    }

    /// <summary>Replaces every non-F32 tensor with an owned F32 copy, appended to <paramref name="owned"/> so the caller
    /// can release it; F32 entries pass through as the loader-owned views they are.</summary>
    internal static Dictionary<string, Tensor> CastAllToF32(IReadOnlyDictionary<string, Tensor> weights, List<Tensor> owned)
    {
        Dictionary<string, Tensor> result = new(weights.Count, StringComparer.Ordinal);
        foreach (KeyValuePair<string, Tensor> kvp in weights)
        {
            Tensor t = kvp.Value;
            if (t.DType != DType.F32)
            {
                t = t.CastTo(DType.F32);
                owned.Add(t);
            }
            result[kvp.Key] = t;
        }
        return result;
    }

    /// <summary>The frozen positive text embedding as an owned F32 tensor, from either form it ships in: the upstream
    /// <c>pos_emb.pt</c> (a bare BF16 tensor pickled by <c>torch.save</c>, which the pickle loader surfaces under the
    /// key <c>data</c>) or a safetensors export carrying <c>pos_emb</c>. The pickle loader is disposed once the cast
    /// copy exists; a safetensors loader stays open for the pipeline's lifetime like the others.</summary>
    internal Tensor LoadPositiveEmbedding(string embPath)
    {
        if (embPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            SafeTensorsLoader embLoader = new();
            _loaders.Add(embLoader);
            embLoader.Load(embPath);
            return embLoader.GetTensor("pos_emb").CastTo(DType.F32);
        }
        using PytorchPickleLoader pickle = new();
        pickle.Load(embPath);
        Dictionary<string, Tensor> tensors = pickle.GetAllTensors();
        Tensor raw = tensors.TryGetValue("pos_emb", out Tensor? named) ? named
            : tensors.TryGetValue("data", out Tensor? bare) ? bare
            : throw new InvalidOperationException(
                $"'{embPath}' holds no positive embedding (expected a bare tensor or a 'pos_emb' entry; found: {string.Join(", ", tensors.Keys)}).");
        if (raw.Shape.Rank != 2)
            throw new InvalidOperationException($"SeedVR2 positive embedding must be [tokens, dim]; '{embPath}' is rank {raw.Shape.Rank}.");
        return raw.CastTo(DType.F32);
    }

    /// <summary>Releases the cached pipeline and its mmap-backed weights (called from ReleaseLoaded). Waits for a running restore.</summary>
    internal void ReleasePipeline()
    {
        _execution.Wait();
        try
        {
            ReleasePipelineCore();
        }
        finally
        {
            _execution.Release();
        }
    }

    /// <summary>The restore backends this service has created, for the engine's device-memory sweep and teardown.</summary>
    internal IReadOnlyList<IBackend> DeviceBackends
    {
        get
        {
            lock (_lock)
            {
                return [.. _deviceBackends.Values];
            }
        }
    }

    /// <summary>Releases the pipeline, then disposes the restore backends (engine teardown). Waits for a running restore.</summary>
    internal void DisposeDeviceBackends()
    {
        _execution.Wait();
        try
        {
            ReleasePipelineCore();
            lock (_lock)
            {
                foreach (IBackend backend in _deviceBackends.Values)
                    backend.Dispose();
                _deviceBackends.Clear();
            }
        }
        finally
        {
            _execution.Release();
        }
    }

    /// <summary>The pipeline release, for callers already holding the execution slot.</summary>
    private void ReleasePipelineCore()
    {
        lock (_lock)
        {
            _pipeline?.Dispose();
            _pipeline = null;
            _dit?.Dispose();
            _dit = null;
            _posEmb?.Dispose();
            _posEmb = null;
            foreach (Tensor copy in _castCopies)
                copy.Dispose();
            _castCopies.Clear();
            foreach (IDisposable loader in _loaders)
                loader.Dispose();
            _loaders.Clear();
            _loadedFiles = null;
            _loadedPacking = null;
            _loadedBackend = null;
        }
    }

    /// <summary>The DiT packing this request runs with: the knob if set, else the policy's <c>QuantizedCompute</c> lever.</summary>
    private static DType? ChoosePacking(RestoreRequest request, IBackend backend)
    {
        string? forced = EngineKnobs.Seedvr2Packing.Value?.Trim().ToLowerInvariant();
        if (forced is "off")
            return null;
        DType? packing = forced is "q8"
            ? DType.Q8_0
            : SeedVr2WeightPacking.Choose(VramPolicyRegistry.Resolve(backend, request.Vram).QuantizedCompute);
        // A packed projection runs only where the backend's Linear reads the packed dtype. Elsewhere (the CPU backend today)
        // the restore would fail at its first projection, so it keeps fp16 and says so.
        if (packing is { } target && !backend.SupportsResidentQuant(target))
        {
            Logs.Warning($"SeedVR2 DiT packing to {target.Name} is not supported on {backend.Device}; keeping fp16.");
            return null;
        }
        return packing;
    }
}
